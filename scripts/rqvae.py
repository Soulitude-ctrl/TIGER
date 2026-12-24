"""Train the Residual-Quantized Variational AutoEncoder used by TIGER."""

from pathlib import Path

import torch
from torch import nn

PROJECT_ROOT = Path(__file__).resolve().parents[1]
EMBEDDINGS_PATH = PROJECT_ROOT / "checkpoint" / "beauty" / "item_embeddings.pt"
CHECKPOINT_PATH = PROJECT_ROOT / "checkpoint" / "beauty" / "rqvae.pt"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SEED = 42

HIDDEN_DIMS = (512, 256, 128)
LATENT_DIM = 32
NUM_LEVELS = 3
CODEBOOK_SIZE = 256
COMMITMENT_WEIGHT = 0.5

PRETRAIN_EPOCHS = 100
PRETRAIN_LR = 1e-3
KMEANS_ITERATIONS = 100

BATCH_SIZE = 1024
LEARNING_RATE = 3e-4
WEIGHT_DECAY = 0.0
WARMUP_STEPS = 500
EPOCHS = 3_000
LOG_EVERY = 50


def build_mlp(dimensions: tuple[int, ...]):
    """768 -> 512 -> 256 -> 128 -> 32"""
    layers = []
    current_dim = dimensions[0]

    for hidden_dim in dimensions[1:-1]:
        layers.append(nn.Linear(current_dim, hidden_dim))
        layers.append(nn.ReLU())
        current_dim = hidden_dim

    layers.append(nn.Linear(current_dim, dimensions[-1]))

    return nn.Sequential(*layers)


def kmeans_centers(vectors: torch.Tensor, count: int, iterations: int):
    order = torch.randperm(len(vectors), device=vectors.device)
    centers = vectors[order[:count]]

    for _ in range(iterations):
        labels = torch.cdist(vectors, centers).argmin(dim=1)
        cluster_sizes = torch.bincount(labels, minlength=count).unsqueeze(1)
        cluster_sums = torch.zeros_like(centers)
        cluster_sums.index_add_(0, labels, vectors)

        means = cluster_sums / cluster_sizes.clamp_min(1)
        centers = torch.where(cluster_sizes > 0, means, centers)

    return centers


class RQVAE(nn.Module):
    def __init__(
            self,
            input_dim: int,
            hidden_dims: tuple[int, ...],
            latent_dim: int,
            num_levels: int,
            codebook_size: int,
    ) -> None:
        super().__init__()
        self.encoder = build_mlp((input_dim, *hidden_dims, latent_dim))
        self.decoder = build_mlp((latent_dim, *reversed(hidden_dims), input_dim))
        self.codebooks = nn.ModuleList(
            nn.Embedding(codebook_size, latent_dim)
            for _ in range(num_levels)
        )

    @torch.no_grad()
    def initialize_codebooks(self, embeddings: torch.Tensor, iterations: int):
        residual = self.encoder(embeddings)

        for codebook in self.codebooks:
            centers = kmeans_centers(residual, codebook.num_embeddings, iterations)
            codebook.weight.copy_(centers)

            indices = torch.cdist(residual, centers).argmin(dim=1)
            residual = residual - centers[indices]

    def quantize(self, latent: torch.Tensor):
        """Return indices, selected codewords and input residuals for each level."""
        residual = latent
        indices_by_level = []
        codewords_by_level = []
        residuals_by_level = []

        for codebook in self.codebooks:
            # Only the embedding lookup needs gradients.
            distances = torch.cdist(residual.detach(), codebook.weight.detach())
            indices = distances.argmin(dim=1)
            codeword = codebook(indices)

            indices_by_level.append(indices)
            codewords_by_level.append(codeword)
            residuals_by_level.append(residual)

            # Prevent later levels from updating earlier codebooks.
            residual = residual - codeword.detach()

        return (
            torch.stack(indices_by_level, dim=1),
            torch.stack(codewords_by_level, dim=1),
            torch.stack(residuals_by_level, dim=1),
        )

    def forward(self, embeddings: torch.Tensor):
        latent = self.encoder(embeddings)
        _, codewords, residuals = self.quantize(latent)
        quantized = codewords.sum(dim=1)

        # Decode the quantized value but pass reconstruction gradients to the encoder.
        straight_through = latent + (quantized - latent).detach()
        reconstruction = self.decoder(straight_through)
        reconstruction_loss = (reconstruction - embeddings).square().sum(dim=1).mean()

        # The two losses update the codebooks and encoder, respectively.
        codebook_loss = (residuals.detach() - codewords).square().sum(dim=(1, 2)).mean()
        commitment_loss = (residuals - codewords.detach()).square().sum(dim=(1, 2)).mean()

        return reconstruction_loss, codebook_loss, commitment_loss

    @torch.no_grad()
    def encode_codes(self, embeddings: torch.Tensor):
        codes, _, _ = self.quantize(self.encoder(embeddings))
        return codes


def format_codebook_usage(model: RQVAE, embeddings: torch.Tensor):
    batches = embeddings.split(BATCH_SIZE)
    codes = torch.cat([model.encode_codes(batch) for batch in batches])
    size = model.codebooks[0].num_embeddings

    usage = []
    for level, indices in enumerate(codes.unbind(dim=1), start=1):
        used = indices.unique().numel()
        usage.append(f"L{level}={used}/{size} ({used / size:.1%})")
    return ", ".join(usage)


def pretrain_autoencoder(model: RQVAE, embeddings: torch.Tensor):
    """Train the encoder and decoder on continuous latents before K-means."""
    optimizer = torch.optim.AdamW(model.parameters(), lr=PRETRAIN_LR, weight_decay=WEIGHT_DECAY)

    # Keep pretraining shuffles independent of K-means and joint training.
    generator = torch.Generator(device=embeddings.device).manual_seed(SEED + 1000)
    num_items = len(embeddings)
    for epoch in range(1, PRETRAIN_EPOCHS + 1):
        order = torch.randperm(num_items, device=embeddings.device, generator=generator)
        total_loss = embeddings.new_zeros(())

        for indices in order.split(BATCH_SIZE):
            batch = embeddings[indices]
            optimizer.zero_grad(set_to_none=True)
            latent = model.encoder(batch)
            reconstruction = model.decoder(latent)
            loss = (reconstruction - batch).square().sum(dim=1).mean()
            loss.backward()
            optimizer.step()
            total_loss += loss.detach() * len(batch)

        mean_loss = total_loss / num_items
        if not torch.isfinite(mean_loss):
            raise ValueError(f"AE loss is not finite at epoch {epoch}")
        if epoch == 1 or epoch % 10 == 0 or epoch == PRETRAIN_EPOCHS:
            print(f"AE epoch {epoch}/{PRETRAIN_EPOCHS} | reconstruction={mean_loss.item():.4f}")


def train_one_epoch(
        model: RQVAE,
        optimizer: torch.optim.Optimizer,
        embeddings: torch.Tensor,
        order: torch.Tensor,
        epoch: int,
):
    total_loss = embeddings.new_zeros(())
    total_reconstruction = embeddings.new_zeros(())

    batches = order.split(BATCH_SIZE)
    steps_per_epoch = len(batches)
    for step, indices in enumerate(batches, start=1):
        # Count optimizer updates across epochs so warmup runs only once.
        global_step = (epoch - 1) * steps_per_epoch + step
        lr = LEARNING_RATE
        if global_step <= WARMUP_STEPS:
            lr *= global_step / WARMUP_STEPS
        for group in optimizer.param_groups:
            group["lr"] = lr

        batch = embeddings[indices]
        optimizer.zero_grad(set_to_none=True)
        reconstruction_loss, codebook_loss, commitment_loss = model(batch)
        loss = reconstruction_loss + codebook_loss + COMMITMENT_WEIGHT * commitment_loss
        loss.backward()
        optimizer.step()

        # Weight batch means by the actual batch size.
        total_loss += loss.detach() * len(batch)
        total_reconstruction += reconstruction_loss.detach() * len(batch)

    num_items = len(embeddings)
    return total_loss / num_items, total_reconstruction / num_items


def train():
    data = torch.load(EMBEDDINGS_PATH, map_location="cpu", weights_only=True)
    embeddings = data["embeddings"].to(device=DEVICE, dtype=torch.float32)

    torch.manual_seed(SEED)
    model_config = {
        "input_dim": embeddings.shape[1],
        "hidden_dims": HIDDEN_DIMS,
        "latent_dim": LATENT_DIM,
        "num_levels": NUM_LEVELS,
        "codebook_size": CODEBOOK_SIZE,
    }
    model = RQVAE(**model_config).to(DEVICE)
    print(f"Pretraining autoencoder on {len(embeddings):,} items on {DEVICE}")
    pretrain_autoencoder(model, embeddings)

    # Start joint training with fresh AdamW moments and a new warmup schedule.
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )

    print(f"Training RQ-VAE on {len(embeddings):,} items on {DEVICE}")
    for epoch in range(1, EPOCHS + 1):
        # Shuffle before K-means to preserve the seeded initialization order.
        order = torch.randperm(len(embeddings), device=embeddings.device)
        if epoch == 1:
            model.initialize_codebooks(embeddings, KMEANS_ITERATIONS)
            usage = format_codebook_usage(model, embeddings)
            print(f"After K-means | codebook usage={usage}")

        mean_loss, mean_reconstruction = train_one_epoch(model, optimizer, embeddings, order, epoch)

        if epoch == 1 or epoch % LOG_EVERY == 0 or epoch == EPOCHS:
            if not torch.isfinite(mean_loss):
                raise ValueError(f"Training loss is not finite at epoch {epoch}")
            usage = format_codebook_usage(model, embeddings)
            print(
                f"Epoch {epoch:,}/{EPOCHS:,} | loss={mean_loss.item():.4f} "
                f"| reconstruction={mean_reconstruction.item():.4f} "
                f"| codebook usage={usage}"
            )

    save_checkpoint(model, model_config)


def save_checkpoint(model: RQVAE, model_config: dict):
    checkpoint = {
        "model_config": model_config,
        "model_state_dict": model.state_dict(),
        "epoch": EPOCHS,
    }
    CHECKPOINT_PATH.parent.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint, CHECKPOINT_PATH)
    print(f"Saved RQ-VAE to {CHECKPOINT_PATH}")


if __name__ == "__main__":
    train()
