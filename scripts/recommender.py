"""Train a T5 recommender to predict the next item's Semantic ID."""

import math
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from transformers import T5Config, T5ForConditionalGeneration

from dataset import EOS_TOKEN_ID, PAD_TOKEN_ID, TIGERDataset, collate_batch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT_PATH = PROJECT_ROOT / "checkpoint" / "beauty" / "recommender.pt"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
USE_BF16 = True
SEED = 42

D_MODEL = 384
D_KV = 64
D_FF = 1024
NUM_ENCODER_LAYERS = 4
NUM_DECODER_LAYERS = 4
NUM_HEADS = 6
DROPOUT = 0.1

BATCH_SIZE = 256
GRAD_ACCUM_STEPS = 1

MAX_STEPS = 30_000
LEARNING_RATE = 3e-4
ADAM_BETAS = (0.9, 0.999)
WEIGHT_DECAY = 0.01
MAX_GRAD_NORM = 1.0

WARMUP_STEPS = 250
DECAY_LR_STEPS = 1_500

LOG_EVERY = 100
VALIDATE_EVERY = 500
EARLY_STOP_PATIENCE = 8


def build_model(vocab_size: int):
    config = T5Config(
        vocab_size=vocab_size,
        d_model=D_MODEL,
        d_kv=D_KV,
        d_ff=D_FF,
        num_layers=NUM_ENCODER_LAYERS,
        num_decoder_layers=NUM_DECODER_LAYERS,
        num_heads=NUM_HEADS,
        dropout_rate=DROPOUT,
        feed_forward_proj="relu",
        pad_token_id=PAD_TOKEN_ID,
        eos_token_id=EOS_TOKEN_ID,
    )
    config.update({"decoder_start_token_id": PAD_TOKEN_ID})

    return T5ForConditionalGeneration(config)


def build_optimizer(model: T5ForConditionalGeneration):
    # Keep normalization scales and biases out of weight decay.
    decay, no_decay = [], []
    for parameter in model.parameters():
        if parameter.requires_grad:
            (decay if parameter.ndim >= 2 else no_decay).append(parameter)

    return torch.optim.AdamW(
        [
            {"params": decay, "weight_decay": WEIGHT_DECAY},
            {"params": no_decay, "weight_decay": 0.0},
        ],
        lr=LEARNING_RATE,
        betas=ADAM_BETAS,
    )


def build_loader(dataset: TIGERDataset, training: bool):
    return DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=training,
        drop_last=training,
        collate_fn=collate_batch,
        pin_memory=DEVICE.type == "cuda",
    )


def learning_rate_at(step: int):
    # Linear warmup, constant learning rate, then inverse square root decay.
    if step <= WARMUP_STEPS:
        return LEARNING_RATE * step / WARMUP_STEPS

    return LEARNING_RATE * math.sqrt(DECAY_LR_STEPS / max(DECAY_LR_STEPS, step))


def training_batches(loader: DataLoader):
    # Start a new shuffled pass each time the loader is exhausted.
    while True:
        yield from loader


def batch_loss(
        model: T5ForConditionalGeneration,
        batch: dict[str, torch.Tensor],
        use_bf16: bool,
):
    inputs = {name: value.to(DEVICE, non_blocking=True) for name, value in batch.items()}
    with torch.autocast(device_type=DEVICE.type, dtype=torch.bfloat16, enabled=use_bf16):
        return model(**inputs, use_cache=False).loss


@torch.inference_mode()
def validation_loss(
        model: T5ForConditionalGeneration,
        loader: DataLoader,
        use_bf16: bool,
):
    model.eval()
    loss_sum = torch.zeros((), device=DEVICE)
    sample_count = 0

    for batch in loader:
        batch_size = len(batch["labels"])
        loss_sum += batch_loss(model, batch, use_bf16) * batch_size
        sample_count += batch_size

    return (loss_sum / sample_count).item()


def save_checkpoint(model: T5ForConditionalGeneration, step: int, loss: float):
    checkpoint = {
        "model_config": model.config.to_dict(),
        "model_state_dict": model.state_dict(),
        "step": step,
        "validation_loss": loss,
        "training_config": {
            "seed": SEED,
            "batch_size": BATCH_SIZE,
            "grad_accum_steps": GRAD_ACCUM_STEPS,
            "max_steps": MAX_STEPS,
            "optimizer": "AdamW",
            "betas": ADAM_BETAS,
            "weight_decay": WEIGHT_DECAY,
            "max_grad_norm": MAX_GRAD_NORM,
            "learning_rate": LEARNING_RATE,
            "warmup_steps": WARMUP_STEPS,
            "decay_lr_steps": DECAY_LR_STEPS,
            "validate_every": VALIDATE_EVERY,
            "early_stop_patience": EARLY_STOP_PATIENCE,
        },
    }
    CHECKPOINT_PATH.parent.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint, CHECKPOINT_PATH)


def train():
    torch.manual_seed(SEED)
    use_bf16 = USE_BF16 and DEVICE.type == "cuda" and torch.cuda.is_bf16_supported()

    train_data = TIGERDataset("train")
    validation_data = TIGERDataset("validation")
    train_loader = build_loader(train_data, training=True)
    validation_loader = build_loader(validation_data, training=False)

    model = build_model(train_data.vocabulary.vocab_size).to(DEVICE)
    optimizer = build_optimizer(model)
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    print(
        f"Training T5 on {DEVICE} | parameters={parameter_count:,} "
        f"| batch size={BATCH_SIZE * GRAD_ACCUM_STEPS} | bf16={use_bf16} "
    )

    batches = training_batches(train_loader)
    best_loss = math.inf
    best_step = 0
    stale_checks = 0
    last_log_step = 0
    running_loss = torch.zeros((), device=DEVICE)

    model.train()
    for step in range(1, MAX_STEPS + 1):
        lr = learning_rate_at(step)
        for group in optimizer.param_groups:
            group["lr"] = lr

        # Average gradients across microbatches before each optimizer update.
        optimizer.zero_grad(set_to_none=True)
        step_loss = torch.zeros((), device=DEVICE)
        for _ in range(GRAD_ACCUM_STEPS):
            loss = batch_loss(model, next(batches), use_bf16) / GRAD_ACCUM_STEPS
            loss.backward()
            step_loss += loss.detach()

        # Track the largest pre-clipping norm in each logging interval.
        torch.nn.utils.clip_grad_norm_(model.parameters(), MAX_GRAD_NORM)
        optimizer.step()
        running_loss += step_loss

        if step % LOG_EVERY == 0 or step == MAX_STEPS:
            if not torch.isfinite(running_loss):
                raise FloatingPointError(f"Non-finite training loss at step {step:,} (lr={lr:.3g})")
            mean_loss = running_loss.item() / (step - last_log_step)
            print(
                f"Step {step:,}/{MAX_STEPS:,} | train loss={mean_loss:.4f} | lr={lr:.3g} "
            )
            running_loss.zero_()
            last_log_step = step

        if step % VALIDATE_EVERY != 0 and step != MAX_STEPS:
            continue

        val_loss = validation_loss(model, validation_loader, use_bf16)
        if not math.isfinite(val_loss):
            raise ValueError(f"Validation loss is not finite at step {step}")
        print(f"Step {step:,} | validation loss={val_loss:.4f}")

        # Patience counts validation checks, not training steps.
        if val_loss < best_loss:
            save_checkpoint(model, step, val_loss)
            best_loss = val_loss
            best_step = step
            stale_checks = 0
        else:
            stale_checks += 1
            if 0 < EARLY_STOP_PATIENCE <= stale_checks:
                print(
                    f"Early stopping at step {step:,} after "
                    f"{stale_checks} validation checks without improvement"
                )
                break
        model.train()

    print(f"Best validation loss={best_loss:.4f} at step {best_step:,} | {CHECKPOINT_PATH}")


if __name__ == "__main__":
    train()
