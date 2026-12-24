"""Export unique item Semantic IDs from a trained RQ-VAE."""

import json
from collections import Counter
from pathlib import Path

import torch

from rqvae import RQVAE

PROJECT_ROOT = Path(__file__).resolve().parents[1]
EMBEDDINGS_PATH = PROJECT_ROOT / "checkpoint" / "beauty" / "item_embeddings.pt"
CHECKPOINT_PATH = PROJECT_ROOT / "checkpoint" / "beauty" / "rqvae.pt"
OUTPUT_PATH = PROJECT_ROOT / "checkpoint" / "beauty" / "semantic_ids.json"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
BATCH_SIZE = 1024


def load_semantic_ids(path: Path = OUTPUT_PATH):
    with path.open(encoding="utf-8") as file:
        data = json.load(file)

    # Tuples can serve as keys in the reverse lookup.
    item_to_sid = {item_id: tuple(sid) for item_id, sid in data["item_to_sid"].items()}
    sid_to_item = {sid: item_id for item_id, sid in item_to_sid.items()}

    if len(sid_to_item) != len(item_to_sid):
        raise ValueError(f"Duplicate Semantic IDs in {path}")

    return item_to_sid, sid_to_item, tuple(data["codebook_sizes"])


@torch.inference_mode()
def encode_items(model: RQVAE, embeddings: torch.Tensor):
    batches = []
    for batch in embeddings.split(BATCH_SIZE):
        batch = batch.to(device=DEVICE, dtype=torch.float32)
        batches.append(model.encode_codes(batch).cpu())

    return torch.cat(batches).tolist()


def assign_suffixes(item_ids: list[str], codes: list[list[int]], codebook_size: int):
    prefix_counts = Counter()
    item_to_sid = {}

    # Assign suffixes in item ID order within each shared prefix.
    for item_id, code in sorted(zip(item_ids, codes, strict=True)):
        prefix = tuple(code)
        suffix = prefix_counts[prefix]
        if suffix >= codebook_size:
            raise ValueError(
                f"Prefix {prefix} has more than {codebook_size} items, "
                "which exceeds the collision-suffix vocabulary"
            )
        item_to_sid[item_id] = (*prefix, suffix)
        prefix_counts[prefix] += 1

    collision_groups = sum(count > 1 for count in prefix_counts.values())
    return item_to_sid, collision_groups


def export_semantic_ids():
    data = torch.load(EMBEDDINGS_PATH, map_location="cpu", weights_only=True)
    checkpoint = torch.load(CHECKPOINT_PATH, map_location="cpu", weights_only=True)

    item_ids = data["asins"]
    embeddings = data["embeddings"]
    model_config = checkpoint["model_config"]
    if not item_ids or len(set(item_ids)) != len(item_ids):
        raise ValueError("Expected a non-empty list of unique ASINs")
    if embeddings.shape != (len(item_ids), model_config["input_dim"]):
        raise ValueError("Expected one embedding row per ASIN matching the RQ-VAE input width")

    model = RQVAE(**model_config)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(DEVICE).eval()
    codes = encode_items(model, embeddings)

    codebook_size = model_config["codebook_size"]
    item_to_sid, collision_groups = assign_suffixes(item_ids, codes, codebook_size)

    # The final position stores the collision suffix.
    output = {
        "codebook_sizes": [codebook_size] * (model_config["num_levels"] + 1),
        "item_to_sid": item_to_sid,
    }
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT_PATH.open(mode="w", encoding="utf-8") as file:
        json.dump(output, file, ensure_ascii=False)
        file.write("\n")

    print(f"Saved {len(item_to_sid):,} Semantic IDs to {OUTPUT_PATH}")
    print(f"Prefixes shared by multiple items: {collision_groups:,}")


if __name__ == "__main__":
    export_semantic_ids()
