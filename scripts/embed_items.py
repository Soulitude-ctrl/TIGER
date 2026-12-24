"""Encode Amazon Beauty items with the local Sentence-T5 checkpoint."""

import json
from pathlib import Path

import torch
from safetensors.torch import load_file
from torch.nn import functional as F
from tqdm import tqdm
from transformers import AutoTokenizer, PreTrainedTokenizerBase, T5EncoderModel

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_PATH = PROJECT_ROOT / "checkpoint" / "beauty" / "dataset.json"
MODEL_DIR = PROJECT_ROOT / "models" / "sentence-t5-base"
OUTPUT_PATH = PROJECT_ROOT / "checkpoint" / "beauty" / "item_embeddings.pt"

BATCH_SIZE = 32
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def build_item_text(item: dict):
    parts = []

    for field in ("title", "price", "brand"):
        value = item.get(field)
        if value is None:
            continue

        text = str(value).strip()
        if text:
            parts.append(f"{field.capitalize()}: {text}")

    categories = []
    for path in item.get("categories") or []:
        if path:
            categories.append(" > ".join(path))

    if categories:
        parts.append(f"Categories: {' | '.join(categories)}")

    return ". ".join(parts)


def load_model():
    with (MODEL_DIR / "sentence_bert_config.json").open(encoding="utf-8") as file:
        max_length = json.load(file)["max_seq_length"]

    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR, local_files_only=True)
    encoder = T5EncoderModel.from_pretrained(
        MODEL_DIR,
        local_files_only=True,
        use_safetensors=True,
        dtype=torch.float32,
    ).to(DEVICE).eval()

    # Sentence-T5 stores its projection separately from the T5 encoder.
    projection_path = MODEL_DIR / "2_Dense" / "model.safetensors"
    projection_weight = load_file(projection_path)["linear.weight"]
    projection_weight = projection_weight.to(device=DEVICE, dtype=encoder.dtype)

    return tokenizer, encoder, projection_weight, max_length


@torch.inference_mode()
def encode_batch(
        texts: list[str],
        tokenizer: PreTrainedTokenizerBase,
        encoder: T5EncoderModel,
        projection_weight: torch.Tensor,
        max_length: int,
):
    inputs = tokenizer(
        texts,
        padding=True,
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
    ).to(DEVICE)
    token_embeddings = encoder(**inputs).last_hidden_state

    # Average only non-padding tokens in each item description.
    mask = inputs["attention_mask"].unsqueeze(-1)
    token_sum = (token_embeddings * mask).sum(dim=1)
    token_count = mask.sum(dim=1)
    pooled = token_sum / token_count

    projected = F.linear(pooled, projection_weight)
    return F.normalize(projected, dim=-1)


def embed_items():
    print(f"Loading items from {DATASET_PATH}")
    with DATASET_PATH.open(encoding="utf-8") as file:
        items = json.load(file)["items"]
    if not items:
        raise ValueError(f"No items in {DATASET_PATH}")

    print(f"Loading tokenizer and encoder from {MODEL_DIR}")
    tokenizer, encoder, projection_weight, max_length = load_model()

    # Each row corresponds to the item ID at the same index.
    item_ids = sorted(items)
    num_items = len(item_ids)
    embedding_size = projection_weight.shape[0]
    item_embeddings = torch.empty(
        (num_items, embedding_size),
        dtype=projection_weight.dtype,
        device="cpu",
    )

    print(f"Encoding {num_items:,} items on {DEVICE}")
    batch_starts = range(0, num_items, BATCH_SIZE)
    for start in tqdm(batch_starts, desc="Encoding items", unit="batch"):
        end = min(start + BATCH_SIZE, num_items)
        batch_ids = item_ids[start:end]
        texts = [build_item_text(items[item_id]) for item_id in batch_ids]
        batch_embeddings = encode_batch(texts, tokenizer, encoder, projection_weight, max_length)
        item_embeddings[start:end] = batch_embeddings.cpu()

    if not torch.isfinite(item_embeddings).all():
        raise ValueError("Encoded item embeddings contain non-finite values")

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    torch.save(
        {"asins": item_ids, "embeddings": item_embeddings},
        OUTPUT_PATH,
    )

    print(f"Saved embeddings of shape {tuple(item_embeddings.shape)} to {OUTPUT_PATH}")


if __name__ == "__main__":
    embed_items()
