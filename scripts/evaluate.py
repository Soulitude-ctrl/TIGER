"""Evaluate the trained TIGER recommender on next-item prediction."""

import math
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import T5Config, T5ForConditionalGeneration

from dataset import EOS_TOKEN_ID, PAD_TOKEN_ID, TIGERDataset, collate_batch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT_PATH = PROJECT_ROOT / "checkpoint" / "beauty" / "recommender.pt"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

SPLIT = "test"
BATCH_SIZE = 32
NUM_BEAMS = 20
TOP_K = (5, 10)


def load_recommender():
    if not CHECKPOINT_PATH.is_file():
        raise FileNotFoundError(f"Run scripts/recommender.py first to create {CHECKPOINT_PATH}")

    checkpoint = torch.load(CHECKPOINT_PATH, map_location="cpu", weights_only=True)
    config = T5Config.from_dict(checkpoint["model_config"])
    model = T5ForConditionalGeneration(config)
    model.load_state_dict(checkpoint["model_state_dict"])
    print(f"Loaded checkpoint from step {checkpoint['step']:,} on {DEVICE}")

    return model.to(DEVICE).eval()


def generate_beams(
    model: T5ForConditionalGeneration,
    batch: dict[str, torch.Tensor],
    sid_length: int,
):
    sequences = model.generate(
        input_ids=batch["input_ids"].to(DEVICE, non_blocking=True),
        attention_mask=batch["attention_mask"].to(DEVICE, non_blocking=True),
        num_beams=NUM_BEAMS,
        num_return_sequences=NUM_BEAMS,
        max_new_tokens=sid_length + 1,
        do_sample=False,
        length_penalty=0.0,
        decoder_start_token_id=PAD_TOKEN_ID,
        pad_token_id=PAD_TOKEN_ID,
        eos_token_id=EOS_TOKEN_ID,
        return_dict_in_generate=False,
    )
    # Group the flat output by user while preserving beam order.
    batch_size = len(batch["labels"])
    return sequences.unflatten(0, (batch_size, NUM_BEAMS)).cpu().tolist()


def rank_items(
    beams: list[list[int]],
    token_to_item: dict[tuple[int, ...], str],
    sid_length: int,
):
    items = []
    invalid_count = 0
    for tokens in beams:
        # T5 returns the decoder start token before the generated SID and EOS.
        if len(tokens) != sid_length + 2 or tokens[-1] != EOS_TOKEN_ID:
            invalid_count += 1
            continue
        item_id = token_to_item.get(tuple(tokens[1:-1]))
        if item_id is None:
            invalid_count += 1
            continue
        items.append(item_id)

    # Keep the first occurrence of each item without penalizing duplicates.
    return list(dict.fromkeys(items)), invalid_count


def target_rank(ranking: list[str], target: str, max_k: int):
    for rank, item_id in enumerate(ranking[:max_k], start=1):
        if item_id == target:
            return rank
    return None


@torch.inference_mode()
def evaluate():
    if SPLIT not in ("validation", "test"):
        raise ValueError("SPLIT must be validation or test")
    if not TOP_K or min(TOP_K) < 1:
        raise ValueError("TOP_K must contain positive cutoffs")
    max_k = max(TOP_K)
    if NUM_BEAMS < max_k:
        raise ValueError("NUM_BEAMS must be at least the largest TOP_K cutoff")

    dataset = TIGERDataset(SPLIT)
    if not len(dataset):
        raise ValueError(f"No examples in the {SPLIT} split")

    sid_length = len(dataset.vocabulary.codebook_sizes)
    token_to_item = {tokens: item_id for item_id, tokens in dataset.item_tokens.items()}
    model = load_recommender()
    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        collate_fn=collate_batch,
        pin_memory=DEVICE.type == "cuda",
    )

    hits = dict.fromkeys(TOP_K, 0)
    ndcg_sums = dict.fromkeys(TOP_K, 0.0)
    invalid_count = 0
    users_with_k_items = 0

    for batch in tqdm(loader, desc=f"Evaluating {SPLIT}"):
        labels = batch["labels"].tolist()
        grouped_beams = generate_beams(model, batch, sid_length)
        for beams, label in zip(grouped_beams, labels, strict=True):
            # Remove the trailing EOS before looking up the target item.
            target = token_to_item[tuple(label[:-1])]
            ranking, invalid = rank_items(beams, token_to_item, sid_length)
            invalid_count += invalid
            if len(ranking) >= max_k:
                users_with_k_items += 1

            rank = target_rank(ranking, target, max_k)
            if rank is None:
                continue

            # With one relevant item per user, ideal DCG is 1.
            discount = 1 / math.log2(rank + 1)
            for cutoff in TOP_K:
                if rank <= cutoff:
                    hits[cutoff] += 1
                    ndcg_sums[cutoff] += discount

    sample_count = len(dataset)
    for cutoff in TOP_K:
        print(f"Recall@{cutoff}: {hits[cutoff] / sample_count:.5f}")
        print(f"NDCG@{cutoff}:   {ndcg_sums[cutoff] / sample_count:.5f}")
    print(f"Invalid beams: {invalid_count / (sample_count * NUM_BEAMS):.2%}")
    print(f"Users with at least {max_k} unique candidates: {users_with_k_items:,}/{sample_count:,}")


if __name__ == "__main__":
    evaluate()
