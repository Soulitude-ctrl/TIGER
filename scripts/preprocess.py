"""Prepare Amazon Beauty for next-item recommendation."""

import ast
import json
from collections import defaultdict
from pathlib import Path

MIN_REVIEWS = 5
MAX_HISTORY = 20
ITEM_FIELDS = ("title", "price", "brand", "categories")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REVIEWS_PATH = PROJECT_ROOT / "amazon_reviews" / "beauty" / "Beauty_5.json"
METADATA_PATH = PROJECT_ROOT / "amazon_reviews" / "beauty" / "meta_Beauty.json"
OUTPUT_PATH = PROJECT_ROOT / "checkpoint" / "beauty" / "dataset.json"


def load_user_splits(reviews_path: Path):
    reviews_by_user = defaultdict(list)

    with reviews_path.open(encoding="utf-8-sig") as file:
        for line in file:
            review = json.loads(line)

            user_id = review["reviewerID"]
            item_id = review["asin"]
            timestamp = review["unixReviewTime"]

            reviews_by_user[user_id].append((timestamp, item_id))

    users = {}
    for user_id, reviews in reviews_by_user.items():
        if len(reviews) < MIN_REVIEWS:
            continue

        # Sort by timestamp only to preserve file order for ties.
        reviews.sort(key=lambda review: review[0])
        sequence = [item_id for _, item_id in reviews]

        # Hold out the last two items for validation and testing.
        users[user_id] = {
            "train": sequence[:-2],
            "validation": sequence[-2],
            "test": sequence[-1],
        }

    return users


def load_item_metadata(metadata_path: Path, item_ids: set[str]):
    items = {}

    with metadata_path.open(encoding="utf-8-sig") as file:
        for line in file:
            # Each metadata line is a Python dictionary literal.
            metadata = ast.literal_eval(line.strip())
            item_id = metadata["asin"]

            if item_id not in item_ids:
                continue

            # Keep missing fields as None for the text builder.
            items[item_id] = {field: metadata.get(field) for field in ITEM_FIELDS}

    missing_ids = item_ids.difference(items)
    if missing_ids:
        raise ValueError(f"{len(missing_ids)} items have no metadata in {metadata_path}")

    return items


def write_dataset(output_path: Path, dataset: dict):
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", encoding="utf-8") as output_file:
        json.dump(dataset, output_file, ensure_ascii=False)
        output_file.write("\n")


def preprocess(reviews_path: Path, metadata_path: Path, output_path: Path):
    print("Loading reviews and building user splits...")
    users = load_user_splits(reviews_path)

    if not users:
        raise ValueError(f"No users with at least {MIN_REVIEWS} reviews in {reviews_path}")

    print("Collecting item IDs...")
    item_ids = set()
    for split in users.values():
        item_ids.update(split["train"])
        item_ids.add(split["validation"])
        item_ids.add(split["test"])

    print("Loading item metadata...")
    items = load_item_metadata(metadata_path, item_ids)

    print("Writing dataset...")
    dataset = {
        "max_history": MAX_HISTORY,
        "items": items,
        "users": users,
    }
    write_dataset(output_path, dataset)

    train_interactions = sum(len(split["train"]) for split in users.values())

    print(f"Users: {len(users):,} | Items: {len(items):,}")
    print(
        f"Interactions: train={train_interactions:,}, "
        f"validation={len(users):,}, test={len(users):,}"
    )
    print(f"Saved to {output_path}")


if __name__ == "__main__":
    preprocess(REVIEWS_PATH, METADATA_PATH, OUTPUT_PATH)
