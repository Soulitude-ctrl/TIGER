"""Build TIGER input sequences and next-item labels from Semantic IDs."""

import json
from itertools import accumulate
from pathlib import Path
from zlib import crc32

import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset

from semantic_ids import load_semantic_ids

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_PATH = PROJECT_ROOT / "checkpoint" / "beauty" / "dataset.json"
SEMANTIC_IDS_PATH = PROJECT_ROOT / "checkpoint" / "beauty" / "semantic_ids.json"

PAD_TOKEN_ID = 0
EOS_TOKEN_ID = 1
NUM_USER_TOKENS = 2_000


class SemanticVocabulary:
    def __init__(self, codebook_sizes: tuple[int, ...]):
        self.codebook_sizes = codebook_sizes
        # Reserve a separate token interval for each position of a Semantic ID.
        boundaries = tuple(accumulate(codebook_sizes, initial=EOS_TOKEN_ID + 1))
        self.sid_offsets = boundaries[:-1]
        self.user_offset = boundaries[-1]
        self.vocab_size = self.user_offset + NUM_USER_TOKENS

    def encode_sid(self, sid: tuple[int, ...]):
        tokens = []
        for code, size, offset in zip(sid, self.codebook_sizes, self.sid_offsets, strict=True):
            if not 0 <= code < size:
                raise ValueError(f"Code {code} is out of range in Semantic ID {sid}")
            tokens.append(offset + code)

        return tuple(tokens)

    def encode_user(self, user_id: str):
        # Map each user to a stable bucket shared across splits.
        bucket = crc32(user_id.encode("utf-8")) % NUM_USER_TOKENS
        return self.user_offset + bucket


class TIGERDataset(Dataset):
    def __init__(
            self,
            split: str,
            dataset_path: Path = DATASET_PATH,
            semantic_ids_path: Path = SEMANTIC_IDS_PATH,
    ):
        with dataset_path.open(encoding="utf-8") as file:
            data = json.load(file)
        self.max_history = data["max_history"]

        item_to_sid, _, codebook_sizes = load_semantic_ids(semantic_ids_path)
        self.vocabulary = SemanticVocabulary(codebook_sizes)
        self.item_tokens = {
            item_id: self.vocabulary.encode_sid(sid)
            for item_id, sid in item_to_sid.items()
        }
        self.samples = self._build_samples(data["users"], split)

    def _build_samples(self, users: dict, split: str):
        samples = []
        for user_id, user_splits in users.items():
            user_token = self.vocabulary.encode_user(user_id)
            sequence = [self.item_tokens[item_id] for item_id in user_splits["train"]]

            if split == "train":
                # Share one sequence across all targets with nonempty histories.
                for target_index in range(1, len(sequence)):
                    samples.append((user_token, sequence, target_index))
                continue

            # The validation item is already known at test time.
            if split == "test":
                sequence.append(self.item_tokens[user_splits["validation"]])

            target_index = len(sequence)
            sequence.append(self.item_tokens[user_splits[split]])
            samples.append((user_token, sequence, target_index))

        return samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index: int):
        user_token, sequence, target_index = self.samples[index]

        # Truncate by item count before flattening each SID into tokens.
        start = max(0, target_index - self.max_history)
        input_ids = [user_token]
        for tokens in sequence[start:target_index]:
            input_ids.extend(tokens)

        labels = (*sequence[target_index], EOS_TOKEN_ID)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }


def collate_batch(samples: list[dict[str, torch.Tensor]]):
    # Only histories vary in length. Each label is one SID followed by EOS.
    input_ids = pad_sequence(
        [sample["input_ids"] for sample in samples],
        batch_first=True,
        padding_value=PAD_TOKEN_ID,
    )

    return {
        "input_ids": input_ids,
        "attention_mask": input_ids.ne(PAD_TOKEN_ID).long(),
        "labels": torch.stack([sample["labels"] for sample in samples]),
    }
