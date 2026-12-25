# TIGER

[![Python](https://img.shields.io/badge/Python-3.14-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.16-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Transformers](https://img.shields.io/badge/Transformers-5.27-FFD21E?logo=huggingface&logoColor=black)](https://github.com/huggingface/transformers)
[![Paper](https://img.shields.io/badge/arXiv-2305.05065-B31B1B?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2305.05065)

An unofficial PyTorch implementation of [*Recommender Systems with Generative
Retrieval*](https://arxiv.org/abs/2305.05065) on Amazon Beauty.

**TIGER** predicts the next item by generating its **Semantic ID** one token at a time. This repository covers the full
pipeline, from raw reviews and item metadata to ranked recommendations.

The model weights are hosted in [TIGER-Beauty](https://huggingface.co/Soulitude/TIGER-Beauty).

## Model Architecture

![TIGER](./paper/architecture.png)

## Project structure

```text
TIGER/
├── amazon_reviews/
│   └── beauty/                         
│       ├── Beauty_5.json               # User reviews and interaction timestamps
│       └── meta_Beauty.json            # Item metadata
├── checkpoint/
│   └── beauty/                         
│       ├── dataset.json                # Item attributes and user sequence splits
│       ├── item_embeddings.pt          # Sentence-T5 item embeddings
│       ├── rqvae.pt                    # Trained RQ-VAE
│       ├── semantic_ids.json           # Item-to-Semantic-ID mapping
│       └── recommender.pt              # Best T5 checkpoint by validation loss
├── models/
│   └── sentence-t5-base/               
│       ├── 1_Pooling/                  # Pooling configuration
│       ├── 2_Dense/                    # Projection layer
│       └── ...                         # Model weights, tokenizer and configuration
├── paper/
│   └── Original paper
├── scripts/
│   ├── __init__.py
│   ├── preprocess.py                   # Prepare item metadata and split user histories
│   ├── embed_items.py                  # Encode item descriptions with Sentence-T5
│   ├── rqvae.py                        # Train the residual quantizer and autoencoder
│   ├── semantic_ids.py                 # Export unique Semantic IDs
│   ├── dataset.py                      # Build token sequences, labels and batches
│   ├── recommender.py                  # Train the T5 next-item recommender
│   └── evaluate.py                     # Run beam search and compute Recall and NDCG
├── .gitignore
├── README.md
└── requirements.txt                    # Python dependencies
```

## Setup

### Prepare Amazon Beauty

Use
the [Amazon product data](https://cseweb.ucsd.edu/~jmcauley/datasets/amazon/links.html).
Download the two **Beauty** archives, decompress them and place the files at the paths shown below.

| Source                                                                                                      | Required local path                      |
|-------------------------------------------------------------------------------------------------------------|------------------------------------------|
| [5-core reviews](https://snap.stanford.edu/data/amazon/productGraph/categoryFiles/reviews_Beauty_5.json.gz) | `amazon_reviews/beauty/Beauty_5.json`    |
| [Product metadata](https://snap.stanford.edu/data/amazon/productGraph/categoryFiles/meta_Beauty.json.gz)    | `amazon_reviews/beauty/meta_Beauty.json` |

### Download Sentence-T5

The item encoder
loads [sentence-transformers/sentence-t5-base](https://huggingface.co/sentence-transformers/sentence-t5-base) from disk.
Run this once from the repository root with the virtual environment active.

```bash
python -c "from huggingface_hub import snapshot_download; \
snapshot_download('sentence-transformers/sentence-t5-base', \
local_dir='models/sentence-t5-base', \
allow_patterns=['*.json', '*.safetensors', 'spiece.model'])"
```

## Training and Evaluation

Run these commands in order from the repository root.

```bash
python scripts/preprocess.py
python scripts/embed_items.py
python scripts/rqvae.py
python scripts/semantic_ids.py
python scripts/recommender.py
python scripts/evaluate.py
```

1. **Prepare sequences.** Sort each user's reviews by time. Hold out the last item for testing and the preceding item
   for validation. Each training item after the first becomes a target with up to 20 preceding items as history.
2. **Encode items.** Sentence-T5 encodes title, price, brand and categories into a normalized 768-dimensional vector for
   each item in the catalog.
3. **Train RQ-VAE.** Pretrain the autoencoder, initialize three codebooks with residual K-means, then jointly train the
   encoder, quantizer and decoder.
4. **Assign Semantic IDs.** Append a suffix to each three-code prefix. Items sharing a prefix receive consecutive
   suffixes starting at zero in ASIN order.
5. **Train the recommender.** A randomly initialized T5 reads a hashed user token and the historical item tokens. It
   predicts the next item's four tokens followed by EOS. The script saves the checkpoint with the lowest validation
   loss.
6. **Evaluate.** Decode 20 beams per user, discard invalid sequences and remove duplicate items while preserving rank.
   Compute Recall and NDCG at 5 and 10 over all users. Test histories include the validation item.

## Configuration

| Component       | Current defaults                                                                                               |
|-----------------|----------------------------------------------------------------------------------------------------------------|
| RQ-VAE          | 768 → 512 → 256 → 128 → 32 encoder, 3 codebooks of 256 entries, commitment weight 0.5                          |
| RQ-VAE training | 100 pretraining epochs, 100 K-means iterations per level, 3,000 joint epochs, AdamW, batch size 1,024          |
| Vocabulary      | 2,000 user buckets, 4 × 256 item tokens, PAD and EOS, 3,026 tokens total                                       |
| Recommender     | 14.54M parameters, 4 encoder and 4 decoder layers, width 384, 6 heads of size 64, FFN width 1,024, dropout 0.1 |
| Optimization    | AdamW, batch size 256, peak learning rate 3e-4, weight decay 0.01, gradient norm limit 1.0, seed 42            |
| Schedule        | 250 warmup steps, constant through step 1,500, then inverse square root decay                                  |
| Model selection | Up to 30,000 updates, validation every 500 steps, early stopping after 8 checks without improvement            |

**Differences from the paper.**
The [original implementation details](https://proceedings.neurips.cc/paper_files/paper/2023/file/20dcab0f14046a5c6b02b61da9f13229-Paper-Conference.pdf#page=6)
specify T5X, input dimension 128 and 200,000 training steps for Beauty. This implementation uses Hugging Face T5 with
the settings above. The paper also reports Adagrad, a commitment weight of 0.25 and 20,000 epochs for RQ-VAE.

## Results

Amazon Beauty test set, with one held-out item per user. Higher scores are better.

| Model            | Recall@5 | NDCG@5 | Recall@10 | NDCG@10 |
|------------------|---------:|-------:|----------:|--------:|
| TIGER (ours)     |   0.0332 | 0.0207 |    0.0547 |  0.0276 |
| TIGER (original) |   0.0454 | 0.0321 |    0.0648 |  0.0384 |
