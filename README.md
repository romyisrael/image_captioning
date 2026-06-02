# Image Captioning with ResNet & Transformer

Automatically generate natural-language captions for images using a CNN encoder and Transformer decoder, trained on the Flickr8k dataset.

---
## About the Project
During the course Deep Learning, we implemented an image captioning project. The goal of this project was to work with 2 types of models and and understand the challenges of combining them into a bimodal system.


## Architecture

```
Image → ResNet50 (frozen) → Linear Projection → [B, 49, 512]
                                                        ↓
                                             Transformer Decoder
                                           (cross-attention on image)
                                                        ↓
                                             Beam Search Decoding
                                                        ↓
                                                   Caption 
```

- **Encoder**: Pre-trained ResNet50 backbone (frozen), last two layers removed, outputs 7×7×2048 spatial features projected to 512-dim
- **Decoder**: 1-layer Transformer decoder with 8 attention heads, sinusoidal positional encoding, trained with teacher forcing
- **Decoding**: Beam search with configurable beam size and length penalty

---

## Results

| Metric | Score | Range (good models) |
|--------|-------|----------------------|
| BLEU-1 | 0.354 | 0.50–0.65 |
| BLEU-4 | 0.095 | 0.20–0.30 |
| CIDEr  | 0.801 | 0.70–1.00 |

The CIDEr score falls in the **good** range. BLEU scores are limited by the small dataset size (8K images) — a known constraint of Flickr8k vs. larger benchmarks like MS-COCO.

---

## Dataset

[Flickr8k](https://forms.illinois.edu/sec/1713398) — 8,000 images, each with 5 human-written captions (40,000 total).

**Not included in this repo** (license restrictions). Download it separately and place it as:
```
Datasets/
  Flickr8k/
    Images/
    captions.txt
```
The notebook auto-detects whether it's running locally or on Google Colab and adjusts paths accordingly.

---

## Setup

```bash
pip install torch torchvision nltk matplotlib
```

Then run the notebook cells in order. It will:
1. Build vocabulary from training captions
2. Train the model (saves best checkpoint by validation loss)
3. Evaluate with BLEU-1, BLEU-4, and CIDEr
4. Run beam search on test images

**Google Colab**: Mount your Drive and store the dataset at `/content/drive/MyDrive/Deep_learning/Datasets/Flickr8k`. The notebook handles everything else.

---

## Project Structure

```
image_captioning.ipynb   # Full pipeline: data → train → evaluate → generate
README.md
```

---

## Key Implementation Details

- **Vocabulary**: Built from training set only (no data leakage); words with frequency < 3 are mapped to `<UNK>`
- **Training**: AdamW optimizer, cross-entropy loss with label smoothing (0.1), gradient clipping (norm=1.0)
- **Mixed precision**: AMP enabled automatically when a GPU is available
- **Checkpointing**: Best model saved to Google Drive based on validation loss
- **Evaluation**: BLEU via NLTK; CIDEr via the [coco-caption](https://github.com/tylin/coco-caption) library

---

## Limitations & Future Work

- Decoder depth is 1 layer — increasing to 3–6 would likely improve BLEU-4
- Flickr8k is small; training on MS-COCO (330K images) would significantly boost performance
- Stronger vocabulary filtering and stemming could reduce noise

---

## Authors

Romy Israel & Michal Benjamin — Tel Aviv University, Deep Learning Course
