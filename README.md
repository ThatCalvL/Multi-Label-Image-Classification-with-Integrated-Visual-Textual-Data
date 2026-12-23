# Multi-Label Image Classification with Integrated Visual and Textual Data

Predicting which of 18 object classes appear in an image, given the image and a short caption.
The project began as 2024 coursework for COMP5329 and its Kaggle competition. This version
rebuilds it with recent pretrained encoders, a label-query head, partial fine-tuning and a
controlled evaluation.

## Results

Scores in % on a held-out test split of 3,000 images. Frozen-encoder heads are averaged over
three seeds; the zero-shot and fine-tuned rows are single runs.

| Model | F1 per image | F1 micro | F1 macro | mAP |
|---|---|---|---|---|
| SigLIP2 SO400M, zero-shot | 85.6 | 80.9 | 74.6 | 77.1 |
| DINOv3 ViT-B/16 + linear layer, image only | 88.4 | 85.4 | 76.7 | 82.0 |
| 2024 model: CLIP ViT-B/32 + linear layer | 88.2 | 84.8 | 77.1 | 82.1 |
| SigLIP2 SO400M + linear layer | 90.8 | 87.9 | 82.5 | 86.7 |
| SigLIP2 SO400M + label-query head | 93.3 | 91.3 | 87.3 | 91.8 |
| **SigLIP2 SO400M + label-query head, last 4 blocks fine-tuned** | **93.6** | **91.9** | **88.2** | **92.5** |

The final model improves per-image F1 on the 2024 model by 5.4 points (95% paired bootstrap
interval 4.7 to 6.1). Average precision rises for every class, and small objects such as cars, traffic lights and
bicycles improve most.

![Average precision per class for the 2024 model and the final model](docs/figures/per_class_ap.png)

*Average precision per class, with the number of test images in brackets.*

All runs are in [`results/RESULTS.md`](results/RESULTS.md) and per-class scores in
[`results/per_class.csv`](results/per_class.csv).

### Findings

Ablations are on the validation split. The caption and loss ablations use the head whose queries
start from class-name embeddings; the final model uses random ones.

- **The encoder and the head matter most.** On test, SigLIP2 SO400M with a linear layer gains
  4.6 mAP points over the 2024 model, and the label-query head adds another 5.1.
- **Fine-tuning adds little.** It gains 0.7 mAP points on test for about 2.4 hours of training.
- **Captions help slightly.** Without them, the label-query head loses 0.4 mAP points. Captions
  alone reach 74.1 mAP.
- **The loss hardly matters.** BCE, focal and asymmetric loss are within 0.5 mAP points.
- **Two ideas did not help.** Starting the label queries from class-name embeddings was worse
  than starting them at random (90.6 against 91.4 mAP). The two starts also differ in scale, so
  this shows only that this implementation did not help. Averaging the two fine-tuned models
  raised mAP by 0.2 points but not per-image F1, so the final model is a single network.

### Comparison with published work

No public model for this exact 18-class image-and-caption task was found, so there is no direct
state-of-the-art score to beat. The comparison above uses strong public checkpoints on identical
data. For context only, published mAP on the full COCO benchmark:

| Model | Input size | COCO-80 mAP |
|---|---|---|
| [ASL, TResNet-L](https://arxiv.org/abs/2009.14119) | 448 | 86.6 |
| [ML-Decoder, TResNet-XL](https://arxiv.org/abs/2111.12933) | 640 | 91.4 |
| [Query2Label, CvT-w24](https://arxiv.org/abs/2107.10834) | 384 | 91.3 |

These use 80 classes, different splits and no captions. **They cannot be ranked against the
results above.**

## Method

```
image   -> SigLIP2 image encoder (last 4 blocks tuned) -> 8x8 patch grid + pooled --+
                                                                                    +-> decoder with one query -> 18 logits
caption -> SigLIP2 text encoder (frozen) ---------------> 32 tokens + pooled -------+   per label (2 layers)
```

[`docs/METHODOLOGY.md`](docs/METHODOLOGY.md) covers the protocol, training settings and
limitations.

## Reproducing the results

Requires Python 3.11 or later and a GPU or Apple Silicon Mac. `requirements.lock` records the
exact versions used.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.lock && pip install -e . --no-deps
pytest
```

Unzip the competition data so that `data/COMP5329S1A2Dataset/` contains `train.csv`, `test.csv`
and `data/`. Then run:

```bash
# 1. Cache encoder features (about 40 minutes for SO400M on an M1 Pro)
for b in clip-b32 siglip2-b16 dinov3-b16 siglip2-so400m; do python -m mlic.extract $b; done

# 2. Train the heads, ablations, fine-tuned models and ensembles (about 5.5 hours)
bash scripts/run_experiments.sh

# 3. Build the tables and figure
python -m mlic.report --baseline clip-b32_legacy_bce_both \
  --final siglip2-so400m_finetune_both_b4_randomq

# 4. Write a Kaggle submission
python -m mlic.extract siglip2-so400m --split test
python -m mlic.submit artifacts/submission.csv \
  siglip2-so400m_finetune_both_b4_randomq/seed0 --threshold 0.55
```

DINOv3 weights have their own licence, which you may need to accept on Hugging Face. Features
and checkpoints are written to `artifacts/` (about 19 GB), which git ignores.

## Repository layout

| Path | Content |
|---|---|
| `src/mlic/` | Data, encoders, heads, losses, training, evaluation |
| `scripts/run_experiments.sh` | The experiments behind the results tables |
| `results/` | Generated tables |
| `docs/` | Methodology and figures |
| `tests/` | Unit tests |
| `legacy/` | The 2024 notebooks and report, with [known issues](legacy/README.md) |
