# Multi-Label Image Classification with Integrated Visual and Textual Data

Predicting which of 18 object classes appear in an image, given the image and a short caption.
The project began as 2024 coursework for COMP5329 and its Kaggle competition. This version
rebuilds it with recent pretrained encoders, a label-query head, partial fine-tuning and a
controlled evaluation.

## Results

### Against current encoders

![Bar chart of mAP on the 18-class test split. Ours 92.5, SigLIP2 SO400M 86.7, SigLIP2 ViT-B/16 84.7, DINOv3 ViT-B/16 82.0, CLIP ViT-B/32 77.4.](docs/figures/encoders_18_class.png)

Scores in % on a held-out test split of 3,000 images. Every model was trained and tested on the
same images. The public encoders are frozen and get a linear layer, the usual way to compare
encoders, and their rows are averaged over three seeds. Our model is a single run.

| Model | Input | F1 per image | F1 micro | F1 macro | mAP |
|---|---|---|---|---|---|
| [CLIP ViT-B/32](https://arxiv.org/abs/2103.00020) | image | 86.0 | 82.4 | 71.2 | 77.4 |
| [DINOv3 ViT-B/16](https://arxiv.org/abs/2508.10104) | image | 88.4 | 85.4 | 76.7 | 82.0 |
| [SigLIP2 ViT-B/16](https://arxiv.org/abs/2502.14786) | image | 89.4 | 86.2 | 78.8 | 84.7 |
| [SigLIP2 SO400M](https://arxiv.org/abs/2502.14786) | image and caption | 90.8 | 87.9 | 82.5 | 86.7 |
| **Ours: SigLIP2 SO400M, label-query head, last 4 blocks fine-tuned** | image and caption | **93.6** | **91.9** | **88.2** | **92.5** |

Our model scores highest on every metric. It is 5.8 mAP points ahead of the same encoder with a
linear layer and the same inputs: the label-query head adds 5.1 and fine-tuning 0.7.

All runs are in [`results/RESULTS.md`](results/RESULTS.md).

### Against published models on COCO-80

![Bar chart of mAP on COCO-80. ADDS 93.5, ML-Decoder 91.4, ProCI 91.4, Query2Label 91.3, our first baseline 90.1.](docs/figures/coco80.png)

COCO-80 is the standard benchmark for this task: images only, 80 classes, trained on train2014 and
tested on val2014. **Our model for it is not finished.** Only a first baseline has been scored, a
frozen SigLIP2 SO400M encoder with a label-query head, and it is behind the best published models.
[`handoff.md`](handoff.md) has the current status and the plan.

| Model | Input size | mAP |
|---|---|---|
| [ADDS, ViT-L](https://arxiv.org/abs/2208.09562) (2022) | 1344 | 93.5 |
| [ProCI, Swin-L](https://openaccess.thecvf.com/content/CVPR2026/papers/Li_Prototype-based_Causal_Intervention_for_Multi-Label_Image_Classification_CVPR_2026_paper.pdf) (2026) | 384 | 91.4 |
| [ML-Decoder, TResNet-XL](https://arxiv.org/abs/2111.12933) (2021) | 640 | 91.4 |
| [Query2Label, CvT-w24](https://arxiv.org/abs/2107.10834) (2021) | 384 | 91.3 |
| Ours, first baseline | 256 | 90.1 |

Published scores are quoted from the papers. ADDS and ProCI do not state which COCO split they use,
but both compare themselves with ML-Decoder or Query2Label in the same table. Our settings are
chosen on 5% of train2014, never on val2014. This table and the one above use different classes,
images and inputs, so their scores cannot be compared with each other.

### Findings

Ablations are on the validation split. The caption and loss ablations use the head whose queries
start from class-name embeddings; the final model uses random ones.

- **The encoder and the head matter most.** On test, SigLIP2 SO400M scores 9.4 mAP points above
  CLIP ViT-B/32 when both get a linear layer and images only. The label-query head adds
  another 5.1.
- **Fine-tuning adds little.** It gains 0.7 mAP points on test for about 2.4 hours of training.
- **Captions help slightly.** Without them, the label-query head loses 0.4 mAP points. Captions
  alone reach 74.1 mAP.
- **The loss hardly matters.** BCE, focal and asymmetric loss are within 0.5 mAP points.
- **Two ideas did not help.** Starting the label queries from class-name embeddings was worse
  than starting them at random (90.6 against 91.4 mAP). The two starts also differ in scale, so
  this shows only that this implementation did not help. Averaging the two fine-tuned models
  raised mAP by 0.2 points but not per-image F1, so the final model is a single network.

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
python -m mlic.compare  # the two charts above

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
