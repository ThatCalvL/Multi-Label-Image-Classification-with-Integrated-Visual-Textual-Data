# Methodology

## Task and data

The data come from the COMP5329 2024 Kaggle competition: 30,000 labelled and 10,000 unlabelled
images, each with one caption. Images are at most 320 pixels on the long side. There are 18
labels (ids 1 to 19 without 12), and an image can carry several. The classes are very uneven:
about 22,800 images contain a person and about 250 a parking meter.

The images come from COCO, and the label ids match the first COCO categories. The competition
does not publish class names, so `CLASS_NAMES` was inferred from the captions. Zero-shot
classification with those names scores well above chance, which supports the mapping.

## Protocol

- **Splits.** The labelled images are divided 80/10/10 into train, validation and test with a
  fixed seed, stratified on each image's rarest label. No image appears twice (checked by hash).
- **Selection.** Epoch, decision threshold, loss, architecture and final model are all chosen
  on validation.
- **Test.** The test split is used only for the reported numbers. One exception: the test
  scores of one frozen-head run (`siglip2-so400m_query_bce_both`, seed 0) were seen while
  checking a result file, before the final model was chosen.
- **Final choice.** Three candidates led on validation: two fine-tuned models and their average.
  The average had the highest mAP (92.2 against 92.0), but the model fine-tuned from random
  queries had the highest per-image F1 (93.7 against 93.6) at half the cost. It was chosen for
  those reasons before the fine-tuned models' test scores were read. The gaps are within noise.
- **Metrics.** F1 averaged per image (taken to be the competition's "Mean F1-Score"), micro F1,
  macro F1 and mean average precision (mAP). mAP does not depend on a threshold.
- **Decision rule.** One global threshold, tuned on validation. The top-scoring label is always
  kept, because every labelled image has at least one.
- **Seeds.** Trained heads use three seeds. Fine-tuning uses one, because of its cost.

## Models

**Baseline.** The 2024 model: frozen CLIP ViT-B/32, averaged image and caption embeddings and
one linear layer. It is retrained here with the notebook's optimiser, learning rate, batch size
and 50 epochs, but on this project's splits and with its decision rule. The
reproduction reaches 84.3 micro and 75.6 macro F1 on validation at the notebook's 0.5
threshold, against 84.9 and 76.3 in the notebook's saved output on its own split. With the
decision rule used in this project it reaches 84.7 and 76.2. An earlier version of this baseline used the wrong
activation function and learning-rate schedule. It was corrected after the test results had
been read, which raised its test per-image F1 from 87.5 to 88.2 and left the final model
unchanged.

The 2024 report gives a Kaggle test F1 of about 0.925. That score comes from the competition's
hidden test set and could not be reproduced here, so **it must not be compared directly with the
scores in this repository**. Only a Kaggle submission of the new model would be like for like.

**Encoders.** CLIP ViT-B/32, DINOv3 ViT-B/16, SigLIP2 ViT-B/16 and SigLIP2 SO400M/16. Images
enter at 224 pixels for CLIP and 256 for the others. Features are computed once and cached, so
a head trains in minutes.

**Label-query head.** Global average embeddings lose small objects. Following Query2Label and
ML-Decoder, each label instead has its own learned query. A two-layer transformer decoder
(width 384, 8 heads, 6.5 M parameters) lets each query attend to an 8x8 grid of image patches,
the caption tokens and the pooled embeddings. Each query then produces one logit.

**Fine-tuning.** Starting from a trained head, the last four image blocks and the pooling layer
are unfrozen. The settings are AdamW, a one-cycle schedule, learning rate 2e-5 shrinking by 0.8
per block of depth, 5e-5 for the head, random crops, flips and colour jitter, and an
exponential moving average of the weights. Predictions average the image and its mirror image.
The text encoder stays frozen.

## Limitations

- **Possible pretraining overlap.** CLIP, SigLIP2 and DINOv3 were pretrained on web-scale data
  that may include COCO images. This affects every model here and cannot be ruled out.
- **No directly comparable public result.** Published COCO results use all 80 classes, other
  splits, higher resolution and no captions. They are context, not a ranking.
- **Size.** The final model is about 4 GB in full precision. The original coursework brief capped models at
  100 MB, which this model does not attempt to meet.
- **Captions are human-written.** They often name the objects, so image-only results are the
  fairer guide when no caption is available.
- **One fine-tuning seed.** Small differences between fine-tuned models are not conclusive.
- **Repeated validation use.** Many configurations were compared on the same 3,000 validation
  images, so validation scores are slightly optimistic.

## References

- Lin et al. (2014). [Microsoft COCO](https://arxiv.org/abs/1405.0312).
- Lin et al. (2017). [Focal Loss for Dense Object Detection](https://arxiv.org/abs/1708.02002).
- Radford et al. (2021). [CLIP](https://arxiv.org/abs/2103.00020).
- Ridnik et al. (2021). [Asymmetric Loss for Multi-Label Classification](https://arxiv.org/abs/2009.14119).
- Liu et al. (2021). [Query2Label](https://arxiv.org/abs/2107.10834).
- Ridnik et al. (2021). [ML-Decoder](https://arxiv.org/abs/2111.12933).
- Tschannen et al. (2025). [SigLIP 2](https://arxiv.org/abs/2502.14786).
- Siméoni et al. (2025). [DINOv3](https://arxiv.org/abs/2508.10104).
