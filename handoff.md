# Handoff: COCO-80 benchmark

Written 24 December 2026, when work moved from an M1 Pro Mac to a desktop with an RTX 5070 Ti.

## Goal

Train our own model, built on a current pretrained encoder, that beats the best published result
on a standard benchmark, then publish it on Hugging Face. Paper writing is on hold until then.

**Target: above 93.54 mAP on COCO-80**, the best published result found so far.

| Published model | Input (px) | COCO-80 mAP |
|---|---|---|
| [ADDS, ViT-L](https://arxiv.org/abs/2208.09562), trained at 336 | 1344 | **93.54** |
| ADDS, ViT-L | 640 | 93.41 |
| ADDS, ViT-L | 336 | 91.76 |
| [ML-Decoder, TResNet-XL](https://arxiv.org/abs/2111.12933) | 640 | 91.4 |
| [Query2Label, CvT-w24](https://arxiv.org/abs/2107.10834) | 384 | 91.3 |
| [PVLR, ViT-B/16](https://arxiv.org/abs/2401.17881) | 448 | 90.5 |

The search was not exhaustive, so a higher published score may exist.

## Status

**No COCO-80 score exists yet, and nothing has been published on Hugging Face.**

Done:
- The 18-class Kaggle work is finished and merged to `main` (commit `3d310de`). The final model,
  SigLIP2 SO400M with a label-query head and its last 4 blocks tuned, scores 93.6 per-image F1 and
  92.5 mAP on a held-out split, against 88.2 and 82.1 for the 2024 model. These are 18-class
  scores and cannot be compared with COCO-80. See `README.md` and `docs/METHODOLOGY.md`.
- `src/mlic/coco.py` holds the COCO-80 benchmark: zip reader, feature extraction, head training
  and metrics. `tests/test_coco.py` covers it. All 22 tests passed on the Mac.
- Feature extraction was tried on real val2014 images at 256 px and gave finite values.

Stopped partway, with nothing worth moving:
- The train2014 download (2.6 of 13.5 GB) and val2014 feature extraction (9,600 of 40,504).

Not started:
- `mlic.coco head` has never been run on real features.
- There is no COCO fine-tuning code. `src/mlic/finetune.py` handles only the 18-class data, but
  its training loop is the natural starting point.

## Protocol

- Train on train2014 (82,783 images). Test on all 40,504 images of val2014. Images only.
- Choose every setting on the 5% of train2014 that `holdout()` sets aside. Never use val2014 to
  choose anything. Published work often does, so this protocol is stricter.
- Report mAP, CF1 and OF1 from `coco_metrics`. CF1 is the harmonic mean of class-averaged
  precision and recall, not macro F1.
- State that web-scale pretraining data may include COCO images.

## What the 18-class work showed

mAP points on the 18-class test split unless noted:

- SigLIP2 SO400M was the strongest encoder tried, ahead of SigLIP2 B/16, DINOv3 B/16 and CLIP B/32.
- The label-query head added 5.1 over a linear layer. Fine-tuning the last 4 blocks added 0.7.
- Starting the queries at random beat starting them from class-name text (validation: 91.4 against
  90.6). `mlic.coco` uses random queries.
- BCE, focal and asymmetric loss were within 0.5 (validation). `mlic.coco` defaults to BCE.
- Averaging the two fine-tuned models added 0.2 (validation).
- Fine-tuning peaked at epoch 2 of 3.

What to expect on COCO:
- 256 px with a frozen encoder will probably fall short of 93.54. ADDS gained 1.65 going from 336
  to 640 px.
- `pool_grid` in `backbones.py` averages patches down to 8x8. That saved memory on the Mac but
  loses small objects, so it is worth lifting at higher resolution.
- Only the 256 px SigLIP2 models are registered in `BACKBONES`.

## Setup on the desktop

The code has only been run on macOS. CUDA is supported in the code but untested.

1. Clone the repository and switch to the branch `ThatCalvL/tigerfish`.
2. Create an environment with Python 3.11. Install a CUDA build of PyTorch **first**, using the
   selector on pytorch.org; RTX 50-series cards need CUDA 12.8 or later. `requirements.lock` was
   made on the Mac, so take the other versions from it but not the torch build. Then run
   `pip install -e ".[dev]"` and check that `torch.cuda.is_available()` is true.
3. On Windows, set `PYTHONUTF8=1`, because the files are read as UTF-8. `scripts/*.sh` needs WSL or
   Git Bash.
4. Download these into `data/coco/` and leave them zipped. Allow about 40 GB of disk space for the
   images and 256 px features.

| File | MD5 |
|---|---|
| http://images.cocodataset.org/annotations/annotations_trainval2014.zip | `0a379cfc70b0e71301e0f377548639bd` |
| http://images.cocodataset.org/zips/val2014.zip | `a3d79f5ed8d289b7a7554ce06a5782b3` |
| http://images.cocodataset.org/zips/train2014.zip | `0da8c0bd3d6becc4dcb32757491aca88` |

The first two checksums matched the files downloaded on the Mac. The third is quoted from memory
and was never checked, so if it differs, test the zip before downloading it again.

5. Hugging Face: the token is in the Mac's Keychain and is not in this repository. Create a new
   write token for the desktop and sign in with `hf auth login`. The account is `sugardady`.

## Next steps

```bash
python -m pytest
python -m mlic.coco extract siglip2-so400m --parts val --limit 64   # quick trial
python -m mlic.coco extract siglip2-so400m
python -m mlic.coco head siglip2-so400m --seeds 0 1 2 --test
python -m mlic.coco head siglip2-so400m --head linear --lr 1e-3 --epochs 8 --test
```

1. Run the commands above for the first COCO-80 score.
2. Measure on the holdout how much higher resolution and a finer patch grid add.
3. Write COCO fine-tuning, starting from the best frozen setup. The card has 16 GB of memory, so
   expect small batches, mixed precision and perhaps gradient checkpointing.
4. Fix the final setup on the holdout, then score it once on val2014.
5. Publish the model and its model card on Hugging Face with the actual score. Say "state of the
   art" only if the score is above the best published one.

## Open items

- **README correction.** It says no public model for the 18-class task was found. A University of
  Sydney paper, [Multimodal Multilabel Classification by CLIP](https://arxiv.org/abs/2406.16141v1),
  appears to use the same Kaggle data and reports just over 90% F1 on the public leaderboard. The
  user was asked about correcting this and has not answered yet.
- **Files only on the Mac.** Git ignores `data/` and `artifacts/`, so the fine-tuned 18-class
  weights (331 MB), the Kaggle submission file and the Kaggle dataset have not been transferred.
  The COCO-80 work needs none of them.
