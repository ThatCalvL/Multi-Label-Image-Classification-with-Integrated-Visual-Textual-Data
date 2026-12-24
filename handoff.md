# Handoff: COCO-80 benchmark

> **Paused on 24 December 2026 at the owner's request.** Nothing is running. Resume only when the
> owner says so, starting at step 1 of the [plan](#plan).

## End goal

Train our own image classifier, built on a current pretrained encoder, that scores **above 93.54
mAP on COCO-80**, the best published result found, and publish it on Hugging Face. Paper writing is
on hold until then.

The goal is reached when:

1. the final model, scored once on val2014, beats 93.54,
2. the model and an honest model card are on Hugging Face (account `sugardady`) and the owner has
   the link,
3. the README's COCO-80 table and chart show the final score.

If the val2014 score falls short, report it anyway and ask the owner what to do next. Call the model
state of the art only if it beats the best published score.

## Where it stands

| | mAP | Scored on |
|---|---|---|
| Best published result: [ADDS](https://arxiv.org/abs/2208.09562) at 1344 px | **93.54** | val2014 |
| Our best setup so far, unfinished | **93.2** | holdout |
| Our first baseline | 90.1 | val2014 |

- **val2014** is the public test set. The **holdout** is 4,139 training images set aside for choosing
  settings. The baseline scored 90.0 on the holdout and 90.1 on val2014, so the two agreed.
- The 93.2 is the mean of three runs. Its encoder is not fine-tuned yet, and it used only 20,000 of
  the 78,644 training images. The baseline's setup gained 2.4 points from using all of them.
- Beating 93.54 is therefore realistic but not proven. A single holdout score is only accurate to
  about ±0.8.

### Done

- [x] Desktop set up: PyTorch runs on the GPU, COCO 2014 is downloaded, all checksums match
- [x] First baseline scored on val2014
- [x] Best encoder found: SigLIP2 SO400M, ahead of four others
- [x] Finer image patches tested: 32x32 instead of 8x8 raised the holdout score from 88.5 to 93.2
- [x] Three changes to the network tested, none of which helped
- [x] Fine-tuning code written and tested. Starting from the saved 93.2 network, it gives the same
  predictions on real images
- [x] README compares our results with current top models, as charts

### Not done

- [ ] Three more network tests: a deeper decoder, another loss and a wider decoder. They were
  stopped partway and saved nothing
- [ ] Fine-tuning on COCO images. This is the main open question
- [ ] Training on all 78,644 images at 512 px
- [ ] Input larger than 512 px
- [ ] The final score on val2014
- [ ] Inference code, model card and upload to Hugging Face
- [ ] The final score in the README
- [ ] Merging this branch into `main`, once the owner asks for it

## Plan

```mermaid
flowchart TD
    A["Done: baseline scored, 90.1"]:::done --> B["Done: encoder and patch size chosen, 93.2 on the holdout"]:::done
    B --> C["1. Finish three network tests, about 30 min"]
    C --> D["2. Two short fine-tuning trials, about 70 min"]
    D --> E["3. Long training run on all images, about 3 h"]
    E --> F{"Holdout clearly above 93.54?"}
    F -- no --> G["Make the setup stronger"]
    G --> E
    F -- yes --> H["4. Score val2014 once, about 30 min"]
    H --> I["5. Publish on Hugging Face"]
    classDef done fill:#d4edda,stroke:#2e7d32,color:#1b1b1b
```

If the first recipe works, that is about 5 hours of GPU time. Times are estimates from speeds measured
on the desktop (RTX 5070 Ti) with nothing else using its GPU.

Run the commands in Git Bash, from the repository folder:

```bash
export PYTHONUTF8=1
PY=.venv/Scripts/python.exe
PLAIN=coco_siglip2-so400m-512_512px_g32_probe20000_query_bce_epochs6
```

### 1. Finish the three network tests

```bash
for change in "--layers 4" "--loss asl" "--width 768"; do
  $PY -m mlic.coco head siglip2-so400m-512 --size 512 --grid 32 --probe 20000 --epochs 6 --batch-size 64 $change
done
$PY -m mlic.compare_runs $PLAIN ${PLAIN/epochs6/layers4_epochs6} ${PLAIN/bce/asl} ${PLAIN/epochs6/width768_epochs6}
```

Keep a change only if the whole interval of its gain is above 0.

### 2. Try fine-tuning on 20,000 images

```bash
FT="$PY -m mlic.coco_finetune train siglip2-so400m-512 --size 512 --grid 32 --blocks 12 --batch-size 8 --accumulate 2 --init $PLAIN"
$FT --name ft_nocrop_ra --n-train 20000 --epochs 2 --crop 1.0 --randaugment
$FT --name ft_crop --n-train 20000 --epochs 2
$PY -m mlic.compare_runs $PLAIN ft_nocrop_ra ft_crop
```

- The two trials differ in augmentation: whole images with RandAugment, or random crops.
- If a change won in step 1, use its run as `--init` and pass the same option here and in step 3.
- Fine-tuned scores average each image with its mirror image and the plain run's do not, so a small
  part of any gain comes from that.
- If neither trial beats the plain run, try a lower `--lr` or fewer `--blocks` before step 3. Do not
  use `--blocks 0`: it tunes every block instead of none.

### 3. Train on all images

**Tell the owner the expected time before starting.**

```bash
$FT --name final --epochs 3   # plus the options that won in step 2
```

It saves after every pass over the images and continues if the same command is run again.

Go on to step 4 only if the holdout score is clearly above 93.54. Given the ±0.8, that means about
94.3 or more. Otherwise make the setup stronger and train again under a new `--name`, in this order:

1. 768 px input with 48x48 patches. Test it first with the frozen encoder (`extract` and `head`, as
   in step 1), which needs 128 GB of disk and roughly 2 hours.
2. Tune all 27 encoder blocks: `--blocks 27 --checkpointing`, about 1.7 hours per pass.
3. Average the predictions of several fine-tuned models.

### 4. Score val2014 once

```bash
$PY -m mlic.coco_finetune score final
```

This works only once, by design. It reports two scores: on all 40,504 images, and on the 40,137 that
contain objects, which is the set ML-Decoder's code uses. Compare each with papers that use the same
set.

### 5. Publish

1. Write the inference code and the model card. The card must state:
   - the encoder and its licence (SigLIP2, Apache 2.0),
   - that settings were chosen on the holdout, and val2014 was read only for the first baseline and
     for the final score,
   - that predictions average each image with its mirror image,
   - that the encoder's pretraining data may include COCO images,
   - which published scores it is compared with, and on which images.
2. Save the complete model for publishing, because `model.pt` holds only the weights that were tuned.
   Upload it to `sugardady`, download it again and check that it gives the same predictions.
3. Put the score in `results/coco80.csv` and the README table, then redraw the chart with
   `$PY -m mlic.compare`.
4. Remove the second-encoder and patch-evidence options from the code if they are still unused.
5. Send the owner the link.

## Rules

- Choose every setting on the holdout, never on val2014. Do not pass `--test` to `mlic.coco head`
  again: it also reads val2014.
- Tell the owner the expected time before starting any run longer than a few hours.
- Ask before spending money.
- Never print the Hugging Face token or write it to the repository. If a sign-in is needed, ask the
  owner to run `hf auth login`.
- Push to this branch only. It is not ready to merge.

## Where things are

| What | Where | Size |
|---|---|---|
| Code, tests and this file | branch `ThatCalvL/tigerfish` | |
| Checkpoints: 19 trained heads with their holdout predictions | `artifacts/runs/` | 0.5 GB |
| Dated log of every score and decision | `artifacts/ledger.md` | |
| Encoder features for step 1 of the plan, which can be recomputed | `artifacts/features/` | 53 GB |
| COCO 2014 images and labels | `data/coco/` | 20 GB |
| Helper scripts, papers and licence texts | `artifacts/tools/`, `artifacts/evidence/` | 17 MB |

**Git ignores `artifacts/` and `data/`, so they exist only on the desktop, in the `plankton`
worktree. Deleting that worktree deletes the checkpoints.**

The features of the first baseline and of the encoders that were dropped were deleted on 24 December
2026. The plan does not need them, and their checkpoints and scores are kept.

## Questions for the owner

- Should the README show example photos with each model's predictions side by side, once the model is
  trained?
- Should the README mention a University of Sydney paper,
  [Multimodal Multilabel Classification by CLIP](https://arxiv.org/abs/2406.16141v1)? It appears to
  use the same Kaggle data as the 18-class work and reports just over 90% F1 on the public
  leaderboard. The README no longer claims that no public model for that task exists.

## Results so far

### Encoders

Holdout mAP with the encoder frozen, 20,000 training images and the same label-query head. One run
each, except the first row.

| Encoder | Input (px) | Patches | mAP |
|---|---|---|---|
| **SigLIP2 SO400M** | 512 | 32x32 | **93.2** (three runs: 93.07, 93.18, 93.39) |
| SigLIP2 SO400M | 512 | 16x16 | 90.80 |
| SigLIP2 SO400M | 512 | 8x8 | 88.47 |
| SigLIP2 SO400M | 256 | 16x16 | 90.03 |
| SigLIP2 SO400M | 256 | 8x8 | 87.60 |
| DINOv3 ViT-H+ | 512 | 32x32 | 91.25 |
| DINOv3 ViT-L | 512 | 32x32 | 91.15 |
| TIPSv2 SO400M | 448 | 32x32 | 90.84 |
| Perception Encoder L | 448 | 32x32 | 90.47 |

### Changes to the network

Each is one run, compared with the plain run of the same seed (93.18). Brackets are 95% intervals.

| Change | mAP | Difference |
|---|---|---|
| Add DINOv3 ViT-L as a second encoder | 93.25 | +0.07 [-0.78, +0.87] |
| Score every patch for every class (`--evidence`) | 92.23 | -0.95 [-1.66, -0.05] |
| Add DINOv3 ViT-H+ as a second encoder | 92.09 | -1.08 [-1.84, +0.01] |
| Deeper decoder, asymmetric loss, wider decoder | not finished | |

Pairs with TIPSv2 and Perception Encoder were dropped: both are weaker alone than the DINOv3 models,
which did not help.

### First baseline

SigLIP2 SO400M at 256 px, frozen, 8x8 patches, all 78,644 training images. The label-query head is the
mean of three runs, the linear head a single run.

| Head | Holdout mAP | val2014 mAP | val2014 CF1 | val2014 OF1 |
|---|---|---|---|---|
| Label-query | 90.00 | 90.11 | 85.23 | 86.62 |
| Linear | 84.64 | 85.20 | | |

On the 40,137 val2014 images that contain objects, the label-query head scores 90.18.

### Published results

| Published model | Input (px) | COCO-80 mAP |
|---|---|---|
| [ADDS, ViT-L](https://arxiv.org/abs/2208.09562), trained at 336 | 1344 | **93.54** |
| ADDS, ViT-L | 640 | 93.41 |
| ADDS, ViT-L | 336 | 91.76 |
| [ProCI, Swin-L](https://openaccess.thecvf.com/content/CVPR2026/papers/Li_Prototype-based_Causal_Intervention_for_Multi-Label_Image_Classification_CVPR_2026_paper.pdf) | 384 | 91.4 |
| [ML-Decoder, TResNet-XL](https://arxiv.org/abs/2111.12933) | 640 | 91.4 |
| [Query2Label, CvT-w24](https://arxiv.org/abs/2107.10834) | 384 | 91.3 |
| [PVLR, ViT-B/16](https://arxiv.org/abs/2401.17881) | 448 | 90.5 |

On 24 December 2026 the abstracts of 501 papers citing ADDS, ML-Decoder or Query2Label were checked,
and none claims more on this benchmark. A higher score may still exist. Three that look relevant are
not comparable: SCT's 97.3 is on VOC2007, Diff-Feat's 98.6 also uses captions, and MAT-Agent's 92.8 is
on the 2017 split.

## Notes for the desktop

Windows 11, RTX 5070 Ti with 16 GB, 64 GB of RAM.

- When the GPU is full, Windows moves its memory to RAM without warning and training nearly stops.
  `VRAM_GB` in `src/mlic/coco.py` limits each run to 12.5 GB. If something else is using the GPU,
  lower it and fine-tune with `--batch-size 4 --accumulate 4`.
- Features that do not fit in RAM are read from disk again in every epoch. Tests with two encoders
  took 30 and 58 minutes instead of about 5.
- Stopping a run can leave its Python processes behind. End them with `taskkill /PID <pid> /T /F`.
- DINOv3 overflows 16-bit floats, so it and the other `timm` encoders run in bfloat16.

## Setup on another machine

1. Clone the repository and switch to the branch `ThatCalvL/tigerfish`.
2. Create an environment with Python 3.11. Install a CUDA build of PyTorch **first**, using the
   selector on pytorch.org; RTX 50-series cards need CUDA 12.8 or later. Take the other versions from
   `requirements.lock`, but not the torch build. Then run `pip install -e ".[dev]"`, check that
   `torch.cuda.is_available()` is true, and run `python -m pytest`.
3. Download these into `data/coco/` and leave them zipped:

| File | MD5 (verified) |
|---|---|
| http://images.cocodataset.org/annotations/annotations_trainval2014.zip | `0a379cfc70b0e71301e0f377548639bd` |
| http://images.cocodataset.org/zips/val2014.zip | `a3d79f5ed8d289b7a7554ce06a5782b3` |
| http://images.cocodataset.org/zips/train2014.zip | `0da8c0bd3d6becc4dcb32757491aca88` |

4. Copy `artifacts/runs/` from the desktop. For step 1 of the plan, also recompute the features (about
   10 minutes on the desktop):
   `python -m mlic.coco extract siglip2-so400m-512 --size 512 --grid 32 --parts train --probe 20000`

## Earlier 18-class work

Finished and merged to `main` (commit `3d310de`). SigLIP2 SO400M with a label-query head and its last
4 blocks tuned scores 92.5 mAP on a held-out split. These scores cannot be compared with COCO-80. See
`README.md` and `docs/METHODOLOGY.md`. On that task:

- The label-query head added 5.1 points over a linear layer, and fine-tuning the last 4 blocks 0.7.
- Fine-tuning peaked at epoch 2 of 3.
- BCE, focal and asymmetric loss were within 0.5 points.
- Averaging two fine-tuned models added 0.2 points.

The fine-tuned 18-class weights (331 MB), the Kaggle submission file and the Kaggle dataset exist only
on the Mac. The COCO-80 work needs none of them.
