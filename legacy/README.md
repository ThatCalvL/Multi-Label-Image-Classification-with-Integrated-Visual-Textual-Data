# 2024 coursework

The original notebooks and report, kept as submitted. `mlic` reimplements the final CLIP
model as `clip-b32_legacy_bce_both`, and that run is the baseline in every results table.

| File | Content |
|---|---|
| `final_clip_model.ipynb` | Submitted model: CLIP ViT-B/32, averaged image and caption embeddings, one linear layer |
| `clip_model.ipynb` | Earlier CLIP experiments |
| `googlenet.ipynb`, `googlenet_original.ipynb` | GoogLeNet + LSTM hybrid |
| `efficientnet.ipynb` | EfficientNet experiment |
| `report_2024.pdf` | Coursework report |

## Known issues

Read the 2024 ablation tables with these in mind. All are corrected in `src/mlic`.

1. **Focal loss received probabilities.** The loss expects logits but was given sigmoid
   outputs (`clip_model.ipynb`), so those runs trained poorly. They are not evidence against focal loss.
2. **Ablation runs were not independent.** Successive configurations reuse one model object,
   so each run continues from the weights left by the previous one.
3. **Some reported numbers differ from the saved outputs.** For AdamW with focal loss, Table 7
   gives accuracy 0.986, macro F1 0.798 and micro F1 0.891; the saved notebook output shows
   0.9606, 0.2854 and 0.7028. For Adam with focal loss the report gives micro F1 0.862; the
   notebook shows 0.7651.
4. **Four training rows were dropped.** The CSV regular expression fails on captions whose
   closing quote is escaped, leaving 29,996 of 30,000 rows.
5. **The label binariser is refitted on the validation split** in both CLIP notebooks. This is
   harmless only while every label occurs in both splits.
6. **`googlenet.ipynb` does not run to completion.** The saved output ends in an error: the
   embedding layer receives floating-point indices. `googlenet_original.ipynb` does train.
