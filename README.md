# Project 4 — Find hidden messages inside images (JPEG steganalysis)

ALASKA2-shaped pipeline: coeff-domain JPEG, three embedders, cover-grouped CV, low-false-alarm
metrics, and a real cross-source (cover-source mismatch) experiment.

```
python -m src.train    --config configs/alaska2_grouped_cv.yaml
python -m src.eval     --run reports/runs/alaska2_grouped_cv_seed0 \
                       --checkpoint checkpoints/alaska2_grouped_cv_seed0/fold00_seed0.pt
python -m src.mismatch --run reports/runs/alaska2_grouped_cv_seed0 \
                       --checkpoint checkpoints/alaska2_grouped_cv_seed0/fold00_seed0.pt
```

First run generates 300 covers × (1 cover + 3 stegos) at QF 75/90/95 in `data/synthetic/`
(≈10 MB) and `splits/foldNN.csv` + `splits/folds.json`.

## Layout

```
src/jpeg.py     DCT/IDCT, standard quant tables, non-rounded decode, capacity accounting
src/data.py     synthetic covers, +-1 embedding with three selection rules, dataset,
                cover-grouped folds, cover+stego pair batch sampler
src/model.py    SRM-initialised high-pass stem, no early pooling, Mish, binary + algorithm heads
src/metrics.py  AUC, pAUC over FAR<=5% (0=chance), PMD@5%FA, per-group reporting
src/train.py    cover-grouped K-fold; epoch chosen on validation pAUC
src/eval.py     per-algorithm / per-QF tables, operating points, payload bins, scores CSV
src/mismatch.py shifted-pipeline corpus, magnitude-quantile adaptation, CSM drop
```

## Real data

**ALASKA2** (Kaggle / ALASKA challenge): 75,000 covers + stego from **J-UNIWARD, J-MiPOD,
UERD** at QF 75/90/95, average payload ≈ 0.4 bpnzac. (Your note says 80,000 photos; the
published description is 75,000 covers per class — quote the paper.) Also useful: **LSSD**
(large JPEG DB for "steganalysis into the wild"), BOSSbase/BOWS2 for classic baselines.

Manifest columns are documented in `src/data.py`; store **quantised int16 DCT coefficients**,
not pixels, and keep `cover_id` — that column is the only legal grouping key.

## Metrics (and the one trap)

Reports AUC, **pAUC over FAR ≤ 5%** (0 = chance, 1 = perfect) and **P_MD at 5% FAR**, per
algorithm, per QF, per payload bin, plus an operating-point table.

ALASKA2's official score is a *weighted* AUC that emphasises the low-FAR region. Its exact
weight function must be taken from *Alaska-2 Revised* before you label anything "wAUC"; this
repo deliberately reports the unambiguous metrics and says so in the report JSON. Do not
rename pAUC to wAUC.

## Workflow

1. **Preprocess**: decode to quantised DCT, keep non-rounded pixels on load, keep QF as
   metadata, **never resize** (it destroys the signal).
2. **Backbone**: start from ImageNet-pretrained EfficientNet (B0–B4) with a stride-1,
   pool-free stem; `StegaNet` here is the small from-scratch reference plus an explicit SRNet
   comparison point. One model can cover all three QFs.
3. **Train**: cover+stego pairs in the same batch, AdamW, cosine schedule, **cover-grouped CV**
   so a stego never leaves its cover's fold.
4. **Multi-task**: binary cover/stego **plus** which embedder — the auxiliary task improves
   features and gives forensic detail.
5. **Test time**: only 8×8-block-aligned transforms are label-preserving; the augmentation here
   is flips only, for that reason.
6. **Mismatch (the differentiator)**: `python -m src.mismatch` builds a shifted pipeline, scores
   the model on it, applies an unsupervised magnitude-quantile alignment, and reports the drop.
   Add the **regret** column when you train a target-source model: adaptation claims are not
   comparable without it.
7. **Honesty**: the detector covers three embedding algorithms at these QFs at this payload.
   Nothing about LSB tools, deep-learning stego or diffusion stego follows from it.

## Reference points

- ImageNet-pretrained backbones clearly beat SRNet-from-scratch; avoid pooling/stride in the
  first layers; non-rounded decoding was worth +0.05…+0.10 weighted AUC; Mish helped.
- One model handled QF 75/90/95 about as well as per-QF models.
- Cover-source mismatch remains unsolved: benchmark-good detectors fail on a new camera or
  JPEG pipeline, and both holistic and atomistic fixes break down.
