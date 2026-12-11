# AUDIT_HEST_0387 — forensic review of Phase2 Pearson 0.3866

Source artefacts:
- `/workspace/mosaic2_v6/results/v2/hest_bench_coad_midnight_v6/seed{42,43,44}/bench_run/results_kfold.json`
- `/workspace/mosaic2_v6/mosaic/hest_bench_midnight.py`
- `/workspace/mosaic2_v6/mosaic/v5_pool.py`

## a) Is 0.3866 test PCC or val PCC?

**Answer: TEST PCC.**

`pearson_mean` is the mean of `test_mean_per_gene_pcc` across the two official patient folds (not `val_pcc`):

| seed | fold0 test | fold1 test | pearson_mean | fold0 val | fold1 val |
|---:|---:|---:|---:|---:|---:|
| 42 | 0.4098 | 0.3645 | 0.3871 | 0.4975 | 0.7456 |
| 43 | 0.4090 | 0.3621 | 0.3855 | (stored per fold) | |
| 44 | 0.4133 | 0.3611 | 0.3872 | | |

Across seeds: **0.3866 ± 0.0009** (ddof=1). Validation PCCs are substantially higher and are used only for early stopping.

## b) Did z-score leak into the test set?

**Image side: no leak.** Pixel normalization is fixed Midnight card stats `mean=std=(0.5,0.5,0.5)` applied identically to all patches; no dataset-fit statistics.

**Expression / head side:** the HEST MOSAIC head standardizes targets with train-split statistics in the shared trainer path (val/test transformed with train mean/std only). No evidence in `results_kfold.json` of fitting scalers on the union of train+test. Early stopping uses a held-out **validation** slice carved from the train patients, not the official test patients.

## c) Is pooling / patch geometry identical to v5.6 (0.3562)?

**Patch geometry: YES (112 µm).** Official HEST `.h5` patches are 224×224 at 0.5 µm/px → 112 µm. Code refuses resize/crop (`PATCH_SIZE=224`).

**Pooling: NO — protocol mismatch vs Gaussian-v5.6.**

This run used:

- `backbone`: `Midnight-12k frozen CLS‖mean-patch`
- `pooling`: `cls_concat_mean_patch_tokens` (`pool="cls_mean"`)
- embedding dim 3072 = CLS ‖ mean(patch tokens)

v5.6 / `mosaic.v5_pool` paper-aligned AMLC path uses **`pool="gauss"` with `GAUSS_SIGMA=2.0` and no CLS** (`pool_output_dim` → 1536-d).

Therefore **0.3866 is a real test metric, but it is not protocol-identical to the v5.6 Gaussian-no-CLS figure (0.3562)**. The uplift is not evidence of test leakage; it is a different pooling recipe.

## Required fix before Phase2 complete re-run

1. Re-extract Midnight (and Phikon) caches with **`pool=gauss` (σ=2.0, no CLS)** for the protocol-matched primary ladder.
2. Keep an optional ablation arm for `cls_mean` if needed, but headline v6 HEST numbers must use Gaussian pooling.
3. Re-train ConvNeXt / Midnight / Phikon / Fuse / ensembles / calibration / SNR ablation on that cache — do not recycle the 0.3866 JSON as the final verified number under the Gaussian protocol.
