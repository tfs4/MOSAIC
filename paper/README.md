# Paper snapshot (Scientific Reports)

This folder documents the **frozen MOSAIC experiment** that produced the
Scientific Reports article. Code, metrics and manuscript sources for that
version live at Git tag **`v1.1.0`** and branch **`paper/v1`**.

Do not overwrite the run folders listed below. New work belongs on `main`
under `results/v2/` (see [`../ROADMAP.md`](../ROADMAP.md)).

## How to check out this version

```bash
git fetch --tags
git checkout v1.1.0          # detached HEAD at the paper snapshot
# or
git checkout paper/v1        # frozen branch; do not merge v2 into it
```

GitHub: https://github.com/tfs4/MOSAIC/releases/tag/v1.1.0

Software archive of an earlier identical training code (v1.0.2):
https://doi.org/10.5281/zenodo.22551311

## Protocol (do not change)

| Item | Value |
|---|---|
| Slides | train UC6 (all cells), val UC7 20 %, test UC1 10 % |
| Split | patient-disjoint; seed 42 for the primary numbers |
| Neighbourhood | K = 6 Euclidean nearest nuclei |
| Aggregation | scaled dot-product attention (target = query) |
| Phase A | ConvNeXt-Tiny (ImageNet) + GAP‖GeM, MSE on log1p z-scored 460 genes |
| Phase B | MLP 460→256→128→9 from **predicted** expression only |
| Primary GPU run | `results/mosaic_k6_seed42` |

Reproduce:

```bash
python scripts/train_mosaic.py \
    --data_root data \
    --train_image UC6 --val_image UC7 --test_image UC1 \
    --val_fraction 0.2 --test_fraction 0.1 \
    --k_neighbors 6 --aggregation_mode attention \
    --seed 42 --batch_size 64 --num_workers 8 \
    --out_dir results/mosaic_k6_seed42
```

Seed robustness and K / mean-pooling ablations: `README.md` section 5.

## Primary numbers (UC1 test, n = 20,253, seed 42)

| Metric | Value |
|---|---|
| Mean per-gene PCC | 0.222 |
| Mean per-gene Spearman | 0.174 |
| MAE / RMSE (z-scored) | 0.343 / 0.968 |
| Lineage accuracy | 0.634 |
| Macro F1 | 0.544 |
| Weighted F1 | 0.626 |
| Measured-Xenium ceiling (same MLP) | 0.947 |

Seeds 0 / 20 / 42 (mean ± s.d.): test PCC 0.2228 ± 0.0012, accuracy 0.6309 ± 0.0057.

## Result folders that belong to the paper

| Folder | What it is |
|---|---|
| `results/mosaic_k6_seed42/` | Primary paper protocol |
| `results/seed_sweep/mosaic_k6_seed0/` | Seed 0 |
| `results/seed_sweep/mosaic_k6_seed20/` | Seed 20 |
| `results/abalation_k/k0_agg_n_a/` | K = 0 (target only) |
| `results/abalation_k/k4_agg_attention/` | K = 4, attention |
| `results/ablation_agg/k6_aff_mean/` | K = 6, mean pooling |

Tables and configs in those folders are versioned; checkpoints (`.pt`) and
prediction arrays (`.npy`) are git-ignored.

## Manuscript and annotation provenance

| Path | Contents |
|---|---|
| `scientific_reports/main.tex` | Revised manuscript |
| `scientific_reports/response_to_reviewers.pdf` | Point-by-point letter |
| `scientific_reports/figures/` | Paper figures (UMAP, confusion matrix, pipeline) |
| `retorno_usp/` | Annotation procedure from USP (Harmony/Leiden, markers, UMAP) |
| `resources/marker_genes_top10_per_cell_type.csv` | Marker list used to **weight the Phase A loss** (×2) |
| `retorno_usp/top10_markers_per_cell_type.csv` | Marker list used to **assign the nine lineages** (Extended Data Table 10) |

Those two CSVs are not identical. Do not replace the loss-weighting file
without treating it as a new experiment.

## What this snapshot is not

- It is not a licence to change `mosaic/pipeline.py` on `paper/v1`.
- It is not the v2 feature-extraction line. Start that on `main`.
