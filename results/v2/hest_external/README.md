# HEST external test (Vast.ai, 29 Oct 2026)

Nucleus-level conversion of HEST-1k colon Xenium slides for a later Phase A
score of the paper checkpoint. This folder is **not** a finished MOSAIC run:
`eval` was not executed (no `expr_model_UC6.pt` on the VM).

Machine: Vast.ai instance `58285658`, 1× A100 40 GB, 355 GB disk.
Preset: `first` = TENX114 (healthy colon) + TENX111 (CRC).

| Slide | Role | Nuclei (patches) | HEST genes | Intersection with the 460-gene panel |
|---|---|---:|---:|---:|
| TENX114 | healthy | 269,854 | 541 | 149 |
| TENX111 | CRC | 585,334 | 541 | 188 |

Patches stay on the VM under `data/hest/patches/` (git-ignored). Tables here:

- `gene_overlap.csv` — inspect
- `inspect_TENX*.json`
- `prepare_TENX*.json`, `prepare_summary.json`

To score the paper model, copy `expr_model_UC6.pt` onto the VM and run:

```bash
python scripts/run_v2_hest.py --stage eval
```
