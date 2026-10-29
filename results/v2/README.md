# `results/v2/`

Output location for **post-paper** experiments. Do not write v2 runs into
`results/mosaic_k6_seed42/` or the other paper folders listed in
[`paper/README.md`](../../paper/README.md).

Suggested layout:

```
results/v2/
  <date>_<short_name>/     e.g. 2026-10-29_uni_encoder/
    run_config.json
    results.csv
    expression_metrics.csv
    metrics_UC1.csv
```

Keep the paper split (UC6 / UC7 20 % / UC1 10 %, seed 42) unless the run is
explicitly a new evaluation design. That is the only way a Phase A change can
be compared with PCC 0.222 / accuracy 0.634.

## HEST external test

Cloud-ready expansion of Phase A onto HEST-1k colon Xenium slides. Do **not**
mix those slides into the 460-gene training head. Runbook:
[`cloud/v2_hest/README.md`](../../cloud/v2_hest/README.md).

```bash
export HF_TOKEN=hf_...
bash scripts/run_v2_hest_cloud.sh          # preset first = TENX114 + TENX111
```

Tables from the 29 Oct 2026 Vast run: [`hest_external/`](hest_external/).
Patches stay on the VM (git-ignored). Eval of
`results/mosaic_k6_seed42/expr_model_UC6.pt` has not been run yet.
