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
