# Changelog

## Unreleased (v2, `main`)

- Development line opened after the paper snapshot.
- New experiments go under `results/v2/`; see `ROADMAP.md`.
- Paper protocol remains frozen at tag `v1.1.0` / branch `paper/v1`.
- HEST-1k colon Xenium expansion: download, nucleus-patch conversion and
  external Phase A evaluation (`scripts/run_v2_hest.py`, `cloud/v2_hest/`).
- First cloud prepare (Vast A100): TENX114 269,854 nuclei (149-gene overlap)
  and TENX111 585,334 nuclei (188-gene overlap); tables in
  `results/v2/hest_external/`. Eval of the paper checkpoint is still pending.

## 1.1.0 — paper snapshot

Frozen experiment used in the Scientific Reports article.

- Primary protocol: K = 6, attention, seed 42, UC6 / UC7 20 % / UC1 10 %.
- Primary metrics: PCC 0.222, Spearman 0.174, accuracy 0.634, macro F1 0.544.
- Seed sweep (0, 20, 42) and neighbourhood / mean-pooling ablations archived
  under `results/`.
- Revised manuscript, response letter and USP annotation materials archived
  under `scientific_reports/` and `retorno_usp/`.
- Git tag `v1.1.0`, branch `paper/v1`.

## 1.0.2

Title, authors and Zenodo-compatible `CITATION.cff`.

## 1.0.1

`CITATION.cff` fields accepted by Zenodo.

## 1.0.0

First public training code and reproduction tutorial.
