# MOSAIC v2 — HEST cloud run

External Phase A test of the **paper checkpoint** on human colon Xenium
slides from [HEST-1k](https://huggingface.co/datasets/MahmoodLab/hest).
This is not extra 460-gene training data. Outputs go to
`results/v2/hest_external/` only.

HEST license: **CC BY-NC-SA 4.0**. Accept the terms on Hugging Face before
downloading. Do not vendor HEST files in this repository.

## What the machine needs

| Item | Suggested |
|---|---|
| GPU | 1× NVIDIA A100 40 GB (A6000 / L40S also fine) |
| RAM | ≥ 64 GB |
| Disk | ≥ 150 GB free (`TENX114` + `TENX111` WSI + transcripts + patches) |
| Network | Hugging Face login |
| Weights | `results/mosaic_k6_seed42/expr_model_UC6.pt` (copy, do not overwrite the folder) |

Default preset `first` is **TENX114** (healthy colon) and **TENX111** (CRC).
`TENX127` (mouse) is excluded. Of TENX147/148/149 (same donor) only TENX147
is in the larger `colon` preset.

## 1. VM, no Docker

```bash
git clone https://github.com/tfs4/MOSAIC.git && cd MOSAIC
git checkout main
python3 -m venv .venv && source .venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt -r requirements-v2.txt
sudo apt-get install -y libopenslide0   # optional, faster WSI reads

# paper Phase A weights (read-only)
mkdir -p results/mosaic_k6_seed42
# copy expr_model_UC6.pt into that folder

export HF_TOKEN=hf_...          # after accepting MahmoodLab/hest
export HEST_PRESET=first
bash scripts/run_v2_hest_cloud.sh
```

Or stage by stage:

```bash
python scripts/run_v2_hest.py --stage check
python scripts/run_v2_hest.py --stage download,inspect
python scripts/run_v2_hest.py --stage prepare
python scripts/run_v2_hest.py --stage eval
```

A cheap gene-overlap check without WSIs:

```bash
python scripts/run_v2_hest.py --stage download,inspect \
    --assets st,metadata --preset first
```

## 2. Docker (NVIDIA Container Toolkit)

From the repository root:

```bash
docker build -f cloud/v2_hest/Dockerfile -t mosaic-v2-hest .

docker run --gpus all --rm \
  -e HF_TOKEN \
  -e STAGE=all \
  -e HEST_PRESET=first \
  -v "$PWD/data:/workspace/MOSAIC/data" \
  -v "$PWD/results:/workspace/MOSAIC/results" \
  mosaic-v2-hest
```

`data/` and `results/` are bind-mounted so downloads and metrics survive the
container. Put `expr_model_UC6.pt` on the host under
`results/mosaic_k6_seed42/` before `eval`.

Smoke the converter with 2 000 nuclei per slide:

```bash
docker run --gpus all --rm \
  -e HF_TOKEN -e STAGE=prepare -e HEST_PRESET=first -e MAX_CELLS=2000 \
  -v "$PWD/data:/workspace/MOSAIC/data" \
  -v "$PWD/results:/workspace/MOSAIC/results" \
  mosaic-v2-hest
```

## Outputs

```
data/hest/raw/                  # HEST download (git-ignored)
data/hest/patches/TENX114/      # MOSAIC-format nucleus patches
data/hest/patches/TENX111/
results/v2/hest_external/
  gene_overlap.csv
  inspect_TENX114.json
  prepare_TENX114.json
  expression_metrics.csv        # PCC / Spearman on the gene intersection
  metrics_TENX114.json
  expression_metrics_per_gene_TENX114.csv
```

PCC and Spearman are the numbers to compare with the paper (0.222 / 0.174 on
UC1). MAE/RMSE mix two z-score spaces and are not comparable to the article.

Phase B is not run: HEST has no AMLC nine-lineage labels.
