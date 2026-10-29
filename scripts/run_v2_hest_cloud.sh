#!/usr/bin/env bash
# Run the MOSAIC v2 HEST expansion on a Linux GPU VM or in the provided Docker image.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

STAGE="${STAGE:-all}"
PRESET="${HEST_PRESET:-first}"
HEST_DIR="${HEST_DIR:-data/hest/raw}"
PATCHES_DIR="${PATCHES_DIR:-data/hest/patches}"
OUT_DIR="${OUT_DIR:-results/v2/hest_external}"
CHECKPOINT="${MOSAIC_CHECKPOINT:-results/mosaic_k6_seed42/expr_model_UC6.pt}"
BATCH_SIZE="${BATCH_SIZE:-64}"
NUM_WORKERS="${NUM_WORKERS:-8}"
MAX_CELLS="${MAX_CELLS:-}"
PYTHON="${PYTHON:-python3}"

if [[ -z "${HF_TOKEN:-}" && -z "${HUGGING_FACE_HUB_TOKEN:-}" ]]; then
  echo "[WARN] HF_TOKEN is not set. Accept HEST terms and export a Hugging Face token before --stage download."
fi

EXTRA=()
if [[ -n "$MAX_CELLS" ]]; then
  EXTRA+=(--max_cells "$MAX_CELLS")
fi

exec "$PYTHON" scripts/run_v2_hest.py \
  --stage "$STAGE" \
  --preset "$PRESET" \
  --hest_dir "$HEST_DIR" \
  --patches_dir "$PATCHES_DIR" \
  --out_dir "$OUT_DIR" \
  --checkpoint "$CHECKPOINT" \
  --batch_size "$BATCH_SIZE" \
  --num_workers "$NUM_WORKERS" \
  "${EXTRA[@]}"
