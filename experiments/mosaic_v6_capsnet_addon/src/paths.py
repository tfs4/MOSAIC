from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO = Path(__file__).resolve().parents[3]
CONFIG = json.loads((ROOT / "CONFIG.json").read_text())

CACHE = ROOT / "cache_preds"
CKPT = ROOT / "checkpoints"
METRICS = ROOT / "metrics"
REPORTS = ROOT / "reports"
BUNDLES = ROOT / "bundles"
LOGS = ROOT / "logs"
STATE = ROOT / "state" / "status.json"
PHASE1 = Path(CONFIG["phase1_suite"])
SEEDS = list(CONFIG["seeds"])
FOLDS = list(CONFIG["folds"])
CLASSES = [
    "B_Cells",
    "Endothelial_Cells",
    "Epithelial_Cells",
    "Fibroblasts",
    "Glia_Cells",
    "Lymphatic_Endothelial_Cells",
    "Myeloid_Cells",
    "T_Cells",
    "Vascular_Smooth_Muscle",
]
RARE = ["Lymphatic_Endothelial_Cells", "Glia_Cells", "Myeloid_Cells"]
DDOF = int(CONFIG.get("ddof", 1))


def dump_json(obj, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=str))


def load_json(path: Path, default=None):
    path = Path(path)
    if not path.exists():
        return default
    return json.loads(path.read_text())
