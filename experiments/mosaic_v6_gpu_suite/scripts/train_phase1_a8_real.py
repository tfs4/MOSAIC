#!/usr/bin/env python3
"""Real GPU ConvNeXt-Tiny (A8) LOPO on UC1/UC6/UC7 — writes only under mosaic_v6_gpu_suite."""
from __future__ import annotations

import importlib.util
import json
import sys
import types
from pathlib import Path

import numpy as np
import torch

REPO = Path("/workspace/mosaic2_v6")
SUITE = REPO / "experiments/mosaic_v6_gpu_suite"
OUT = SUITE / "checkpoints" / "amlc_real" / "a8"
SEEDS = [42, 43, 44]
SLIDES = ["UC1", "UC6", "UC7"]


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    v4_src = REPO / "experiments/mosaic_v4_0b_inflamed_lopo/src"
    # Load common + train_a8 without polluting suite package
    pkg = types.ModuleType("v4b_src")
    pkg.__path__ = [str(v4_src)]
    sys.modules["v4b_src"] = pkg
    common = _load("v4b_src.common", v4_src / "common.py")
    sys.modules["v4b_src.common"] = common
    # train_a8 uses relative imports from .common — execute with package context
    spec = importlib.util.spec_from_file_location(
        "v4b_src.train_a8_lopo",
        v4_src / "train_a8_lopo.py",
        submodule_search_locations=[str(v4_src)],
    )
    a8 = importlib.util.module_from_spec(spec)
    sys.modules["v4b_src.train_a8_lopo"] = a8
    # Monkeypatch relative import: inject common as sibling
    sys.modules["src.common"] = common  # some paths
    # Rewrite: exec after setting package
    a8.__package__ = "v4b_src"
    assert spec.loader
    # Ensure from .common works
    import v4b_src.common  # noqa

    # Patch file-level relative import by preloading
    code = (v4_src / "train_a8_lopo.py").read_text()
    code = code.replace("from .common import", "from v4b_src.common import")
    code = code.replace("from mosaic.pipeline import", "from mosaic.pipeline import")
    exec(compile(code, str(v4_src / "train_a8_lopo.py"), "exec"), a8.__dict__)
    train_a8_fold = a8.train_a8_fold

    results = {"seeds": {}, "split": "1/1/1", "slides": SLIDES, "protocol_note": "UC9 BLOCKED — not 2/1/1"}
    n = len(SLIDES)
    for seed in SEEDS:
        common.SEED = int(seed)
        a8.SEED = int(seed)
        torch.manual_seed(seed)
        np.random.seed(seed)
        slides = {s: common.load_slide(s) for s in SLIDES}
        # ensure patches exist (A8 needs images via pipeline IMAGE_PATHS)
        seed_rows = []
        for fold_i, test in enumerate(SLIDES):
            val = SLIDES[(fold_i + 1) % n]
            train = [SLIDES[(fold_i + 2) % n]]
            fold = {"fold": fold_i, "train": train, "val": val, "test": test}
            out = OUT / f"seed{seed}" / f"fold{fold_i}"
            out.mkdir(parents=True, exist_ok=True)
            done = out / "DONE.json"
            if done.exists() and (out / "a8_model.pt").exists():
                seed_rows.append(json.loads(done.read_text()))
                print(f"[skip] a8 seed{seed} fold{fold_i}", flush=True)
                continue
            print(f"[train] A8 seed={seed} fold={fold_i} train={train} val={val} test={test}", flush=True)
            metrics = train_a8_fold(fold, slides, out, epochs=20, batch_size=32, lr=1e-4, early_stop=5)
            payload = {"status": "done", "seed": seed, "fold": fold, "metrics": metrics, "out": str(out)}
            done.write_text(json.dumps(payload, indent=2, default=str))
            seed_rows.append(payload)
        results["seeds"][str(seed)] = seed_rows
        (OUT / f"seed{seed}" / "folds.json").write_text(json.dumps(seed_rows, indent=2, default=str))

    (OUT.parent / "summary.json").write_text(json.dumps(results, indent=2, default=str))
    print("[OK] phase1 A8 real summary written", flush=True)


if __name__ == "__main__":
    main()
