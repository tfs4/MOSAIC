#!/usr/bin/env python3
from __future__ import annotations

import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT.parent.parent))  # repo root for mosaic.*

from src.paths import LOGS, REPORTS, STATE, dump_json, load_json  # noqa: E402


def _now():
    return datetime.now(timezone.utc).isoformat()


def _log(msg: str):
    LOGS.mkdir(parents=True, exist_ok=True)
    line = f"[{_now()}] {msg}"
    print(line, flush=True)
    with (LOGS / "run_capsnet.log").open("a") as f:
        f.write(line + "\n")


def _state():
    st = load_json(STATE, default=None) or {
        "stages": {
            "preflight_cache": {"status": "pending"},
            "train_eval_grid": {"status": "pending"},
            "analyses": {"status": "pending"},
            "pack": {"status": "pending"},
        },
        "updated_at": _now(),
    }
    return st


def _save(st):
    st["updated_at"] = _now()
    dump_json(st, STATE)


def _err(stage, exc):
    LOGS.mkdir(parents=True, exist_ok=True)
    path = LOGS / "errors.json"
    errs = load_json(path, default=[]) or []
    errs.append({"stage": stage, "error": str(exc), "tb": traceback.format_exc(), "at": _now()})
    dump_json(errs, path)


def wait_for_gpu_suite_if_needed():
    """If main suite still running, poll until free (Phase5 done + no run_v6)."""
    import json
    import subprocess
    from pathlib import Path as P

    stage_path = P("/workspace/mosaic2_v6/experiments/mosaic_v6_gpu_suite/state/stage_status.json")
    while True:
        busy = False
        try:
            out = subprocess.check_output(["pgrep", "-af", "run_v6_autonomous"], text=True)
            if "run_v6_autonomous" in out:
                busy = True
        except subprocess.CalledProcessError:
            busy = False
        p5_done = False
        if stage_path.exists():
            st = json.loads(stage_path.read_text())
            p5 = (st.get("stages") or {}).get("phase5_pack") or {}
            p5_done = p5.get("status") == "done"
        if (not busy) and p5_done:
            return
        _log(f"waiting for mosaic_v6_gpu_suite (busy={busy}, phase5_done={p5_done})")
        time.sleep(60)


def main():
    wait_for_gpu_suite_if_needed()
    st = _state()
    _save(st)

    # Stage 0
    if st["stages"]["preflight_cache"]["status"] != "done":
        try:
            _log("preflight_cache start")
            from src.cache_preds import run_preflight

            pre = run_preflight()
            st["stages"]["preflight_cache"] = {"status": "done", "at": _now(), "fuse_source": pre.get("fuse_source")}
            _save(st)
            _log("preflight_cache done")
        except Exception as e:
            _err("preflight_cache", e)
            st["stages"]["preflight_cache"] = {"status": "failed", "error": str(e)}
            _save(st)
            raise

    # Stage 1
    if st["stages"]["train_eval_grid"]["status"] != "done":
        try:
            _log("train_eval_grid start")
            from src.train_eval import run_grid

            grid = run_grid()
            st["stages"]["train_eval_grid"] = {"status": "done", "at": _now()}
            _save(st)
            dump_json({"n_models": len(grid.get("main_100", {}))}, REPORTS / "grid_done.json")
            _log("train_eval_grid done")
        except Exception as e:
            _err("train_eval_grid", e)
            st["stages"]["train_eval_grid"] = {"status": "failed", "error": str(e)}
            _save(st)
            raise

    # Stage 2
    if st["stages"]["analyses"]["status"] != "done":
        try:
            _log("analyses start")
            from src.analyses import run_analyses

            analyses = run_analyses()
            st["stages"]["analyses"] = {"status": "done", "at": _now()}
            _save(st)
            dump_json(analyses, REPORTS / "analyses_done.json")
            _log("analyses done")
        except Exception as e:
            _err("analyses", e)
            st["stages"]["analyses"] = {"status": "failed", "error": str(e)}
            _save(st)
            raise

    # Stage 3
    if st["stages"]["pack"]["status"] != "done":
        try:
            _log("pack start")
            from src.pack import pack_bundle
            from src.paths import METRICS

            grid = load_json(METRICS / "grid_results.json")
            analyses = load_json(REPORTS / "analyses_done.json")
            preflight = load_json(REPORTS / "preflight_capsnet.json")
            info = pack_bundle(grid, analyses, preflight)
            st["stages"]["pack"] = {"status": "done", "at": _now(), **info}
            _save(st)
            _log(f"pack done sha256={info['sha256']} size={info['size']}")
            # attempt local download hint file
            dump_json(info, REPORTS / "bundle_info.json")
        except Exception as e:
            _err("pack", e)
            st["stages"]["pack"] = {"status": "failed", "error": str(e)}
            _save(st)
            raise

    _log("ALL DONE")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
