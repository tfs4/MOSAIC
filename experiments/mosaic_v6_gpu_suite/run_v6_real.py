#!/usr/bin/env python3
"""MOSAIC v6 REAL remainder orchestrator — no legacy metrics, no synthetic proxies."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

SUITE = Path(__file__).resolve().parent
REPO = SUITE.parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(SUITE))

LOGS = SUITE / "logs"
STATE = SUITE / "state" / "status_real.json"
REPORTS = SUITE / "reports"


def now():
    return datetime.now(timezone.utc).isoformat()


def log(msg: str):
    LOGS.mkdir(parents=True, exist_ok=True)
    line = f"[{now()}] {msg}"
    print(line, flush=True)
    with (LOGS / "run_v6_real.log").open("a") as f:
        f.write(line + "\n")


def load_state():
    if STATE.exists():
        return json.loads(STATE.read_text())
    return {
        "stages": {
            "etapa0_audit": {"status": "pending"},
            "phase1_amlc_real": {"status": "pending"},
            "phase2_hest_real": {"status": "pending"},
            "phase3_visium_real": {"status": "pending"},
            "phase4_tcga_real": {"status": "pending"},
            "verify_pack": {"status": "pending"},
        },
        "blocked": [],
        "updated_at": now(),
    }


def save_state(st):
    STATE.parent.mkdir(parents=True, exist_ok=True)
    st["updated_at"] = now()
    STATE.write_text(json.dumps(st, indent=2, default=str))


def err(stage, exc):
    path = LOGS / "errors_real.json"
    errs = json.loads(path.read_text()) if path.exists() else []
    errs.append({"stage": stage, "error": str(exc), "tb": traceback.format_exc(), "at": now()})
    path.write_text(json.dumps(errs, indent=2))


def run(cmd, cwd=None, env=None):
    log("EXEC: " + " ".join(map(str, cmd)))
    e = os.environ.copy()
    if env:
        e.update(env)
    e["PYTHONPATH"] = str(REPO) + os.pathsep + e.get("PYTHONPATH", "")
    subprocess.check_call(cmd, cwd=cwd or str(REPO), env=e)


def stage_etapa0(st):
    inv = REPORTS / "ETAPA0_DATA_INVENTORY.json"
    audit = REPORTS / "AUDIT_HEST_0387.md"
    if not inv.exists() or not audit.exists():
        raise FileNotFoundError("Etapa0 artefacts missing")
    data = json.loads(inv.read_text())
    st["blocked"] = data.get("blocked", [])
    st["stages"]["etapa0_audit"] = {"status": "done", "at": now(), "inventory": str(inv), "hest_audit": str(audit)}
    save_state(st)
    log("etapa0_audit done")


def stage_phase1(st):
    """Real GPU Phase1 on UC1/UC6/UC7 with EXPLICIT 1/1/1 note; UC9/NI blocked."""
    log("phase1_amlc_real start — ConvNeXt A8 LOPO on UC1/UC6/UC7 (split 1/1/1 EXPLICIT; UC9 BLOCKED)")
    out_root = SUITE / "checkpoints" / "amlc_real"
    out_root.mkdir(parents=True, exist_ok=True)
    marker = out_root / "PHASE1_SPLIT_NOTE.json"
    marker.write_text(
        json.dumps(
            {
                "split": "1/1/1",
                "slides": ["UC1", "UC6", "UC7"],
                "reason": "UC9 official labeled patches BLOCKED_MISSING_DATA — cannot run authentic 2/1/1 4-fold",
                "forbidden_claim": "2/1/1",
            },
            indent=2,
        )
    )
    # Launch A8 training via existing v4 trainer but write ONLY under suite out dirs
    script = SUITE / "scripts" / "train_phase1_a8_real.py"
    if not script.exists():
        raise FileNotFoundError(script)
    run([sys.executable, "-u", str(script)], cwd=str(REPO))
    st["stages"]["phase1_amlc_real"] = {"status": "running_or_partial", "at": now(), "note": "see checkpoints/amlc_real"}
    # script itself manages DONE; if returns, mark done/partial
    summary = out_root / "summary.json"
    if summary.exists():
        st["stages"]["phase1_amlc_real"] = {"status": "done", "at": now(), "summary": str(summary)}
    save_state(st)
    log("phase1_amlc_real finished driver")


def stage_phase2(st):
    log("phase2_hest_real start — Gaussian pool σ=2.0 (fix for 0.3866 cls_mean protocol drift)")
    script = SUITE / "scripts" / "train_phase2_hest_real.py"
    run([sys.executable, "-u", str(script)], cwd=str(REPO))
    st["stages"]["phase2_hest_real"] = {"status": "done", "at": now()}
    save_state(st)


def stage_phase3(st):
    log("phase3_visium_real start — GPU train, NO legacy JSON reuse")
    script = SUITE / "scripts" / "train_phase3_visium_real.py"
    run([sys.executable, "-u", str(script)], cwd=str(REPO))
    st["stages"]["phase3_visium_real"] = {"status": "done", "at": now()}
    save_state(st)


def stage_phase4(st):
    log("phase4_tcga_real start — streaming SVS inference")
    script = SUITE / "scripts" / "train_phase4_tcga_real.py"
    run([sys.executable, "-u", str(script)], cwd=str(REPO))
    st["stages"]["phase4_tcga_real"] = {"status": "done", "at": now()}
    save_state(st)


def stage_verify_pack(st):
    log("verify_pack start")
    run([sys.executable, "-u", str(SUITE / "verify_v6_real.py")], cwd=str(SUITE))
    st["stages"]["verify_pack"] = {"status": "done", "at": now()}
    save_state(st)


def main():
    st = load_state()
    save_state(st)
    order = [
        ("etapa0_audit", stage_etapa0),
        ("phase1_amlc_real", stage_phase1),
        ("phase2_hest_real", stage_phase2),
        ("phase3_visium_real", stage_phase3),
        ("phase4_tcga_real", stage_phase4),
        ("verify_pack", stage_verify_pack),
    ]
    for name, fn in order:
        cur = st["stages"].get(name, {}).get("status")
        if cur == "done":
            log(f"skip {name} (done)")
            continue
        try:
            log(f"=== STAGE {name} ===")
            fn(st)
        except Exception as e:
            err(name, e)
            st["stages"][name] = {"status": "failed", "error": str(e), "at": now()}
            save_state(st)
            log(f"FAILED {name}: {e}")
            # continue to next only for missing-data soft fails? hard fail stops phase chain for p3->p4 dependency
            if name in {"phase3_visium_real"}:
                st["stages"]["phase4_tcga_real"] = {
                    "status": "blocked",
                    "reason": "phase3 checkpoints unavailable",
                    "at": now(),
                }
                save_state(st)
            # keep going for independent phases when possible
            if name == "phase1_amlc_real":
                continue
            if name == "phase2_hest_real":
                continue
            raise
    log("ORCHESTRATOR EXIT")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
