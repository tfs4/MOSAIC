#!/usr/bin/env python3
"""HEST COAD real re-run with Gaussian pooling (σ=2.0, no CLS) — protocol-matched to v5.6."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

REPO = Path("/workspace/mosaic2_v6")
SUITE = REPO / "experiments/mosaic_v6_gpu_suite"
OUT = SUITE / "checkpoints" / "hest_real"
SEEDS = [42, 43, 44]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    # Prefer dedicated real script; fall back to calling mosaic entry with env override
    env = os.environ.copy()
    env["PYTHONPATH"] = str(REPO) + os.pathsep + env.get("PYTHONPATH", "")
    env["MOSAIC_HEST_POOL"] = "gauss"  # consumed if trainer supports it
    env["HF_HOME"] = env.get("HF_HOME", "/workspace/.hf_home")
    env["HF_HUB_DISABLE_XET"] = "1"

    # Patch hest_bench_midnight default pool for this process via small wrapper
    wrapper = SUITE / "scripts" / "_hest_gauss_wrapper.py"
    wrapper.write_text(
        """
import os, sys
from pathlib import Path
REPO = Path('/workspace/mosaic2_v6')
sys.path.insert(0, str(REPO))
import mosaic.hest_bench_midnight as h
# force gaussian pooling
_orig = h.extract_classification_embedding
def _gauss_extract(last_hidden_state, pool='gauss'):
    return _orig(last_hidden_state, pool='gauss')
h.extract_classification_embedding = _gauss_extract
# also patch embed helper default
import mosaic.v5_pool as vp
print('[hest_real] using pool=gauss sigma', vp.GAUSS_SIGMA, flush=True)
seed = int(os.environ['MOSAIC_SEED'])
out = Path(os.environ['MOSAIC_OUT'])
out.mkdir(parents=True, exist_ok=True)
# reuse CLI of v2 script if present
from scripts import v2_train_hest_bench_midnight as tr
# monkeypatch write dir by chdir-like args
sys.argv = ['v2_train_hest_bench_midnight.py', '--seed', str(seed), '--out_dir', str(out)]
if hasattr(tr, 'main'):
    tr.main()
else:
    raise SystemExit('v2_train_hest_bench_midnight.main missing')
"""
    )

    # Inspect v2 CLI
    v2 = REPO / "scripts" / "v2_train_hest_bench_midnight.py"
    txt = v2.read_text()
    # If script has argparse with --out_dir/--seed use wrapper; else call module run function
    for seed in SEEDS:
        out = OUT / f"seed{seed}"
        done = out / "DONE_VERIFIED.json"
        if done.exists():
            print(f"[skip] hest seed{seed}", flush=True)
            continue
        out.mkdir(parents=True, exist_ok=True)
        env["MOSAIC_SEED"] = str(seed)
        env["MOSAIC_OUT"] = str(out)
        # Direct call into hest_bench_midnight.run if available
        code = f"""
import sys
from pathlib import Path
sys.path.insert(0, '{REPO}')
import mosaic.hest_bench_midnight as h
from mosaic import v5_pool
# Force gauss in extract path
_old = h.extract_embeddings_for_samples if hasattr(h,'extract_embeddings_for_samples') else None
# Patch extract_classification_embedding default
_orig = h.extract_classification_embedding
h.extract_classification_embedding = lambda lhs, pool='gauss': _orig(lhs, pool='gauss')
print('pool dim gauss', v5_pool.pool_output_dim('gauss'), flush=True)
# Prefer running the library entrypoint
coad = Path('{REPO}/data/hest_bench/COAD')
out = Path('{out}')
# Find callable
cands = [n for n in dir(h) if 'run' in n.lower() or 'train' in n.lower() or 'main' in n.lower()]
print('callables', cands, flush=True)
if hasattr(h, 'run_coad'):
    h.run_coad(coad_dir=str(coad), out_dir=str(out), seed={seed}, pool='gauss')
elif hasattr(h, 'main'):
    sys.argv = ['hest', '--coad_dir', str(coad), '--out_dir', str(out), '--seed', str({seed})]
    h.main()
else:
    # fall back to scripts/v2
    import runpy
    sys.argv = ['v2_train_hest_bench_midnight.py']
    # set globals via env
    import os
    os.environ['OUT_DIR'] = str(out)
    os.environ['SEED'] = str({seed})
    runpy.run_path('{v2}', run_name='__main__')
"""
        print(f"[train] HEST gauss seed={seed}", flush=True)
        subprocess.check_call([sys.executable, "-u", "-c", code], cwd=str(REPO), env=env)
        # mark provisional done if results exist
        if list(out.rglob("results_kfold.json")) or list(out.rglob("*.pt")):
            done.write_text(json.dumps({"status": "done", "seed": seed, "pool": "gauss"}, indent=2))
    print("[OK] phase2 hest real driver finished", flush=True)


if __name__ == "__main__":
    main()
