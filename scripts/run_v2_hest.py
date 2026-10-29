#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Cloud entry point: check -> download -> inspect -> prepare -> eval.

  python scripts/run_v2_hest.py --stage all --preset first

Stages can be chained:  --stage download,inspect,prepare,eval
Paper result folders are never written. Outputs go to results/v2/hest_external/.
"""
import _repo  # noqa: F401

import argparse
import os
import subprocess
import sys

from mosaic.hest_v2 import (
    DEFAULT_GENES_LIST,
    DEFAULT_HEST_CONFIG,
    DEFAULT_HEST_PATCHES,
    DEFAULT_HEST_RAW,
    DEFAULT_V2_OUT,
    assert_v2_out_dir,
    cloud_preflight,
    load_hest_config,
    resolve_sample_ids,
)

SCRIPTS = os.path.dirname(os.path.abspath(__file__))


def parse_args():
    p = argparse.ArgumentParser(description="Run the MOSAIC v2 HEST expansion on a GPU machine")
    p.add_argument("--stage", default="all",
                   help="all | check | download | inspect | prepare | eval | comma-separated list")
    p.add_argument("--config", default=DEFAULT_HEST_CONFIG)
    p.add_argument("--preset", default="first")
    p.add_argument("--ids", default=None)
    p.add_argument("--hest_dir", default=DEFAULT_HEST_RAW)
    p.add_argument("--patches_dir", default=DEFAULT_HEST_PATCHES)
    p.add_argument("--out_dir", default=DEFAULT_V2_OUT)
    p.add_argument("--checkpoint", default=os.path.join("results", "mosaic_k6_seed42", "expr_model_UC6.pt"))
    p.add_argument("--genes_list", default=DEFAULT_GENES_LIST)
    p.add_argument("--assets", default="wsis,st,metadata,transcripts,xenium_seg")
    p.add_argument("--max_cells", type=int, default=None)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--num_workers", type=int, default=8)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--token", default=None)
    p.add_argument("--min_free_gb", type=float, default=80.0)
    return p.parse_args()


def _run(script: str, extra: list) -> None:
    cmd = [sys.executable, os.path.join(SCRIPTS, script), *extra]
    print("[CMD]", " ".join(cmd))
    subprocess.check_call(cmd)


def main():
    args = parse_args()
    out_dir = assert_v2_out_dir(args.out_dir)
    os.makedirs(out_dir, exist_ok=True)
    cfg = load_hest_config(args.config)
    ids = [x.strip() for x in args.ids.split(",")] if args.ids else None
    sample_ids = resolve_sample_ids(cfg, preset=args.preset, ids=ids)
    stages = [s.strip().lower() for s in args.stage.split(",") if s.strip()]
    if stages == ["all"]:
        stages = ["check", "download", "inspect", "prepare", "eval"]

    shared = ["--config", args.config, "--preset", args.preset]
    if args.ids:
        shared += ["--ids", args.ids]
    print(f"[INFO] samples={sample_ids} stages={stages}")
    print("[INFO] HEST license: CC BY-NC-SA 4.0 — do not mix into the paper 460-gene head")

    if "check" in stages:
        cloud_preflight(args.hest_dir, out_dir, args.checkpoint, min_free_gb=args.min_free_gb)

    if "download" in stages:
        extra = shared + ["--hest_dir", args.hest_dir, "--assets", args.assets]
        if args.token:
            extra += ["--token", args.token]
        _run("v2_download_hest.py", extra)

    if "inspect" in stages:
        _run("v2_inspect_hest.py", shared + [
            "--hest_dir", args.hest_dir, "--out_dir", out_dir, "--genes_list", args.genes_list,
        ])

    if "prepare" in stages:
        extra = shared + [
            "--hest_dir", args.hest_dir, "--patches_dir", args.patches_dir,
            "--out_dir", out_dir, "--genes_list", args.genes_list, "--seed", str(args.seed),
        ]
        if args.max_cells:
            extra += ["--max_cells", str(args.max_cells)]
        _run("v2_prepare_hest.py", extra)

    if "eval" in stages:
        _run("v2_eval_hest.py", shared + [
            "--patches_dir", args.patches_dir, "--checkpoint", args.checkpoint,
            "--out_dir", out_dir, "--genes_list", args.genes_list,
            "--batch_size", str(args.batch_size), "--num_workers", str(args.num_workers),
            "--seed", str(args.seed),
        ])

    print(f"[OK] finished stages={stages} -> {out_dir}")


if __name__ == "__main__":
    main()
