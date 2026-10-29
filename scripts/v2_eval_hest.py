#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""External Phase A test: paper checkpoint on HEST nucleus patches (gene intersection)."""
import _repo  # noqa: F401

import argparse
import json
import os

import pandas as pd

from mosaic.hest_v2 import (
    DEFAULT_GENES_LIST,
    DEFAULT_HEST_CONFIG,
    DEFAULT_HEST_PATCHES,
    DEFAULT_V2_OUT,
    assert_v2_out_dir,
    eval_phase_a_folder,
    load_gene_symbols,
    load_hest_config,
    resolve_sample_ids,
)


def parse_args():
    p = argparse.ArgumentParser(description="Score the paper Phase A model on HEST slides")
    p.add_argument("--config", default=DEFAULT_HEST_CONFIG)
    p.add_argument("--preset", default="first")
    p.add_argument("--ids", default=None)
    p.add_argument("--patches_dir", default=DEFAULT_HEST_PATCHES)
    p.add_argument("--checkpoint", default=os.path.join("results", "mosaic_k6_seed42", "expr_model_UC6.pt"),
                   help="Paper Phase A weights (read-only)")
    p.add_argument("--out_dir", default=DEFAULT_V2_OUT)
    p.add_argument("--genes_list", default=DEFAULT_GENES_LIST)
    p.add_argument("--k_neighbors", type=int, default=None)
    p.add_argument("--batch_size", type=int, default=None)
    p.add_argument("--num_workers", type=int, default=8)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main():
    args = parse_args()
    out_dir = assert_v2_out_dir(args.out_dir)
    os.makedirs(out_dir, exist_ok=True)
    ckpt = os.path.abspath(args.checkpoint)
    if not os.path.isfile(ckpt):
        raise FileNotFoundError(
            f"Checkpoint not found: {ckpt}\n"
            "Copy results/mosaic_k6_seed42/expr_model_UC6.pt onto the machine "
            "(do not write HEST outputs into that folder)."
        )
    cfg = load_hest_config(args.config)
    ev = cfg.get("eval") or {}
    ids = [x.strip() for x in args.ids.split(",")] if args.ids else None
    sample_ids = resolve_sample_ids(cfg, preset=args.preset, ids=ids)
    mosaic_genes = load_gene_symbols(args.genes_list)
    k = int(args.k_neighbors if args.k_neighbors is not None else ev.get("k_neighbors", 6))
    bs = int(args.batch_size if args.batch_size is not None else ev.get("batch_size", 64))

    rows = []
    for sid in sample_ids:
        folder = os.path.join(args.patches_dir, sid)
        summary = eval_phase_a_folder(
            folder, ckpt, mosaic_genes, out_dir,
            k_neighbors=k,
            aggregation_mode=str(ev.get("aggregation_mode", "attention")),
            use_graph=bool(ev.get("use_graph", False)),
            img_size=int(ev.get("img_size", 128)),
            batch_size=bs,
            num_workers=args.num_workers,
            seed=args.seed,
            log1p=bool(ev.get("log1p_normalize", True)),
        )
        rows.append({key: val for key, val in summary.items() if key != "note"})

    table = pd.DataFrame(rows)
    csv_path = os.path.join(out_dir, "expression_metrics.csv")
    table.to_csv(csv_path, index=False)
    with open(os.path.join(out_dir, "run_config.json"), "w", encoding="utf-8") as f:
        json.dump({
            "checkpoint": ckpt,
            "preset": args.preset,
            "ids": sample_ids,
            "k_neighbors": k,
            "batch_size": bs,
            "patches_dir": os.path.abspath(args.patches_dir),
        }, f, indent=2)
    print(f"[OK] wrote {csv_path}")


if __name__ == "__main__":
    main()
