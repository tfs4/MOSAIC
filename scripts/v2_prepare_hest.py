#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Rebuild MOSAIC-style 128 px nucleus patches from HEST Xenium WSI + segmentation."""
import _repo  # noqa: F401

import argparse
import json
import os

from mosaic.hest_v2 import (
    DEFAULT_GENES_LIST,
    DEFAULT_HEST_CONFIG,
    DEFAULT_HEST_PATCHES,
    DEFAULT_HEST_RAW,
    DEFAULT_V2_OUT,
    assert_v2_out_dir,
    load_gene_symbols,
    load_hest_config,
    prepare_hest_sample,
    resolve_sample_ids,
)


def parse_args():
    p = argparse.ArgumentParser(description="Convert HEST Xenium samples to MOSAIC patch folders")
    p.add_argument("--config", default=DEFAULT_HEST_CONFIG)
    p.add_argument("--preset", default="first")
    p.add_argument("--ids", default=None)
    p.add_argument("--hest_dir", default=DEFAULT_HEST_RAW)
    p.add_argument("--patches_dir", default=DEFAULT_HEST_PATCHES)
    p.add_argument("--out_dir", default=DEFAULT_V2_OUT,
                   help="Where to write prepare_*.json (must be under results/v2/)")
    p.add_argument("--genes_list", default=DEFAULT_GENES_LIST)
    p.add_argument("--max_cells", type=int, default=None, help="Smoke test: keep N nuclei per slide")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main():
    args = parse_args()
    out_dir = assert_v2_out_dir(args.out_dir)
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(args.patches_dir, exist_ok=True)
    cfg = load_hest_config(args.config)
    ids = [x.strip() for x in args.ids.split(",")] if args.ids else None
    sample_ids = resolve_sample_ids(cfg, preset=args.preset, ids=ids)
    mosaic_genes = load_gene_symbols(args.genes_list)

    summaries = []
    for sid in sample_ids:
        folder = os.path.join(args.patches_dir, sid)
        info = prepare_hest_sample(
            args.hest_dir, sid, folder, cfg, mosaic_genes,
            max_cells=args.max_cells, seed=args.seed,
        )
        info["patch_dir"] = os.path.abspath(folder)
        path = os.path.join(out_dir, f"prepare_{sid}.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(info, f, indent=2)
        summaries.append(info)

    with open(os.path.join(out_dir, "prepare_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summaries, f, indent=2)
    print(f"[OK] prepared {len(summaries)} sample(s)")


if __name__ == "__main__":
    main()
