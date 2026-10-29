#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Gene-panel overlap and file inventory for downloaded HEST samples."""
import _repo  # noqa: F401

import argparse
import json
import os

import pandas as pd

from mosaic.hest_v2 import (
    DEFAULT_GENES_LIST,
    DEFAULT_HEST_CONFIG,
    DEFAULT_HEST_RAW,
    DEFAULT_V2_OUT,
    assert_v2_out_dir,
    inspect_sample,
    load_gene_symbols,
    load_hest_config,
    resolve_sample_ids,
)


def parse_args():
    p = argparse.ArgumentParser(description="Inspect HEST samples vs the MOSAIC 460-gene panel")
    p.add_argument("--config", default=DEFAULT_HEST_CONFIG)
    p.add_argument("--preset", default="first")
    p.add_argument("--ids", default=None)
    p.add_argument("--hest_dir", default=DEFAULT_HEST_RAW)
    p.add_argument("--genes_list", default=DEFAULT_GENES_LIST)
    p.add_argument("--out_dir", default=DEFAULT_V2_OUT)
    return p.parse_args()


def main():
    args = parse_args()
    out_dir = assert_v2_out_dir(args.out_dir)
    os.makedirs(out_dir, exist_ok=True)
    cfg = load_hest_config(args.config)
    ids = [x.strip() for x in args.ids.split(",")] if args.ids else None
    sample_ids = resolve_sample_ids(cfg, preset=args.preset, ids=ids)
    mosaic_genes = load_gene_symbols(args.genes_list)

    rows = []
    for sid in sample_ids:
        report = inspect_sample(args.hest_dir, sid, mosaic_genes, cfg)
        path = os.path.join(out_dir, f"inspect_{sid}.json")
        slim = dict(report)
        genes = slim.pop("intersection_genes")
        with open(path, "w", encoding="utf-8") as f:
            json.dump({**slim, "intersection_genes": genes}, f, indent=2)
        rows.append({
            "id": sid,
            "disease": report.get("disease"),
            "pixel_size_um": report.get("pixel_size_um"),
            "n_hest_genes": report["n_hest_genes"],
            "n_intersection": report["n_intersection"],
            "ready_for_prepare": report["ready_for_prepare"],
            "wsi": report["files_present"].get("wsi"),
            "transcripts": report["files_present"].get("transcripts"),
            "nucleus_seg": report["files_present"].get("nucleus_seg"),
        })
        print(
            f"[OK] {sid}: intersection={report['n_intersection']}/{report['n_mosaic_genes']} "
            f"ready={report['ready_for_prepare']}"
        )

    table = pd.DataFrame(rows)
    csv_path = os.path.join(out_dir, "gene_overlap.csv")
    table.to_csv(csv_path, index=False)
    print(f"[OK] wrote {csv_path}")


if __name__ == "__main__":
    main()
