#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Synthetic HEST-shaped inputs to check the v2 conversion path without Hugging Face."""
import _repo  # noqa: F401

import json
import os
import shutil
import tempfile

import numpy as np
import pandas as pd
import tifffile

from mosaic.hest_v2 import (
    gene_intersection,
    load_gene_symbols,
    load_mosaic_folder,
    prepare_hest_sample,
)


def _write_synthetic_sample(root: str, sample_id: str, mosaic_genes) -> None:
    h, w = 512, 640
    rgb = np.zeros((h, w, 3), dtype=np.uint8)
    rgb[..., 0] = 180
    rgb[..., 1] = 120
    rgb[..., 2] = 140
    os.makedirs(os.path.join(root, "wsis"), exist_ok=True)
    os.makedirs(os.path.join(root, "xenium_seg"), exist_ok=True)
    os.makedirs(os.path.join(root, "transcripts"), exist_ok=True)
    os.makedirs(os.path.join(root, "metadata"), exist_ok=True)
    tifffile.imwrite(os.path.join(root, "wsis", f"{sample_id}.tif"), rgb, photometric="rgb")

    nuclei = []
    transcripts = []
    genes = list(mosaic_genes[:12]) + ["NOT_IN_MOSAIC"]
    rng = np.random.RandomState(0)
    for i in range(24):
        cx, cy = 40 + (i % 6) * 90, 40 + (i // 6) * 90
        x0, y0, x1, y1 = cx - 12, cy - 12, cx + 12, cy + 12
        vertices = [
            (x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0),
        ]
        for vx, vy in vertices:
            nuclei.append({"cell_id": i + 1, "vertex_x": vx, "vertex_y": vy})
        n_tx = 8 + int(rng.randint(0, 6))
        for _ in range(n_tx):
            transcripts.append({
                "feature_name": genes[int(rng.randint(0, len(genes)))],
                "he_x": cx + rng.uniform(-8, 8),
                "he_y": cy + rng.uniform(-8, 8),
                "cell_id": i + 1,
            })
    pd.DataFrame(nuclei).to_parquet(os.path.join(root, "xenium_seg", f"{sample_id}_xenium_nucleus_seg.parquet"))
    pd.DataFrame(transcripts).to_parquet(os.path.join(root, "transcripts", f"{sample_id}_transcripts.parquet"))
    with open(os.path.join(root, "metadata", f"{sample_id}.json"), "w", encoding="utf-8") as f:
        json.dump({"id": sample_id, "pixel_size_um_estimated": 0.5, "pixel_size_um_embedded": 0.5}, f)


def main():
    mosaic_genes = load_gene_symbols()
    overlap = gene_intersection(mosaic_genes, mosaic_genes[:20] + ["FAKEGENE"])
    assert overlap["n_intersection"] == 20, overlap

    from mosaic.hest_v2 import assert_v2_out_dir, load_hest_config, resolve_sample_ids

    cfg = load_hest_config()
    assert resolve_sample_ids(cfg, preset="first") == ["TENX114", "TENX111"]
    try:
        resolve_sample_ids(cfg, ids=["TENX127"])
        raise AssertionError("TENX127 must be excluded")
    except ValueError:
        pass
    try:
        assert_v2_out_dir(os.path.join("results", "mosaic_k6_seed42", "hest"))
        raise AssertionError("paper folder must be rejected")
    except ValueError:
        pass
    assert_v2_out_dir(os.path.join("results", "v2", "hest_external"))

    tmp = tempfile.mkdtemp(prefix="mosaic_v2_hest_")
    try:
        sample_id = "SYNTH1"
        _write_synthetic_sample(tmp, sample_id, mosaic_genes)
        cfg = {
            "samples": {sample_id: {"pixel_size_um_estimated": 0.5}},
            "prepare": {
                "img_size": 32, "size_crop": 1.0, "target_patch_um": 16.0,
                "min_transcripts": 5, "assign_radius_um": 15.0, "crop_mode": "bbox",
            },
        }
        out_dir = os.path.join(tmp, "patches", sample_id)
        info = prepare_hest_sample(tmp, sample_id, out_dir, cfg, mosaic_genes, max_cells=None)
        manifest, expr, records, genes = load_mosaic_folder(out_dir)
        assert info["n_cells"] == len(manifest) == len(records) == expr.shape[0]
        assert expr.shape[1] == len(genes) > 0
        assert os.path.isfile(records[0]["path"])
        n_ov = gene_intersection(mosaic_genes, genes)["n_intersection"]
        assert n_ov >= 1, n_ov
        print(f"[OK] smoke test: {info['n_cells']} cells, {len(genes)} genes, intersection={n_ov}")
        print(f"[OK] patches at {out_dir}")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
