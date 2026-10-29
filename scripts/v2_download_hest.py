#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Download a HEST-1k colon Xenium subset from Hugging Face (not the full 1 TB)."""
import _repo  # noqa: F401

import argparse
import os

from mosaic.hest_v2 import (
    DEFAULT_HEST_CONFIG,
    DEFAULT_HEST_RAW,
    download_hest,
    load_hest_config,
    resolve_sample_ids,
)


def parse_args():
    p = argparse.ArgumentParser(description="Download HEST colon Xenium samples for MOSAIC v2")
    p.add_argument("--config", default=DEFAULT_HEST_CONFIG)
    p.add_argument("--preset", default="first", help="Config preset: first (TENX114+TENX111) or colon")
    p.add_argument("--ids", default=None, help="Comma-separated sample IDs (overrides --preset)")
    p.add_argument("--hest_dir", default=DEFAULT_HEST_RAW)
    p.add_argument("--assets", default="wsis,st,metadata,transcripts,xenium_seg",
                   help="Comma-separated: wsis,st,metadata,transcripts,xenium_seg")
    p.add_argument("--token", default=None, help="Hugging Face token (else HF_TOKEN)")
    return p.parse_args()


def main():
    args = parse_args()
    cfg = load_hest_config(args.config)
    ids = [x.strip() for x in args.ids.split(",")] if args.ids else None
    sample_ids = resolve_sample_ids(cfg, preset=args.preset, ids=ids)
    assets = [x.strip() for x in args.assets.split(",") if x.strip()]
    print("[INFO] HEST is CC BY-NC-SA 4.0. Accept terms at https://huggingface.co/datasets/MahmoodLab/hest")
    download_hest(sample_ids, args.hest_dir, assets, token=args.token)
    print(f"[OK] downloaded {sample_ids} into {os.path.abspath(args.hest_dir)}")


if __name__ == "__main__":
    main()
