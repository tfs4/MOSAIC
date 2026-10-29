#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""HEST-1k helpers for MOSAIC v2 (external Phase A test, not paper training).

HEST colon Xenium slides are converted to the same per-nucleus layout as
``scripts/prepare_patches.py`` (manifest.csv + expr.npy + 128 px PNG crops).
The paper 460-gene head is then scored only on the gene intersection.

Outputs must go under ``results/v2/``. Paper run folders are never written.
"""
from __future__ import annotations

import json
import os
import shutil
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

from mosaic.pipeline import REPO_ROOT, generate_predictions, knn_indices, normalize_expr, resolve_paths

DEFAULT_HEST_CONFIG = os.path.join(REPO_ROOT, "resources", "v2_hest_colon.json")
DEFAULT_GENES_LIST = os.path.join(REPO_ROOT, "resources", "gene_panel_460.txt")
DEFAULT_HEST_RAW = os.path.join(REPO_ROOT, "data", "hest", "raw")
DEFAULT_HEST_PATCHES = os.path.join(REPO_ROOT, "data", "hest", "patches")
DEFAULT_V2_OUT = os.path.join(REPO_ROOT, "results", "v2", "hest_external")
HF_REPO_ID = "MahmoodLab/hest"

FEATURE_COLS = ("feature_name", "gene", "gene_name", "target", "name")
X_COLS = ("he_x", "x_location", "x", "dapi_x")
Y_COLS = ("he_y", "y_location", "y", "dapi_y")
CELL_COLS = ("cell_id", "nucleus_id", "cell")
UNASSIGNED_IDS = {"", "UNASSIGNED", "NONE", "NAN", "NA", "-1", "4294967295"}

DOWNLOAD_TEMPLATES = {
    "wsis": "wsis/{id}.tif",
    "st": "st/{id}.h5ad",
    "metadata": "metadata/{id}.json",
    "transcripts": "transcripts/{id}_transcripts.parquet",
    "xenium_seg_nucleus": "xenium_seg/{id}_xenium_nucleus_seg.parquet",
    "xenium_seg_cell": "xenium_seg/{id}_xenium_cell_seg.parquet",
}

PAPER_RESULT_MARKERS = (
    "mosaic_k6_seed42",
    "mosaic_k6_seed0",
    "mosaic_k6_seed20",
    "abalation_k",
    "ablation_agg",
)


def load_hest_config(path: Optional[str] = None) -> dict:
    path = os.path.abspath(path or DEFAULT_HEST_CONFIG)
    with open(path, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    cfg["_path"] = path
    return cfg


def resolve_sample_ids(cfg: dict, preset: Optional[str] = None,
                       ids: Optional[Sequence[str]] = None) -> List[str]:
    if ids:
        chosen = [str(x).strip().upper() for x in ids if str(x).strip()]
    else:
        name = (preset or "first").strip().lower()
        presets = cfg.get("presets") or {}
        if name not in presets:
            raise ValueError(f"Unknown preset {name!r}. Choose one of: {sorted(presets)}")
        chosen = [str(x).strip().upper() for x in presets[name]]
    exclude = {str(x).strip().upper() for x in (cfg.get("exclude_ids") or [])}
    bad = [s for s in chosen if s in exclude]
    if bad:
        raise ValueError(f"Excluded sample(s): {bad}")
    return chosen


def assert_v2_out_dir(path: str) -> str:
    """Refuse to write into paper result folders."""
    out = os.path.abspath(path)
    norm = out.replace("\\", "/")
    for marker in PAPER_RESULT_MARKERS:
        if f"/{marker}/" in f"{norm}/" or norm.endswith(f"/{marker}"):
            raise ValueError(
                f"Refusing to write into paper folder {out}. Use results/v2/<name>/."
            )
    if "/results/v2/" not in f"{norm}/" and not norm.endswith("/results/v2"):
        raise ValueError(
            f"v2 HEST outputs must live under results/v2/ (got {out})"
        )
    return out


def load_gene_symbols(path: Optional[str] = None) -> List[str]:
    path = path or DEFAULT_GENES_LIST
    genes = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            g = line.strip()
            if g and not g.startswith("#"):
                genes.append(g)
    if not genes:
        raise ValueError(f"Empty gene list: {path}")
    return genes


def canonical_gene(name: str) -> str:
    return str(name).strip().upper().replace("_", "-")


def gene_intersection(mosaic_genes: Sequence[str], hest_genes: Sequence[str]) -> dict:
    mosaic_map = {}
    for i, g in enumerate(mosaic_genes):
        mosaic_map.setdefault(canonical_gene(g), i)
    hest_idx, mosaic_idx, names = [], [], []
    for j, g in enumerate(hest_genes):
        key = canonical_gene(g)
        if key in mosaic_map:
            hest_idx.append(j)
            mosaic_idx.append(mosaic_map[key])
            names.append(mosaic_genes[mosaic_map[key]])
    return {
        "n_mosaic": int(len(mosaic_genes)),
        "n_hest": int(len(hest_genes)),
        "n_intersection": int(len(names)),
        "genes": names,
        "mosaic_idx": mosaic_idx,
        "hest_idx": hest_idx,
        "mosaic_only": [g for g in mosaic_genes if canonical_gene(g) not in {canonical_gene(x) for x in hest_genes}],
        "hest_only": [g for g in hest_genes if canonical_gene(g) not in mosaic_map],
    }


def _pick_column(columns: Sequence[str], candidates: Sequence[str]) -> Optional[str]:
    lower = {c.lower(): c for c in columns}
    for name in candidates:
        if name.lower() in lower:
            return lower[name.lower()]
    return None


def _is_unassigned(cid) -> bool:
    if cid is None:
        return True
    try:
        if isinstance(cid, (float, np.floating)) and not np.isfinite(cid):
            return True
    except TypeError:
        pass
    text = str(cid).strip().upper()
    if text in UNASSIGNED_IDS:
        return True
    try:
        value = int(float(cid))
    except (TypeError, ValueError):
        return False
    return value < 0 or value == 4294967295


def sample_paths(hest_dir: str, sample_id: str) -> dict:
    sid = sample_id.upper()
    root = os.path.abspath(hest_dir)
    return {
        "id": sid,
        "wsi": os.path.join(root, "wsis", f"{sid}.tif"),
        "adata": os.path.join(root, "st", f"{sid}.h5ad"),
        "metadata": os.path.join(root, "metadata", f"{sid}.json"),
        "transcripts": os.path.join(root, "transcripts", f"{sid}_transcripts.parquet"),
        "nucleus_seg": os.path.join(root, "xenium_seg", f"{sid}_xenium_nucleus_seg.parquet"),
        "cell_seg": os.path.join(root, "xenium_seg", f"{sid}_xenium_cell_seg.parquet"),
        "patch_dir": None,
    }


def read_sample_metadata(hest_dir: str, sample_id: str, cfg: Optional[dict] = None) -> dict:
    paths = sample_paths(hest_dir, sample_id)
    meta = {"id": sample_id.upper()}
    if cfg:
        sample_cfg = (cfg.get("samples") or {}).get(meta["id"], {})
        meta.update(sample_cfg)
    if os.path.isfile(paths["metadata"]):
        with open(paths["metadata"], "r", encoding="utf-8") as f:
            disk = json.load(f)
        meta.update(disk)
    pixel = meta.get("pixel_size_um_estimated") or meta.get("pixel_size_um_embedded")
    if pixel is None:
        raise FileNotFoundError(
            f"{sample_id}: missing pixel size (no metadata JSON and no config fallback)"
        )
    meta["pixel_size_um"] = float(pixel)
    meta["paths"] = paths
    return meta


def read_h5ad_genes(adata_path: str) -> List[str]:
    import anndata as ad

    adata = ad.read_h5ad(adata_path, backed="r")
    try:
        names = [str(x) for x in adata.var_names.tolist()]
    finally:
        if hasattr(adata, "file") and adata.file is not None:
            adata.file.close()
    return names


def hf_login(token: Optional[str] = None) -> Optional[str]:
    token = token or os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if not token:
        return None
    from huggingface_hub import login

    login(token=token, add_to_git_credential=False)
    return token


def hest_allow_patterns(sample_ids: Sequence[str], assets: Sequence[str]) -> List[str]:
    wanted = {a.strip().lower() for a in assets}
    patterns = []
    for sid in sample_ids:
        if "wsis" in wanted:
            patterns.append(DOWNLOAD_TEMPLATES["wsis"].format(id=sid))
        if "st" in wanted:
            patterns.append(DOWNLOAD_TEMPLATES["st"].format(id=sid))
        if "metadata" in wanted:
            patterns.append(DOWNLOAD_TEMPLATES["metadata"].format(id=sid))
        if "transcripts" in wanted:
            patterns.append(DOWNLOAD_TEMPLATES["transcripts"].format(id=sid))
        if "xenium_seg" in wanted:
            patterns.append(DOWNLOAD_TEMPLATES["xenium_seg_nucleus"].format(id=sid))
            patterns.append(DOWNLOAD_TEMPLATES["xenium_seg_cell"].format(id=sid))
    if not patterns:
        raise ValueError(f"No download patterns for assets={list(assets)}")
    return patterns


def download_hest(sample_ids: Sequence[str], local_dir: str, assets: Sequence[str],
                  token: Optional[str] = None) -> str:
    from huggingface_hub import snapshot_download

    hf_login(token)
    local_dir = os.path.abspath(local_dir)
    os.makedirs(local_dir, exist_ok=True)
    patterns = hest_allow_patterns(sample_ids, assets)
    print(f"[INFO] Hugging Face {HF_REPO_ID} -> {local_dir}")
    print(f"[INFO] files: {len(patterns)} patterns for {list(sample_ids)}")
    try:
        snapshot_download(
            repo_id=HF_REPO_ID,
            repo_type="dataset",
            local_dir=local_dir,
            allow_patterns=patterns,
        )
    except Exception as exc:
        raise RuntimeError(
            "HEST download failed. Accept the dataset terms at "
            "https://huggingface.co/datasets/MahmoodLab/hest and export HF_TOKEN."
        ) from exc
    return local_dir


def inspect_sample(hest_dir: str, sample_id: str, mosaic_genes: Sequence[str],
                   cfg: Optional[dict] = None) -> dict:
    meta = read_sample_metadata(hest_dir, sample_id, cfg)
    paths = meta["paths"]
    hest_genes: List[str] = []
    source = None
    if os.path.isfile(paths["adata"]):
        hest_genes = read_h5ad_genes(paths["adata"])
        source = "st_h5ad"
    overlap = gene_intersection(mosaic_genes, hest_genes) if hest_genes else {
        "n_mosaic": len(mosaic_genes),
        "n_hest": 0,
        "n_intersection": 0,
        "genes": [],
        "mosaic_idx": [],
        "hest_idx": [],
        "mosaic_only": list(mosaic_genes),
        "hest_only": [],
    }
    present = {k: os.path.isfile(v) for k, v in paths.items() if k not in ("id", "patch_dir")}
    report = {
        "id": sample_id.upper(),
        "pixel_size_um": meta.get("pixel_size_um"),
        "disease": meta.get("disease"),
        "organ": meta.get("organ"),
        "species": meta.get("species"),
        "role": meta.get("role"),
        "files_present": present,
        "gene_source": source,
        "n_mosaic_genes": overlap["n_mosaic"],
        "n_hest_genes": overlap["n_hest"],
        "n_intersection": overlap["n_intersection"],
        "intersection_genes": overlap["genes"],
        "ready_for_prepare": bool(
            present.get("wsi") and present.get("transcripts")
            and (present.get("nucleus_seg") or present.get("cell_seg"))
        ),
    }
    return report


# ---------------------------------------------------------------------------
# Nucleus / transcript IO
# ---------------------------------------------------------------------------

def _geom_bounds_centroid(geom) -> Tuple[float, float, float, float, float, float]:
    minx, miny, maxx, maxy = geom.bounds
    c = geom.centroid
    return float(c.x), float(c.y), float(minx), float(miny), float(maxx), float(maxy)


def _parse_geometry(value):
    if value is None:
        return None
    if hasattr(value, "bounds") and hasattr(value, "centroid"):
        return value
    from shapely import wkb, wkt
    from shapely.geometry import shape as shapely_shape

    if isinstance(value, (bytes, bytearray, memoryview)):
        return wkb.loads(bytes(value))
    if isinstance(value, dict):
        return shapely_shape(value)
    if isinstance(value, str):
        text = value.strip()
        if text.startswith("{") or text.startswith("["):
            return shapely_shape(json.loads(text))
        return wkt.loads(text)
    return None


def load_nucleus_table(seg_path: str) -> pd.DataFrame:
    """Return one row per nucleus: cell_id, cx, cy, x0, y0, x1, y1 (H&E pixels)."""
    df = pd.read_parquet(seg_path)
    if "geometry" in df.columns:
        rows = []
        cell_ids = df["cell_id"] if "cell_id" in df.columns else df.index
        for cid, geom in zip(cell_ids, df["geometry"]):
            parsed = _parse_geometry(geom)
            if parsed is None or parsed.is_empty:
                continue
            cx, cy, x0, y0, x1, y1 = _geom_bounds_centroid(parsed)
            rows.append(dict(cell_id=cid, cx=cx, cy=cy, x0=x0, y0=y0, x1=x1, y1=y1))
        out = pd.DataFrame(rows)
    elif {"vertex_x", "vertex_y"}.issubset(df.columns):
        cell_col = _pick_column(df.columns, CELL_COLS) or "cell_id"
        grouped = df.groupby(cell_col, sort=False)
        rows = []
        for cid, sub in grouped:
            xs, ys = sub["vertex_x"].to_numpy(), sub["vertex_y"].to_numpy()
            if len(xs) < 3:
                continue
            x0, x1 = float(xs.min()), float(xs.max())
            y0, y1 = float(ys.min()), float(ys.max())
            rows.append(dict(
                cell_id=cid, cx=0.5 * (x0 + x1), cy=0.5 * (y0 + y1),
                x0=x0, y0=y0, x1=x1, y1=y1,
            ))
        out = pd.DataFrame(rows)
    else:
        raise ValueError(
            f"{seg_path}: expected a GeoParquet 'geometry' column or vertex_x/vertex_y"
        )
    if out.empty:
        raise ValueError(f"{seg_path}: no nuclei")
    out = out.loc[~out["cell_id"].map(_is_unassigned)].copy()
    out["cell_id"] = out["cell_id"].astype(str)
    return out.reset_index(drop=True)


def load_transcripts(path: str) -> pd.DataFrame:
    df = pd.read_parquet(path)
    gene_col = _pick_column(df.columns, FEATURE_COLS)
    x_col = _pick_column(df.columns, X_COLS)
    y_col = _pick_column(df.columns, Y_COLS)
    if gene_col is None or x_col is None or y_col is None:
        raise ValueError(
            f"{path}: need gene + x + y columns, got {list(df.columns)}"
        )
    keep = {
        "gene": df[gene_col].astype(str),
        "x": pd.to_numeric(df[x_col], errors="coerce"),
        "y": pd.to_numeric(df[y_col], errors="coerce"),
    }
    cell_col = _pick_column(df.columns, CELL_COLS)
    if cell_col is not None:
        keep["cell_id"] = df[cell_col].astype(str)
    out = pd.DataFrame(keep).dropna(subset=["x", "y", "gene"])
    if "qv" in df.columns:
        out["qv"] = pd.to_numeric(df["qv"], errors="coerce")
    return out.reset_index(drop=True)


def aggregate_expression(nuclei: pd.DataFrame, transcripts: pd.DataFrame,
                         pixel_size_um: float, min_transcripts: int = 5,
                         assign_radius_um: float = 15.0) -> Tuple[pd.DataFrame, np.ndarray, List[str]]:
    """Count transcripts per nucleus. Prefer Xenium cell_id; else nearest centroid."""
    genes = sorted(transcripts["gene"].astype(str).unique())
    gene_to_j = {g: i for i, g in enumerate(genes)}
    n_genes = len(genes)
    nuclei = nuclei.reset_index(drop=True)
    nuc_ids = nuclei["cell_id"].astype(str).tolist()
    id_to_i = {cid: i for i, cid in enumerate(nuc_ids)}
    counts = np.zeros((len(nuclei), n_genes), dtype=np.float32)
    assigned = np.zeros(len(nuclei), dtype=np.int32)

    used_cell_id = False
    if "cell_id" in transcripts.columns:
        matched = transcripts["cell_id"].astype(str).map(id_to_i)
        n_match = int(matched.notna().sum())
        frac = n_match / max(len(transcripts), 1)
        if n_match >= 1 and frac >= 0.2:
            used_cell_id = True
            sub = transcripts.loc[matched.notna(), ["gene", "cell_id"]]
            idx = sub["cell_id"].astype(str).map(id_to_i).to_numpy()
            gidx = sub["gene"].map(gene_to_j).to_numpy()
            valid = np.isfinite(gidx.astype(float))
            np.add.at(counts, (idx[valid], gidx[valid].astype(np.int64)), 1)
            np.add.at(assigned, idx[valid], 1)

    if not used_cell_id:
        from sklearn.neighbors import NearestNeighbors

        coords = nuclei[["cx", "cy"]].to_numpy(dtype=np.float32)
        pts = transcripts[["x", "y"]].to_numpy(dtype=np.float32)
        radius_px = float(assign_radius_um) / float(pixel_size_um)
        nn = NearestNeighbors(n_neighbors=1, algorithm="auto").fit(coords)
        dist, ind = nn.kneighbors(pts)
        keep = dist[:, 0] <= radius_px
        gidx = transcripts["gene"].map(gene_to_j).to_numpy()
        sel = keep & np.isfinite(gidx.astype(float))
        np.add.at(counts, (ind[sel, 0], gidx[sel].astype(np.int64)), 1)
        np.add.at(assigned, ind[sel, 0], 1)

    keep_cells = assigned >= int(min_transcripts)
    nuclei_kept = nuclei.loc[keep_cells].reset_index(drop=True)
    expr = counts[keep_cells]
    print(
        f"[INFO] nuclei={len(nuclei):,} kept={keep_cells.sum():,} "
        f"(min_transcripts={min_transcripts}, assign={'cell_id' if used_cell_id else 'nearest'})"
    )
    return nuclei_kept, expr, genes


# ---------------------------------------------------------------------------
# WSI crop
# ---------------------------------------------------------------------------

class WsiReader:
    """Lazy RGB reader for pyramidal Generic TIFF (openslide, then tifffile+zarr)."""

    def __init__(self, path: str):
        self.path = os.path.abspath(path)
        if not os.path.isfile(self.path):
            raise FileNotFoundError(self.path)
        self.backend = None
        self._os = None
        self._z = None
        self._tif = None
        self.width = 0
        self.height = 0
        self._open()

    def _open(self) -> None:
        try:
            import openslide

            slide = openslide.OpenSlide(self.path)
            self._os = slide
            self.width, self.height = slide.dimensions
            self.backend = "openslide"
            print(f"[INFO] WSI openslide {self.width}x{self.height} {self.path}")
            return
        except Exception as exc:
            print(f"[INFO] openslide unavailable ({exc}); trying tifffile")

        import tifffile
        import zarr

        self._tif = tifffile.TiffFile(self.path)
        series = self._tif.series[0]
        store = series.aszarr()
        root = zarr.open(store, mode="r")
        arr = root if hasattr(root, "shape") else root[0]
        self._z = arr
        shape = arr.shape
        if len(shape) == 2:
            self.height, self.width = int(shape[0]), int(shape[1])
        elif len(shape) == 3:
            if shape[-1] in (1, 3, 4):
                self.height, self.width = int(shape[0]), int(shape[1])
            elif shape[0] in (1, 3, 4):
                self.height, self.width = int(shape[1]), int(shape[2])
            else:
                self.height, self.width = int(shape[0]), int(shape[1])
        else:
            raise RuntimeError(f"Unsupported WSI shape {shape}")
        self.backend = "tifffile"
        print(f"[INFO] WSI tifffile {self.width}x{self.height} {self.path}")

    def close(self) -> None:
        if self._os is not None:
            self._os.close()
            self._os = None
        self._z = None
        if self._tif is not None:
            self._tif.close()
            self._tif = None

    def crop(self, x0: int, y0: int, x1: int, y1: int) -> np.ndarray:
        w_req, h_req = x1 - x0, y1 - y0
        xa, ya = max(0, x0), max(0, y0)
        xb, yb = min(self.width, x1), min(self.height, y1)
        if xb <= xa or yb <= ya:
            return np.full((max(1, h_req), max(1, w_req), 3), 255, dtype=np.uint8)
        if self.backend == "openslide":
            patch = np.asarray(self._os.read_region((xa, ya), 0, (xb - xa, yb - ya)).convert("RGB"))
        else:
            patch = _zarr_slice_rgb(self._z, ya, yb, xa, xb)
        canvas = np.full((h_req, w_req, 3), 255, dtype=np.uint8)
        dy, dx = ya - y0, xa - x0
        canvas[dy:dy + patch.shape[0], dx:dx + patch.shape[1]] = patch
        return canvas


def _to_uint8_rgb(arr: np.ndarray) -> np.ndarray:
    arr = np.asarray(arr)
    if arr.ndim == 2:
        arr = np.stack([arr, arr, arr], axis=-1)
    elif arr.ndim == 3 and arr.shape[0] in (1, 3, 4) and arr.shape[-1] not in (1, 3, 4):
        arr = np.transpose(arr, (1, 2, 0))
    if arr.shape[-1] == 4:
        arr = arr[..., :3]
    elif arr.shape[-1] == 1:
        arr = np.repeat(arr, 3, axis=-1)
    if arr.dtype == np.uint8:
        return arr
    arr = arr.astype(np.float32)
    lo, hi = np.nanmin(arr), np.nanmax(arr)
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
        return np.zeros(arr.shape, dtype=np.uint8)
    arr = np.clip((arr - lo) / (hi - lo), 0, 1)
    return (arr * 255.0 + 0.5).astype(np.uint8)


def _zarr_slice_rgb(arr, y0, y1, x0, x1) -> np.ndarray:
    shape = arr.shape
    if len(shape) == 2:
        patch = np.asarray(arr[y0:y1, x0:x1])
    elif shape[-1] in (1, 3, 4):
        patch = np.asarray(arr[y0:y1, x0:x1])
    elif shape[0] in (1, 3, 4):
        patch = np.asarray(arr[:, y0:y1, x0:x1])
    else:
        patch = np.asarray(arr[y0:y1, x0:x1])
    return _to_uint8_rgb(patch)


def nucleus_crop_box(row: pd.Series, pixel_size_um: float,
                     size_crop: float, target_patch_um: float,
                     crop_mode: str) -> Tuple[int, int, int, int]:
    cx, cy = float(row["cx"]), float(row["cy"])
    if crop_mode == "square_um":
        side = max(float(target_patch_um) / float(pixel_size_um), 8.0)
        half = side / 2.0
        return (int(round(cx - half)), int(round(cy - half)),
                int(round(cx + half)), int(round(cy + half)))
    x0, y0, x1, y1 = float(row["x0"]), float(row["y0"]), float(row["x1"]), float(row["y1"])
    bw = max(x1 - x0, 1.0) * (1.0 + float(size_crop))
    bh = max(y1 - y0, 1.0) * (1.0 + float(size_crop))
    min_side = float(target_patch_um) / float(pixel_size_um)
    bw = max(bw, min_side)
    bh = max(bh, min_side)
    return (int(round(cx - bw / 2.0)), int(round(cy - bh / 2.0)),
            int(round(cx + bw / 2.0)), int(round(cy + bh / 2.0)))


def write_mosaic_folder(sample_id: str, nuclei: pd.DataFrame, expr: np.ndarray,
                        genes: Sequence[str], wsi: WsiReader, out_dir: str,
                        pixel_size_um: float, img_size: int = 128, size_crop: float = 1.0,
                        target_patch_um: float = 64.0, crop_mode: str = "bbox",
                        mosaic_genes: Optional[Sequence[str]] = None,
                        max_cells: Optional[int] = None, seed: int = 42) -> dict:
    os.makedirs(out_dir, exist_ok=True)
    n = len(nuclei)
    if max_cells is not None and n > max_cells:
        rng = np.random.RandomState(seed)
        pick = np.sort(rng.choice(n, size=int(max_cells), replace=False))
        nuclei = nuclei.iloc[pick].reset_index(drop=True)
        expr = expr[pick]
        n = len(nuclei)
    cell_type = "Unlabelled"
    os.makedirs(os.path.join(out_dir, cell_type), exist_ok=True)
    folder_name = os.path.basename(os.path.normpath(out_dir))
    expr_path = os.path.join(out_dir, "expr.npy")
    expr_mm = np.lib.format.open_memmap(expr_path, mode="w+", dtype=np.float32, shape=expr.shape)
    manifest_rows = []
    kept = 0
    for i, row in tqdm(nuclei.iterrows(), total=n, desc=f"patches {sample_id}"):
        x0, y0, x1, y1 = nucleus_crop_box(
            row, pixel_size_um, size_crop, target_patch_um, crop_mode
        )
        patch = wsi.crop(x0, y0, x1, y1)
        if patch.size == 0:
            continue
        pil = Image.fromarray(patch).convert("RGB").resize((img_size, img_size), Image.Resampling.LANCZOS)
        cid = str(row["cell_id"])
        rel = os.path.join(folder_name, cell_type, f"{cid}.png")
        pil.save(os.path.join(out_dir, cell_type, f"{cid}.png"))
        expr_mm[kept] = expr[i]
        manifest_rows.append(dict(
            path=rel,
            cell_type=cell_type,
            cell_id=cid,
            group="hest",
            expr_idx=kept,
            cx=float(row["cx"]),
            cy=float(row["cy"]),
            sample_id=sample_id,
        ))
        kept += 1
    expr_mm.flush()
    if kept == 0:
        raise RuntimeError(f"{sample_id}: no patches written")
    if kept != n:
        trimmed = np.array(expr_mm[:kept], dtype=np.float32)
        del expr_mm
        np.save(expr_path, trimmed)
    manifest = pd.DataFrame(manifest_rows)
    manifest.to_csv(os.path.join(out_dir, "manifest.csv"), index=False)
    genes_path = os.path.join(out_dir, "genes.txt")
    with open(genes_path, "w", encoding="utf-8") as f:
        f.write("\n".join(genes) + "\n")
    overlap = gene_intersection(mosaic_genes or [], genes) if mosaic_genes else None
    meta = {
        "sample_id": sample_id,
        "n_cells": int(kept),
        "n_genes": int(len(genes)),
        "img_size": int(img_size),
        "size_crop": float(size_crop),
        "target_patch_um": float(target_patch_um),
        "crop_mode": crop_mode,
        "pixel_size_um": float(pixel_size_um),
        "wsi_backend": wsi.backend,
        "wsi_width": wsi.width,
        "wsi_height": wsi.height,
        "gene_intersection": None if overlap is None else {
            k: overlap[k] for k in ("n_mosaic", "n_hest", "n_intersection", "genes", "mosaic_idx", "hest_idx")
        },
    }
    with open(os.path.join(out_dir, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print(f"[OK] {sample_id}: {kept} patches -> {out_dir}")
    return meta


def prepare_hest_sample(hest_dir: str, sample_id: str, out_dir: str, cfg: dict,
                        mosaic_genes: Sequence[str], max_cells: Optional[int] = None,
                        seed: int = 42) -> dict:
    prep = cfg.get("prepare") or {}
    meta = read_sample_metadata(hest_dir, sample_id, cfg)
    paths = meta["paths"]
    seg_path = paths["nucleus_seg"] if os.path.isfile(paths["nucleus_seg"]) else paths["cell_seg"]
    if not os.path.isfile(seg_path):
        raise FileNotFoundError(f"{sample_id}: missing xenium_seg ({paths['nucleus_seg']})")
    if not os.path.isfile(paths["transcripts"]):
        raise FileNotFoundError(f"{sample_id}: missing transcripts {paths['transcripts']}")
    nuclei = load_nucleus_table(seg_path)
    transcripts = load_transcripts(paths["transcripts"])
    nuclei, expr, genes = aggregate_expression(
        nuclei, transcripts, meta["pixel_size_um"],
        min_transcripts=int(prep.get("min_transcripts", 5)),
        assign_radius_um=float(prep.get("assign_radius_um", 15.0)),
    )
    wsi = WsiReader(paths["wsi"])
    try:
        info = write_mosaic_folder(
            sample_id, nuclei, expr, genes, wsi, out_dir,
            pixel_size_um=meta["pixel_size_um"],
            img_size=int(prep.get("img_size", 128)),
            size_crop=float(prep.get("size_crop", 1.0)),
            target_patch_um=float(prep.get("target_patch_um", 64.0)),
            crop_mode=str(prep.get("crop_mode", "bbox")),
            mosaic_genes=mosaic_genes,
            max_cells=max_cells,
            seed=seed,
        )
    finally:
        wsi.close()
    info["role"] = meta.get("role")
    info["disease"] = meta.get("disease")
    return info


def load_mosaic_folder(folder: str) -> Tuple[pd.DataFrame, np.ndarray, List[dict], List[str]]:
    folder = os.path.abspath(folder)
    manifest_path = os.path.join(folder, "manifest.csv")
    expr_path = os.path.join(folder, "expr.npy")
    genes_path = os.path.join(folder, "genes.txt")
    if not os.path.isfile(manifest_path) or not os.path.isfile(expr_path):
        raise FileNotFoundError(f"Need manifest.csv and expr.npy in {folder}")
    manifest = pd.read_csv(manifest_path)
    expr = np.load(expr_path).astype(np.float32)
    if len(manifest) != len(expr):
        raise ValueError(f"{folder}: manifest ({len(manifest)}) != expr ({len(expr)})")
    genes = load_gene_symbols(genes_path) if os.path.isfile(genes_path) else [f"g{i}" for i in range(expr.shape[1])]
    records = manifest.to_dict(orient="records")
    resolve_paths(records, manifest_path, folder)
    return manifest, expr, records, genes


def _safe_corr(x: np.ndarray, y: np.ndarray, kind: str) -> float:
    if float(np.std(x)) < 1e-12 or float(np.std(y)) < 1e-12:
        return float("nan")
    if kind == "pearson":
        with np.errstate(invalid="ignore", divide="ignore"):
            c = np.corrcoef(x, y)[0, 1]
    else:
        from scipy.stats import spearmanr

        with np.errstate(invalid="ignore", divide="ignore"):
            c = spearmanr(x, y).correlation
    return float(c) if c is not None and np.isfinite(c) else float("nan")


def expression_metrics(pred: np.ndarray, gt: np.ndarray) -> dict:
    err = pred - gt
    pcc = np.array([_safe_corr(pred[:, g], gt[:, g], "pearson") for g in range(gt.shape[1])])
    spearman = np.array([_safe_corr(pred[:, g], gt[:, g], "spearman") for g in range(gt.shape[1])])
    finite_pcc = pcc[np.isfinite(pcc)]
    finite_sp = spearman[np.isfinite(spearman)]
    return {
        "n_cells": int(pred.shape[0]),
        "n_genes": int(pred.shape[1]),
        "mean_per_gene_pcc": float(np.mean(finite_pcc)) if len(finite_pcc) else float("nan"),
        "median_per_gene_pcc": float(np.median(finite_pcc)) if len(finite_pcc) else float("nan"),
        "mean_per_gene_spearman": float(np.mean(finite_sp)) if len(finite_sp) else float("nan"),
        "median_per_gene_spearman": float(np.median(finite_sp)) if len(finite_sp) else float("nan"),
        "mae": float(np.mean(np.abs(err))),
        "rmse": float(np.sqrt(np.mean(err ** 2))),
        "pcc": pcc,
        "spearman": spearman,
    }


def eval_phase_a_folder(folder: str, checkpoint: str, mosaic_genes: Sequence[str],
                        out_dir: str, k_neighbors: int = 6, aggregation_mode: str = "attention",
                        use_graph: bool = False, img_size: int = 128, batch_size: int = 64,
                        num_workers: int = 4, pos_dim: int = 96, seed: int = 42,
                        log1p: bool = True) -> dict:
    import argparse

    import torch

    from mosaic.pipeline import Img2ExprGnn, set_seed

    set_seed(seed)
    out_dir = assert_v2_out_dir(out_dir)
    os.makedirs(out_dir, exist_ok=True)
    _, expr_raw, records, hest_genes = load_mosaic_folder(folder)
    overlap = gene_intersection(mosaic_genes, hest_genes)
    if overlap["n_intersection"] == 0:
        raise ValueError(f"{folder}: empty gene intersection with the 460-gene panel")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = Img2ExprGnn(
        len(mosaic_genes), dropout=0.1, pos_dim=pos_dim, use_graph=use_graph,
        aggregation_mode=aggregation_mode, use_context=k_neighbors > 0,
    ).to(device)
    state = torch.load(os.path.abspath(checkpoint), map_location=device)
    model.load_state_dict(state)
    model.eval()

    args = argparse.Namespace(
        k_neighbors=k_neighbors, img_size=img_size, batch_size=batch_size,
        num_workers=num_workers, seed=seed, use_graph=use_graph,
    )
    pred_full = generate_predictions(model, records, args, device)
    mosaic_idx = np.asarray(overlap["mosaic_idx"], dtype=np.int64)
    hest_idx = np.asarray(overlap["hest_idx"], dtype=np.int64)
    pred = pred_full[:, mosaic_idx]
    gt, _, _ = normalize_expr(expr_raw[:, hest_idx], log1p=log1p)
    metrics = expression_metrics(pred, gt)
    sample_id = os.path.basename(os.path.normpath(folder))
    pred_path = os.path.join(out_dir, f"expr_pred_full_{sample_id}.npy")
    np.save(pred_path, pred_full.astype(np.float32))
    per_gene = pd.DataFrame({
        "gene": overlap["genes"],
        "pcc": metrics["pcc"],
        "spearman": metrics["spearman"],
    })
    per_gene_path = os.path.join(out_dir, f"expression_metrics_per_gene_{sample_id}.csv")
    per_gene.to_csv(per_gene_path, index=False)
    summary = {
        "sample_id": sample_id,
        "folder": folder,
        "checkpoint": os.path.abspath(checkpoint),
        "device": str(device),
        "n_cells": metrics["n_cells"],
        "n_intersection_genes": overlap["n_intersection"],
        "mean_per_gene_pcc": metrics["mean_per_gene_pcc"],
        "median_per_gene_pcc": metrics["median_per_gene_pcc"],
        "mean_per_gene_spearman": metrics["mean_per_gene_spearman"],
        "median_per_gene_spearman": metrics["median_per_gene_spearman"],
        "mae": metrics["mae"],
        "rmse": metrics["rmse"],
        "k_neighbors": k_neighbors,
        "aggregation_mode": aggregation_mode,
        "log1p_normalize": log1p,
        "pred_path": pred_path,
        "per_gene_path": per_gene_path,
        "note": (
            "PCC/Spearman are the comparable external-test metrics. "
            "MAE/RMSE mix UC6 z-score predictions with HEST-slide z-scores."
        ),
    }
    with open(os.path.join(out_dir, f"metrics_{sample_id}.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(
        f"[OK] {sample_id} n={metrics['n_cells']:,} genes={overlap['n_intersection']} "
        f"PCC={metrics['mean_per_gene_pcc']:.4f} Spearman={metrics['mean_per_gene_spearman']:.4f}"
    )
    return summary


def disk_free_gb(path: str) -> float:
    os.makedirs(path, exist_ok=True)
    usage = shutil.disk_usage(path)
    return usage.free / (1024 ** 3)


def cloud_preflight(hest_dir: str, out_dir: str, checkpoint: Optional[str],
                    min_free_gb: float = 80.0) -> dict:
    import torch

    report = {
        "cuda": bool(torch.cuda.is_available()),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "hf_token": bool(os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")),
        "checkpoint": os.path.abspath(checkpoint) if checkpoint else None,
        "checkpoint_exists": bool(checkpoint and os.path.isfile(checkpoint)),
        "disk_free_gb_data": round(disk_free_gb(hest_dir), 1),
        "disk_free_gb_out": round(disk_free_gb(out_dir), 1),
    }
    print("[INFO] cloud preflight")
    for k, v in report.items():
        print(f"       {k}={v}")
    if report["disk_free_gb_data"] < min_free_gb:
        print(f"[WARN] less than {min_free_gb} GB free under {hest_dir}")
    if not report["hf_token"]:
        print("[WARN] HF_TOKEN not set; download will fail until you accept HEST terms and export a token")
    if checkpoint and not report["checkpoint_exists"]:
        print(f"[WARN] checkpoint missing: {checkpoint} (inspect/prepare can still run)")
    return report
