from __future__ import annotations

import hashlib
import shutil
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from .paths import BUNDLES, CONFIG, DDOF, LOGS, METRICS, REPORTS, ROOT, STATE, dump_json, load_json


def _agg_table(grid: dict) -> pd.DataFrame:
    rows = []
    for name, block in (grid.get("main_100") or {}).items():
        a = block.get("agg_macro_f1_inv_sqrt") or {}
        b = block.get("agg_macro_f1") or {}
        c = block.get("agg_bal_acc") or {}
        d = block.get("agg_rare_f1") or {}
        rows.append(
            {
                "model": name,
                "macro_f1_inv_sqrt_mean": a.get("mean"),
                "macro_f1_inv_sqrt_std": a.get("std"),
                "macro_f1_mean": b.get("mean"),
                "macro_f1_std": b.get("std"),
                "bal_acc_mean": c.get("mean"),
                "bal_acc_std": c.get("std"),
                "rare_f1_mean": d.get("mean"),
                "rare_f1_std": d.get("std"),
                "n": a.get("n"),
            }
        )
    return pd.DataFrame(rows)


def write_report(grid: dict, analyses: dict, preflight: dict) -> Path:
    REPORTS.mkdir(parents=True, exist_ok=True)
    df = _agg_table(grid)
    df.to_csv(REPORTS / "metrics_by_model.csv", index=False)

    # lineage table from seed42 fold0 for each model (representative) + aggregate rare
    lin_rows = []
    for name, block in (grid.get("main_100") or {}).items():
        # average per-lineage f1 over runs
        for lineage in [
            "B_Cells",
            "Endothelial_Cells",
            "Epithelial_Cells",
            "Fibroblasts",
            "Glia_Cells",
            "Lymphatic_Endothelial_Cells",
            "Myeloid_Cells",
            "T_Cells",
            "Vascular_Smooth_Muscle",
        ]:
            vals = [r["per_lineage"][lineage]["f1"] for r in block["runs"] if lineage in r.get("per_lineage", {})]
            supports = [r["per_lineage"][lineage]["support"] for r in block["runs"] if lineage in r.get("per_lineage", {})]
            if not vals:
                continue
            lin_rows.append(
                {
                    "model": name,
                    "lineage": lineage,
                    "f1_mean": float(np.mean(vals)),
                    "f1_std": float(np.std(vals, ddof=DDOF)) if len(vals) > 1 else 0.0,
                    "support_mean": float(np.mean(supports)) if supports else None,
                }
            )
    pd.DataFrame(lin_rows).to_csv(REPORTS / "metrics_by_lineage.csv", index=False)

    # SNR curve csv
    snr_rows = []
    for name, cuts in (grid.get("snr_curve") or {}).items():
        for frac, block in cuts.items():
            snr_rows.append({"model": name, "gene_frac": frac, **(block.get("agg") or {})})
    pd.DataFrame(snr_rows).to_csv(REPORTS / "snr_curve.csv", index=False)

    ood = analyses.get("ood") or {}
    leiden = analyses.get("leiden") or {}

    lines = [
        "# CAPSNET_REPORT_v6",
        "",
        f"Mode: `{CONFIG.get('mode')}` | seeds `{CONFIG.get('seeds')}` | ddof=`{DDOF}`",
        "",
        "## Preflight",
        f"- fuse_source: `{preflight.get('fuse_source')}`",
        f"- warnings: {preflight.get('warnings')}",
        f"- UC9 labels: `{((preflight.get('uc9') or {}).get('method'))}` n={((preflight.get('uc9') or {}).get('n'))}",
        f"- stress: `{((preflight.get('stress') or {}).get('type'))}`",
        f"- NI: `{((preflight.get('ni') or {}).get('status'))}`",
        "",
        "## Main comparison (100% genes, mean±s.d. over folds×seeds)",
        "",
        df.to_markdown(index=False) if hasattr(df, "to_markdown") else df.to_string(index=False),
        "",
        "## Paired deltas (CapsNet − controls)",
        "",
    ]
    for name, block in (grid.get("deltas") or {}).items():
        lines.append(f"### {name}")
        for base, d in block.items():
            dm = d["delta_macro_f1_inv_sqrt"]
            dr = d["delta_rare_f1"]
            lines.append(
                f"- vs `{base}`: Δmacro-F1(inv-sqrt)={dm.get('mean'):.4f}±{dm.get('std')}; "
                f"Δrare-F1={dr.get('mean'):.4f}±{dr.get('std')}"
            )
        lines.append("")

    lines += ["## SNR_g retention curve", "", pd.DataFrame(snr_rows).to_string(index=False), ""]
    lines += ["## OOD AUROC (proxy stress)", "", "```json", str(ood)[:4000], "```", ""]
    lines += ["## Leiden ARI/NMI (summary)", "", "```json", str({k: v for k, v in list((leiden.get('folds') or {}).items())[:1]})[:2500], "```", ""]
    lines += [
        "## Notes",
        "- Phase1 AMLC was `DONE_PARTIAL_MIDNIGHT_ONLY` (no A8/Fuse cell matrices); Fuse inputs fall back to Midnight.",
        "- Fold3 UC9 labels via expression label-transfer; μ uses calibrated noise proxy when Midnight UC9 preds absent.",
        "- Histological stress L1–L3 OOD uses μ-space Gaussian proxies; I→NI blocked (no NI patches on instance).",
        "",
    ]
    path = REPORTS / "CAPSNET_REPORT_v6.md"
    path.write_text("\n".join(lines))
    return path


def pack_bundle(grid: dict, analyses: dict, preflight: dict) -> dict:
    BUNDLES.mkdir(parents=True, exist_ok=True)
    write_report(grid, analyses, preflight)
    metrics = {
        "grid": grid,
        "analyses": analyses,
        "preflight": preflight,
        "ddof": DDOF,
        "seeds": CONFIG.get("seeds"),
    }
    # shrink runs payloads in master metrics: keep aggregates + compact run keys
    compact = {
        "main_100": {},
        "snr_curve": grid.get("snr_curve"),
        "deltas": grid.get("deltas"),
        "analyses": {
            "ood": analyses.get("ood"),
            "leiden": analyses.get("leiden"),
            "interpretability": analyses.get("interpretability"),
        },
        "preflight": preflight,
        "ddof": DDOF,
    }
    for name, block in (grid.get("main_100") or {}).items():
        compact["main_100"][name] = {
            "agg_macro_f1_inv_sqrt": block.get("agg_macro_f1_inv_sqrt"),
            "agg_macro_f1": block.get("agg_macro_f1"),
            "agg_bal_acc": block.get("agg_bal_acc"),
            "agg_rare_f1": block.get("agg_rare_f1"),
            "runs": [
                {
                    "fold": r["fold"],
                    "seed": r["seed"],
                    "macro_f1_inv_sqrt": r["macro_f1_inv_sqrt"],
                    "macro_f1": r["macro_f1"],
                    "balanced_accuracy": r["balanced_accuracy"],
                    "rare_f1_mean": r["rare_f1_mean"],
                    "per_lineage": r["per_lineage"],
                    "seconds": r["seconds"],
                }
                for r in block.get("runs", [])
            ],
        }
    dump_json(compact, REPORTS / "capsnet_metrics_v6.json")

    zip_path = BUNDLES / "mosaic2_v6_capsnet_bundle.zip"
    if zip_path.exists():
        zip_path.unlink()
    include = [
        REPORTS / "capsnet_metrics_v6.json",
        REPORTS / "CAPSNET_REPORT_v6.md",
        REPORTS / "preflight_capsnet.json",
        REPORTS / "metrics_by_model.csv",
        REPORTS / "metrics_by_lineage.csv",
        REPORTS / "snr_curve.csv",
        REPORTS / "routing_interpretability.csv",
        REPORTS / "coupling_cij_V1_mean.csv",
        STATE,
        LOGS / "errors.json",
    ]
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for p in include:
            if p and Path(p).exists():
                z.write(p, arcname=str(Path(p).relative_to(ROOT)))
    h = hashlib.sha256(zip_path.read_bytes()).hexdigest()
    (BUNDLES / "mosaic2_v6_capsnet_bundle.sha256").write_text(f"{h}  mosaic2_v6_capsnet_bundle.zip\n")
    return {"zip": str(zip_path), "sha256": h, "size": zip_path.stat().st_size}
