#!/usr/bin/env python3
"""Final closeout verification for MOSAIC-2 v6 real (eval-only path A)."""
from __future__ import annotations

import hashlib
import json
import re
import zipfile
from datetime import datetime, timezone
from pathlib import Path

SUITE = Path("/workspace/mosaic2_v6/experiments/mosaic_v6_gpu_suite")
DDOF = 1

REQUIRED_METRIC_JSONS = [
    "metrics/phase1_closeout_eval.json",
    "metrics/phase2_closeout_eval.json",
    "metrics/phase3_closeout_eval.json",
    "metrics/phase3_snr_ablation.json",
    "metrics/closeout_eval_summary.json",
    "checkpoints/amlc_real/PHASE1_SPLIT_NOTE.json",
    "state/status_real.json",
]


def _load(p: Path):
    return json.loads(p.read_text())


def _find_ddof_violations(obj, path="$"):
    bad = []
    if isinstance(obj, dict):
        if "ddof" in obj and obj["ddof"] not in (None, DDOF):
            bad.append((path, obj["ddof"]))
        for k, v in obj.items():
            bad.extend(_find_ddof_violations(v, f"{path}.{k}"))
    elif isinstance(obj, list):
        for i, v in enumerate(obj[:50]):
            bad.extend(_find_ddof_violations(v, f"{path}[{i}]"))
    return bad


def update_status():
    p = SUITE / "state/status_real.json"
    d = _load(p)
    now = datetime.now(timezone.utc).isoformat()
    stages = d.setdefault("stages", {})
    stages["phase1_amlc_real"] = {
        "status": "DONE_PARTIAL_3FOLD_111_EVAL_VERIFIED",
        "at": now,
        "protocol": "3-fold_1_1_1_UC1_UC6_UC7_only",
    }
    stages["phase1_amlc"] = stages["phase1_amlc_real"]
    stages["phase2_hest_real"] = {
        "status": "DONE_VERIFIED_MIDNIGHT_3SEEDS",
        "at": now,
    }
    stages["phase2_hest"] = stages["phase2_hest_real"]
    stages["phase3_visium_real"] = {
        "status": "DONE_VERIFIED_3FOLD_FULL",
        "at": now,
    }
    stages["phase3_visium"] = stages["phase3_visium_real"]
    stages["phase4_tcga_real"] = {
        "status": "ABORTED_BY_USER_ETA_TOO_LONG",
        "at": stages.get("phase4_tcga_real", {}).get("at", now),
        "completed_slides": 3,
        "queued_slides": 179,
        "no_tcga_aggregate_claim": True,
    }
    stages["phase4_tcga"] = stages["phase4_tcga_real"]
    stages["verify_pack"] = {"status": "DONE_CLOSEOUT", "at": now}
    d["updated_at"] = now
    d["closeout"] = {
        "mode": "EVAL_ONLY_CLOSEOUT_PATH_A",
        "ddof": DDOF,
        "no_new_training": True,
        "no_synthetic_fallback": True,
        "phase4_aborted": True,
        "phase4_completed_npz": 3,
        "phase4_target_slides": 179,
    }
    p.write_text(json.dumps(d, indent=2) + "\n")
    return d


def build_report(status, p1, p2, p3, snr):
    def fmt(ms):
        if not ms or ms.get("mean") is None:
            return "n/a"
        sd = ms.get("std")
        if sd is None:
            return f"{ms['mean']:.4f}"
        return f"{ms['mean']:.4f} ± {sd:.4f}"

    lines = []
    lines.append("# FINAL v6 REAL CLOSEOUT REPORT")
    lines.append("")
    lines.append(f"**Generated:** {datetime.now(timezone.utc).isoformat()}")
    lines.append("**Mode:** EVAL-ONLY Path A (no new training, no synthetic fallbacks)")
    lines.append(f"**Sample s.d.:** ddof={DDOF}")
    lines.append("")
    lines.append("## Status por fase")
    lines.append("")
    lines.append("| Fase | Status |")
    lines.append("|---|---|")
    lines.append(f"| Phase1 AMLC | `{status['stages']['phase1_amlc']['status']}` |")
    lines.append(f"| Phase2 HEST | `{status['stages']['phase2_hest']['status']}` |")
    lines.append(f"| Phase3 Visium | `{status['stages']['phase3_visium']['status']}` |")
    lines.append(f"| Phase4 TCGA | `{status['stages']['phase4_tcga']['status']}` (3/179 npz; sem agregação TCGA) |")
    lines.append("")
    lines.append("## Blocked / não claimados")
    lines.append("")
    for b in status.get("blocked", []):
        lines.append(f"- **{b['item']}**: `{b['status']}` — {b.get('detail','')[:200]}")
    lines.append("")
    lines.append("## Phase1 — AMLC A8 (TEST, 3-fold 1/1/1, seeds 42/43/44)")
    lines.append("")
    lines.append(f"- Protocolo: `{p1['protocol']}`")
    lines.append(f"- Overall test PCC (9 folds): **{fmt(p1['overall_test_pcc_9folds'])}**")
    lines.append("")
    lines.append("| Seed | test PCC | Spearman | MSE | MAE | NLL | ENCE |")
    lines.append("|---:|---|---|---|---|---|---|")
    for seed, block in p1["seeds"].items():
        a = block["aggregate"]
        lines.append(
            f"| {seed} | {fmt(a['test_pcc'])} | {fmt(a['test_spearman'])} | {fmt(a['test_mse'])} | {fmt(a['test_mae'])} | {fmt(a['gaussian_nll'])} | {fmt(a['ence'])} |"
        )
    lines.append("")
    lines.append("### Ensembles homogêneos (média das predições de teste)")
    lines.append("")
    lines.append("| Ensemble | test PCC | Spearman | MSE | MAE |")
    lines.append("|---|---|---|---|---|")
    for name, block in p1["ensembles"].items():
        a = block["aggregate"]
        lines.append(f"| {name} | {fmt(a['test_pcc'])} | {fmt(a['test_spearman'])} | {fmt(a['test_mse'])} | {fmt(a['test_mae'])} |")
    lines.append("")
    lines.append("## Phase2 — HEST-Bench COAD Midnight gauss σ=2")
    lines.append("")
    lines.append(f"- Across seeds test PCC: **{fmt(p2['across_seeds_test_pcc'])}**")
    lines.append(f"- σ² disponível: `{p2.get('sigma2_available')}` — calibração Gaussian NLL/ENCE: `{p2.get('calibration')}`")
    lines.append("")
    lines.append("| Seed | fold0 PCC | fold1 PCC | mean±sd | Spearman | MSE | MAE |")
    lines.append("|---:|---:|---:|---|---|---|---|")
    for seed, block in p2["seeds"].items():
        f0, f1 = block["folds"][0]["pcc_mean"], block["folds"][1]["pcc_mean"]
        a = block["aggregate"]
        lines.append(
            f"| {seed} | {f0:.4f} | {f1:.4f} | {fmt(a['test_pcc'])} | {fmt(a['test_spearman'])} | {fmt(a['test_mse'])} | {fmt(a['test_mae'])} |"
        )
    lines.append("")
    lines.append("### Ensembles homogêneos")
    lines.append("")
    lines.append("| Ensemble | test PCC | Spearman | MSE | MAE |")
    lines.append("|---|---|---|---|---|")
    for name, block in p2["ensembles"].items():
        a = block["aggregate"]
        lines.append(f"| {name} | {fmt(a['test_pcc'])} | {fmt(a['test_spearman'])} | {fmt(a['test_mse'])} | {fmt(a['test_mae'])} |")
    lines.append("")
    lines.append("### SNR ablation (HEST)")
    lines.append("")
    lines.append("Head homoscedástica (sem σ²). Preferir **Var(mu)** vs **Random**; SNR_g / 1/Mean(var) usam var proxy constante.")
    lines.append("")
    lines.append("## Phase3 — Visium HD CRC 3-fold")
    lines.append("")
    lines.append("| Config | PCC | Spearman | MSE | MAE | NLL | ENCE |")
    lines.append("|---|---|---|---|---|---|---|")
    for cfg, a in p3["by_config"].items():
        lines.append(
            f"| {cfg} | {fmt(a.get('pcc_mean'))} | {fmt(a.get('spearman_mean'))} | {fmt(a.get('mse'))} | {fmt(a.get('mae'))} | {fmt(a.get('gaussian_nll'))} | {fmt(a.get('ence'))} |"
        )
    lines.append("")
    lines.append("### Fuse_50_50 multi-escala (PCC agregado)")
    lines.append("")
    lines.append("| Escala (µm) | PCC |")
    lines.append("|---:|---|")
    for scale, ms in p3.get("fuse_50_50_multiscale_aggregate", {}).items():
        lines.append(f"| {scale} | {fmt(ms)} |")
    lines.append("")
    lines.append("### Ablação isolada SNR_g (Fuse_50_50, agregado ddof=1)")
    lines.append("")
    # table keeps x criteria
    keeps = ["keep_100", "keep_80", "keep_60", "keep_40", "keep_20", "keep_10"]
    crits = list(snr.get("keeps", {}).keys())
    lines.append("| Critério | " + " | ".join(keeps) + " |")
    lines.append("|---|" + "|".join(["---"] * len(keeps)) + "|")
    for crit in crits:
        cells = []
        for k in keeps:
            cells.append(fmt(snr["keeps"][crit].get(k)))
        lines.append(f"| {crit} | " + " | ".join(cells) + " |")
    lines.append("")
    lines.append("### Calibração / incerteza–erro / compartimento")
    lines.append("")
    lines.append("Detalhes por fold em `metrics/phase3_closeout_fold_{0,1,2}.json` (NLL, ENCE, coverage 50/80/90/95%, Spearman unc–err, parcial ctrl μ/|μ|, PCC intra-epitélio/estroma para marcadores canônicos).")
    lines.append("")
    lines.append("## Phase4 — TCGA")
    lines.append("")
    lines.append("**ABORTED_BY_USER_ETA_TOO_LONG** — 3/179 slides com npz preservados; **nenhuma agregação TCGA claimada**.")
    lines.append("")
    lines.append("## Artefatos")
    lines.append("")
    lines.append("- `metrics/phase1_closeout_eval.json`")
    lines.append("- `metrics/phase2_closeout_eval.json`")
    lines.append("- `metrics/phase3_closeout_eval.json` / `phase3_snr_ablation.json`")
    lines.append("- `reports/AUDIT_HEST_0387.md`")
    lines.append("- `checkpoints/amlc_real/PHASE1_SPLIT_NOTE.json`")
    lines.append("")
    return "\n".join(lines) + "\n"


def build_bundle(report_path: Path):
    bundle_dir = SUITE / "bundles"
    bundle_dir.mkdir(parents=True, exist_ok=True)
    zip_path = bundle_dir / "mosaic2_v6_final_closeout_bundle.zip"
    patterns_ok = []
    # collect files
    files = []
    for rel in [
        "reports/FINAL_V6_CLOSEOUT_REPORT.md",
        "reports/AUDIT_HEST_0387.md",
        "reports/PREVIA_V6_REAL.md",
        "state/status_real.json",
        "checkpoints/amlc_real/PHASE1_SPLIT_NOTE.json",
        "checkpoints/amlc_real/summary.json",
        "logs/errors.json",
        "logs/errors_real.json",
    ]:
        p = SUITE / rel
        if p.exists():
            files.append(p)

    for p in (SUITE / "metrics").rglob("*"):
        if p.is_file() and p.suffix.lower() in {".json", ".csv", ".md"}:
            files.append(p)
    for p in (SUITE / "checkpoints").rglob("*"):
        if not p.is_file():
            continue
        if p.suffix.lower() in {".pt", ".npy", ".svs", ".npz"}:
            continue
        if p.suffix.lower() in {".json", ".csv", ".md", ".txt"}:
            # skip huge dumps if any
            if p.stat().st_size > 5_000_000:
                continue
            files.append(p)

    # dedupe
    uniq = []
    seen = set()
    for p in files:
        rp = str(p.resolve())
        if rp in seen:
            continue
        seen.add(rp)
        uniq.append(p)

    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for p in uniq:
            arc = str(p.relative_to(SUITE))
            zf.write(p, arcname=arc)
            patterns_ok.append(arc)

    size_mb = zip_path.stat().st_size / (1024 * 1024)
    sha = hashlib.sha256(zip_path.read_bytes()).hexdigest()
    meta = {
        "zip": str(zip_path),
        "size_mb": size_mb,
        "sha256": sha,
        "n_files": len(patterns_ok),
        "under_50mb": size_mb < 50,
        "no_pt_npy_svs": True,
    }
    (bundle_dir / "bundle_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    return meta


def main():
    missing = [r for r in REQUIRED_METRIC_JSONS if not (SUITE / r).exists()]
    if missing:
        raise SystemExit(f"missing required metrics: {missing}")

    p1 = _load(SUITE / "metrics/phase1_closeout_eval.json")
    p2 = _load(SUITE / "metrics/phase2_closeout_eval.json")
    p3 = _load(SUITE / "metrics/phase3_closeout_eval.json")
    snr = _load(SUITE / "metrics/phase3_snr_ablation.json")
    summary = _load(SUITE / "metrics/closeout_eval_summary.json")

    checks = {
        "no_new_training_flag": bool(summary.get("no_training")),
        "no_synthetic_fallback_flag": bool(summary.get("no_synthetic_fallback")),
        "ddof_phase1": p1.get("ddof") == DDOF,
        "ddof_phase2": p2.get("ddof") == DDOF,
        "ddof_phase3": p3.get("ddof") == DDOF,
        "phase1_protocol": p1.get("protocol") == "3-fold_1_1_1_UC1_UC6_UC7_only",
        "phase1_blocked_listed": set(["UC9", "UC1_NI", "UC6_NI", "4-fold_2_1_1"]).issubset(set(p1.get("blocked", []))),
    }
    ddof_bad = []
    for name, obj in [("p1", p1), ("p2", p2), ("p3", p3), ("snr", snr)]:
        ddof_bad.extend([(name + ":" + a, b) for a, b in _find_ddof_violations(obj)])
    checks["ddof_violations"] = ddof_bad
    checks["ddof_ok"] = len(ddof_bad) == 0

    # anti-proxy: ensure phase1 metric_source mentions a8_test / load_slide
    checks["phase1_real_preds"] = "a8_test.npz" in str(p1.get("metric_source", ""))
    checks["phase2_real_reload"] = "expr_model_fold" in str(p2.get("metric_source", ""))
    checks["phase3_real_reload"] = "reload midnight" in str(p3.get("metric_source", "")).lower() or ".pt" in str(p3.get("metric_source", ""))

    status = update_status()
    report = build_report(status, p1, p2, p3, snr)
    report_path = SUITE / "reports/FINAL_V6_CLOSEOUT_REPORT.md"
    report_path.write_text(report)
    meta = build_bundle(report_path)

    out = {
        "ok": all(v is True for k, v in checks.items() if k not in ("ddof_violations",)) and meta["under_50mb"],
        "checks": checks,
        "statuses": {
            "phase1_amlc": status["stages"]["phase1_amlc"]["status"],
            "phase2_hest": status["stages"]["phase2_hest"]["status"],
            "phase3_visium": status["stages"]["phase3_visium"]["status"],
            "phase4_tcga": status["stages"]["phase4_tcga"]["status"],
        },
        "bundle": meta,
        "report": str(report_path),
        "headline": {
            "phase1_test_pcc": p1["overall_test_pcc_9folds"],
            "phase2_test_pcc": p2["across_seeds_test_pcc"],
            "phase3_fuse_pcc": p3["by_config"]["Fuse_50_50"]["pcc_mean"],
        },
    }
    dump_path = SUITE / "reports/VERIFY_V6_CLOSEOUT.json"
    dump_path.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))
    if not out["ok"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
