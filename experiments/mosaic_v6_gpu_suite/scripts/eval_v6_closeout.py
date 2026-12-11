#!/usr/bin/env python3
"""v6 REAL closeout — EVAL-ONLY (no new training, no synthetic fallbacks).

Phase1: AMLC test metrics from a8_test.npz + load_slide y + ensembles.
Phase2: HEST reload Img2ExprFromEmbed on cached gauss embeds + ensembles.
Phase3: Visium reload midnight/second_fm/a8 .pt → metrics, SNR ablation, calib, multiscale, compartment.
"""
from __future__ import annotations

import gc
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy import sparse
from scipy.stats import norm as gauss_norm
from scipy.stats import spearmanr

REPO = Path("/workspace/mosaic2_v6")
SUITE = REPO / "experiments/mosaic_v6_gpu_suite"
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(SUITE))

DDOF = 1
BLOCKED = ["UC9", "UC1_NI", "UC6_NI", "4-fold_2_1_1"]
P1_PROTOCOL = "3-fold_1_1_1_UC1_UC6_UC7_only"
Z_LEVELS = {"50": 0.67448975, "80": 1.28155157, "90": 1.64485363, "95": 1.95996398}


def dump(obj, path: Path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=_jsonable) + "\n")


def _jsonable(x):
    if isinstance(x, (np.floating, np.float32, np.float64)):
        return float(x)
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, np.ndarray):
        return x.tolist()
    return str(x)


def sample_mean_std(vals):
    a = np.asarray(vals, dtype=np.float64)
    a = a[np.isfinite(a)]
    if len(a) == 0:
        return {"mean": None, "std": None, "n": 0, "ddof": DDOF}
    return {
        "mean": float(a.mean()),
        "std": float(a.std(ddof=DDOF)) if len(a) > 1 else 0.0,
        "n": int(len(a)),
        "ddof": DDOF,
    }


def per_gene_metric(pred, y, fn):
    vals = []
    for g in range(pred.shape[1]):
        if pred[:, g].std() < 1e-8 or y[:, g].std() < 1e-8:
            continue
        v = fn(pred[:, g], y[:, g])
        if v is not None and np.isfinite(v):
            vals.append(float(v))
    return vals


def _subsample_rows(*arrs, max_n=20000, seed=0):
    n = arrs[0].shape[0]
    if n <= max_n:
        return arrs
    rng = np.random.RandomState(seed)
    idx = np.sort(rng.choice(n, max_n, replace=False))
    return tuple(a[idx] for a in arrs)


def gene_pcc(a, b):
    a = a - a.mean()
    b = b - b.mean()
    den = np.linalg.norm(a) * np.linalg.norm(b) + 1e-8
    return float(np.dot(a, b) / den)


def gene_spearman(a, b):
    r, _ = spearmanr(a, b)
    return float(r) if np.isfinite(r) else None


def mean_gene_pcc(pred, y):
    v = per_gene_metric(pred, y, gene_pcc)
    return float(np.mean(v)) if v else float("nan")


def mean_gene_spearman(pred, y):
    # subsample cells for speed on large AMLC/Visium matrices
    if pred.shape[0] > 30000:
        pred, y = _subsample_rows(pred, y, max_n=30000, seed=2)
    v = per_gene_metric(pred, y, gene_spearman)
    return float(np.mean(v)) if v else float("nan")


def mse(pred, y):
    return float(np.mean((pred - y) ** 2))


def mae(pred, y):
    return float(np.mean(np.abs(pred - y)))


def regression_bundle(mu, y, sg=None):
    out = {
        "pcc_mean": mean_gene_pcc(mu, y),
        "spearman_mean": mean_gene_spearman(mu, y),
        "mse": mse(mu, y),
        "mae": mae(mu, y),
        "n_cells": int(len(mu)),
        "n_genes": int(mu.shape[1]),
    }
    if sg is not None:
        out.update(calibration_bundle(mu, sg, y))
        out["uncertainty_error"] = unc_err_bundle(mu, sg, y)
    return out


def gaussian_nll(mu, var, y):
    var = np.maximum(var.astype(np.float64), 1e-8)
    return float(0.5 * np.mean(((y - mu) ** 2) / var + np.log(var)))


def coverage_levels(mu, var, y):
    std = np.sqrt(np.maximum(var.astype(np.float64), 1e-8))
    err = np.abs(y - mu)
    out = {}
    for name, z in Z_LEVELS.items():
        out[name] = float(np.mean(err <= z * std))
    return out


def ence(mu, var, y, n_bins=10):
    """Expected Normalized Calibration Error on predicted std vs empirical RMSE."""
    std = np.sqrt(np.maximum(var.astype(np.float64), 1e-8)).ravel()
    err = np.abs(y - mu).ravel()
    order = np.argsort(std)
    std, err = std[order], err[order]
    edges = np.linspace(0, len(std), n_bins + 1).astype(int)
    terms = []
    for i in range(n_bins):
        sl = slice(edges[i], edges[i + 1])
        if edges[i + 1] <= edges[i]:
            continue
        rmse = float(np.sqrt(np.mean(err[sl] ** 2)))
        mstd = float(np.mean(std[sl]))
        if mstd < 1e-8:
            continue
        terms.append(abs(rmse - mstd) / mstd)
    return float(np.mean(terms)) if terms else None


def calibration_bundle(mu, sg, y):
    var = np.maximum(sg.astype(np.float64), 1e-8)
    return {
        "gaussian_nll": gaussian_nll(mu, var, y),
        "ence": ence(mu, var, y),
        "coverage": coverage_levels(mu, var, y),
    }


def _partial_spearman(x, y, controls):
    """Spearman of residuals after linear regressing ranks on control ranks."""
    from numpy.linalg import lstsq

    def ranks(v):
        order = v.argsort().argsort().astype(np.float64)
        return order

    rx, ry = ranks(x), ranks(y)
    A = np.column_stack([ranks(c) for c in controls] + [np.ones(len(x))])
    bx, *_ = lstsq(A, rx, rcond=None)
    by, *_ = lstsq(A, ry, rcond=None)
    ex, ey = rx - A @ bx, ry - A @ by
    if ex.std() < 1e-8 or ey.std() < 1e-8:
        return None
    r, _ = spearmanr(ex, ey)
    return float(r) if np.isfinite(r) else None


def unc_err_bundle(mu, sg, y):
    mu_s, sg_s, y_s = _subsample_rows(mu, sg, y, max_n=20000, seed=0)
    std = np.sqrt(np.maximum(sg_s.astype(np.float64), 1e-8))
    err = np.abs(mu_s - y_s)
    per_gene, per_gene_partial_mu, per_gene_partial_absmu = [], [], []
    for g in range(mu_s.shape[1]):
        if std[:, g].std() < 1e-8 or err[:, g].std() < 1e-8:
            continue
        r, _ = spearmanr(std[:, g], err[:, g])
        if np.isfinite(r):
            per_gene.append(float(r))
        p1 = _partial_spearman(std[:, g], err[:, g], [mu_s[:, g]])
        p2 = _partial_spearman(std[:, g], err[:, g], [np.abs(mu_s[:, g])])
        if p1 is not None:
            per_gene_partial_mu.append(p1)
        if p2 is not None:
            per_gene_partial_absmu.append(p2)
    # global on subsample (full ravel of 20k×G is still large — further subsample)
    flat_n = min(200_000, std.size)
    rng = np.random.RandomState(1)
    flat_idx = rng.choice(std.size, flat_n, replace=False)
    r_all, _ = spearmanr(std.ravel()[flat_idx], err.ravel()[flat_idx])
    return {
        "spearman_unc_err_global": float(r_all) if np.isfinite(r_all) else None,
        "spearman_unc_err_per_gene_mean": float(np.mean(per_gene)) if per_gene else None,
        "spearman_unc_err_per_gene_median": float(np.median(per_gene)) if per_gene else None,
        "partial_spearman_ctrl_mu_mean": float(np.mean(per_gene_partial_mu)) if per_gene_partial_mu else None,
        "partial_spearman_ctrl_absmu_mean": float(np.mean(per_gene_partial_absmu)) if per_gene_partial_absmu else None,
        "n_genes_unc": len(per_gene),
        "subsample_cells": int(mu_s.shape[0]),
    }


def snr_g(mu, sg):
    var_mu = mu.var(0)
    e_sg = sg.mean(0)
    return var_mu / (var_mu + e_sg + 1e-12)


def retention_curve(mu, y, scores, keeps, label):
    order = np.argsort(-np.asarray(scores))
    out = {}
    for k in keeps:
        n = max(1, int(round(len(order) * k)))
        idx = order[:n]
        out[f"keep_{int(k * 100)}"] = {
            "pcc_mean": mean_gene_pcc(mu[:, idx], y[:, idx]),
            "n_genes": int(n),
        }
    return {"criterion": label, "keeps": out}


def snr_ablation_isolated(mu, sg, y, keeps, gene_names=None, n_random=10):
    scores_snr = snr_g(mu, sg)
    scores_var = mu.var(0)
    scores_inv = 1.0 / (sg.mean(0) + 1e-12)
    # oracle: per-gene |pcc| on this fold's test
    oracle = np.zeros(mu.shape[1], dtype=np.float64)
    for g in range(mu.shape[1]):
        if mu[:, g].std() < 1e-8 or y[:, g].std() < 1e-8:
            oracle[g] = -1.0
        else:
            oracle[g] = abs(gene_pcc(mu[:, g], y[:, g]))
    rows = [
        retention_curve(mu, y, scores_snr, keeps, "SNR_g"),
        retention_curve(mu, y, scores_var, keeps, "Var(mu)"),
        retention_curve(mu, y, scores_inv, keeps, "1/Mean(var)"),
        retention_curve(mu, y, -scores_snr, keeps, "Bottom"),
        retention_curve(mu, y, oracle, keeps, "Oracle_per_fold"),
    ]
    # Random average ± sd across seeds
    rng_keeps = {f"keep_{int(k * 100)}": [] for k in keeps}
    for s in range(n_random):
        rng = np.random.RandomState(1000 + s)
        perm = rng.permutation(mu.shape[1])
        for k in keeps:
            n = max(1, int(round(len(perm) * k)))
            idx = perm[:n]
            rng_keeps[f"keep_{int(k * 100)}"].append(mean_gene_pcc(mu[:, idx], y[:, idx]))
    random_out = {"criterion": "Random", "n_seeds": n_random, "keeps": {}}
    for key, vals in rng_keeps.items():
        random_out["keeps"][key] = {**sample_mean_std(vals), "n_genes": int(key.split("_")[1]) * mu.shape[1] // 100}
    rows.append(random_out)
    return {"criteria": rows, "keeps": list(keeps), "ddof": DDOF}


# ---------------------------------------------------------------------------
# Phase 1 — AMLC
# ---------------------------------------------------------------------------
def _apply_norm_local(expr, mean, std):
    return ((np.log1p(expr) - mean) / std).astype(np.float32)


def _load_amlc_expr(slide: str) -> np.ndarray:
    p = REPO / f"data/patches128_2_{slide}/expr.npy"
    if not p.exists():
        raise FileNotFoundError(p)
    return np.load(p).astype(np.float32)


def eval_phase1():
    print("[P1] AMLC test eval", flush=True)
    root = SUITE / "checkpoints/amlc_real/a8"
    folds_map = {
        0: {"train": ["UC7"], "val": "UC6", "test": "UC1"},
        1: {"train": ["UC1"], "val": "UC7", "test": "UC6"},
        2: {"train": ["UC6"], "val": "UC1", "test": "UC7"},
    }
    # cache y_true per slide (expr only — no image IO)
    y_cache = {}
    seeds = [42, 43, 44]
    per_seed = {}
    preds_by_fold = {f: {} for f in folds_map}  # fold -> seed -> (mu, sg, y)

    for seed in seeds:
        fold_rows = []
        for fid, fmap in folds_map.items():
            d = root / f"seed{seed}" / f"fold{fid}"
            z = np.load(d / "a8_test.npz")
            mu = z["mu"].astype(np.float32)
            sg = z["sg"].astype(np.float32)
            norm = np.load(d / "norm.npz")
            test_id = fmap["test"]
            if test_id not in y_cache:
                y_cache[test_id] = _load_amlc_expr(test_id)
                print(f"  loaded expr {test_id} {y_cache[test_id].shape}", flush=True)
            y = _apply_norm_local(y_cache[test_id], norm["mean"], norm["std"])
            n = min(len(mu), len(y))
            mu, sg, y = mu[:n], sg[:n], y[:n]
            bund = regression_bundle(mu, y, sg)
            bund.update({"fold": fid, "seed": seed, **fmap, "best_val_pcc_train": json.loads((d / "a8_metrics.json").read_text()).get("best_val_pcc")})
            fold_rows.append(bund)
            preds_by_fold[fid][seed] = (mu, sg, y)
            print(f"  seed{seed} fold{fid} test={test_id} PCC={bund['pcc_mean']:.4f}", flush=True)
        per_seed[str(seed)] = {
            "folds": fold_rows,
            "aggregate": {
                "test_pcc": sample_mean_std([r["pcc_mean"] for r in fold_rows]),
                "test_spearman": sample_mean_std([r["spearman_mean"] for r in fold_rows]),
                "test_mse": sample_mean_std([r["mse"] for r in fold_rows]),
                "test_mae": sample_mean_std([r["mae"] for r in fold_rows]),
                "gaussian_nll": sample_mean_std([r["gaussian_nll"] for r in fold_rows]),
                "ence": sample_mean_std([r["ence"] for r in fold_rows if r.get("ence") is not None]),
            },
        }

    # homogeneous ensembles per fold (average mu/sg across seeds)
    ensembles = {}
    for name, seed_list in [("A8_seed_42_43", [42, 43]), ("A8_seed_42_43_44", [42, 43, 44])]:
        fold_rows = []
        for fid, fmap in folds_map.items():
            mus = [preds_by_fold[fid][s][0] for s in seed_list]
            sgs = [preds_by_fold[fid][s][1] for s in seed_list]
            y = preds_by_fold[fid][seed_list[0]][2]
            mu_e = np.mean(np.stack(mus, 0), 0).astype(np.float32)
            # total var ≈ aleatoric mean + epistemic var of mu
            sg_e = (np.mean(np.stack(sgs, 0), 0) + np.var(np.stack(mus, 0), 0)).astype(np.float32)
            epi = np.var(np.stack(mus, 0), 0).mean()
            bund = regression_bundle(mu_e, y, sg_e)
            bund.update({"fold": fid, **fmap, "epistemic_var_mean": float(epi), "n_seeds": len(seed_list)})
            fold_rows.append(bund)
        ensembles[name] = {
            "folds": fold_rows,
            "aggregate": {
                "test_pcc": sample_mean_std([r["pcc_mean"] for r in fold_rows]),
                "test_spearman": sample_mean_std([r["spearman_mean"] for r in fold_rows]),
                "test_mse": sample_mean_std([r["mse"] for r in fold_rows]),
                "test_mae": sample_mean_std([r["mae"] for r in fold_rows]),
            },
        }

    all_pcc = [r["pcc_mean"] for s in per_seed.values() for r in s["folds"]]
    out = {
        "protocol": P1_PROTOCOL,
        "blocked": BLOCKED,
        "ddof": DDOF,
        "metric_source": "a8_test.npz mu/sg + data/patches128_2_*/expr.npy y_true + norm.npz (no retrain, no image IO)",
        "seeds": per_seed,
        "ensembles": ensembles,
        "overall_test_pcc_9folds": sample_mean_std(all_pcc),
    }
    dump(out, SUITE / "metrics/phase1_closeout_eval.json")
    return out


# ---------------------------------------------------------------------------
# Phase 2 — HEST
# ---------------------------------------------------------------------------
def _load_hest_expr_coords(sample_id, genes, coad_dir):
    import anndata as ad
    import h5py

    patch_path = coad_dir / "patches" / f"{sample_id}.h5"
    adata_path = coad_dir / "adata" / f"{sample_id}.h5ad"
    with h5py.File(patch_path, "r") as f:
        coords = np.asarray(f["coords"][:], dtype=np.float32)
        bc_key = "barcodes" if "barcodes" in f else ("barcode" if "barcode" in f else None)

        def dec(x):
            return x.decode() if isinstance(x, (bytes, bytearray)) else str(x)

        barcodes = [dec(x) for x in f[bc_key][:]] if bc_key else [str(i) for i in range(len(coords))]
    adata = ad.read_h5ad(adata_path)
    var_map = {str(g): i for i, g in enumerate(adata.var_names)}
    gene_idx = np.array([var_map[g] for g in genes], dtype=np.int64)
    obs_names = [str(x) for x in adata.obs_names]
    obs_to_i = {n: i for i, n in enumerate(obs_names)}
    keep_img, keep_obs = [], []
    for j, bc in enumerate(barcodes):
        if bc in obs_to_i:
            keep_img.append(j)
            keep_obs.append(obs_to_i[bc])
        elif str(j) in obs_to_i:
            keep_img.append(j)
            keep_obs.append(obs_to_i[str(j)])
    if len(keep_img) < max(10, int(0.5 * len(coords))):
        keep_img = list(range(len(coords)))
        keep_obs = list(range(adata.n_obs))
    keep_img = np.asarray(keep_img, dtype=np.int64)
    keep_obs = np.asarray(keep_obs, dtype=np.int64)
    coords = coords[keep_img]
    X = adata.X
    if sparse.issparse(X):
        expr = np.asarray(X.tocsr()[keep_obs][:, gene_idx].todense(), dtype=np.float32)
    else:
        expr = np.asarray(X, dtype=np.float32)[keep_obs][:, gene_idx]
    records = [
        {"cx": float(coords[i, 0]), "cy": float(coords[i, 1]), "sample_id": sample_id, "cell_id": i}
        for i in range(len(coords))
    ]
    return expr, records


def _hest_predict(model, emb, records, device, k=6):
    from mosaic.pipeline import knn_indices

    knn = knn_indices(np.array([[r["cx"], r["cy"]] for r in records], np.float32), k)
    model.eval()
    preds = []
    bs = 256
    with torch.no_grad():
        for start in range(0, len(records), bs):
            idx = np.arange(start, min(start + bs, len(records)))
            feat = torch.from_numpy(emb[idx]).to(device)
            neigh = torch.stack([torch.from_numpy(emb[knn[i]]) for i in idx]).to(device)
            pos = torch.zeros(len(idx), k, 5, device=device)
            pred = model(feat, neigh, pos)
            preds.append(pred.float().cpu().numpy())
    return np.concatenate(preds, axis=0).astype(np.float32)


def eval_phase2():
    from mosaic.hest_bench import load_coad_sample, normalize_expr
    from mosaic.hest_bench_hoptimus import Img2ExprFromEmbed

    print("[P2] HEST eval-only reload", flush=True)
    coad_dir = REPO / "data/hest_bench/COAD"
    genes_raw = json.loads((coad_dir / "var_50genes.json").read_text())
    genes = genes_raw["genes"] if isinstance(genes_raw, dict) and "genes" in genes_raw else list(genes_raw)
    task = json.loads((REPO / "resources/v2_hest_colon.json").read_text()) if (REPO / "resources/v2_hest_colon.json").exists() else None
    folds = [
        {"fold": 0, "train": ["TENX111"], "test": ["TENX147", "TENX148", "TENX149"]},
        {"fold": 1, "train": ["TENX147", "TENX148", "TENX149"], "test": ["TENX111"]},
    ]
    samples = ["TENX111", "TENX147", "TENX148", "TENX149"]
    cache = {}
    for sid in samples:
        # Exact same barcode alignment as training (then drop images to save RAM)
        sample = load_coad_sample(str(coad_dir), sid, genes)
        emb = np.load(REPO / f"results/v2/mosaic_v6_real_hest_gauss/seed42/embeddings/{sid}.npy").astype(np.float32)
        assert emb.shape[0] == sample["expr"].shape[0], (sid, emb.shape, sample["expr"].shape)
        cache[sid] = {"emb": emb, "expr": sample["expr"].astype(np.float32), "records": sample["records"]}
        del sample
        print(f"  aligned {sid} n={emb.shape[0]}", flush=True)
        gc.collect()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seeds = [42, 43, 44]
    per_seed = {}
    preds = {}  # (seed, fold) -> (mu, y)

    for seed in seeds:
        out_dir = REPO / f"results/v2/mosaic_v6_real_hest_gauss/seed{seed}"
        fold_rows = []
        for fold in folds:
            fid = fold["fold"]
            # concat test
            te_emb = np.concatenate([cache[s]["emb"] for s in fold["test"]], 0)
            te_expr = np.concatenate([cache[s]["expr"] for s in fold["test"]], 0)
            te_rec = []
            for k, s in enumerate(fold["test"]):
                shift = (10 + k) * 1e5
                for r in cache[s]["records"]:
                    rr = dict(r)
                    rr["cx"] = r["cx"] + shift
                    rr["cy"] = r["cy"] + shift
                    te_rec.append(rr)
            te_norm, _, _ = normalize_expr(te_expr, log1p=True)
            model = Img2ExprFromEmbed(num_genes=len(genes), embed_dim=1536, use_graph=False).to(device)
            sd = torch.load(out_dir / f"expr_model_fold{fid}.pt", map_location=device, weights_only=False)
            model.load_state_dict(sd)
            mu = _hest_predict(model, te_emb, te_rec, device)
            del model
            torch.cuda.empty_cache()
            bund = regression_bundle(mu, te_norm, sg=None)
            bund.update({"fold": fid, "seed": seed, "train": fold["train"], "test": fold["test"],
                         "sigma2_available": False})
            # SNR / calib limited without sigma2
            snr = snr_ablation_isolated(
                mu, np.full_like(mu, float(np.var(te_norm)) + 1e-3), te_norm,
                keeps=(1.0, 0.8, 0.6, 0.4, 0.2),
            )
            # only Var(mu) and Random are meaningful without true sg — still report all with proxy sg
            bund["snr_ablation_note"] = "HEST head is homoscedastic (no σ²); SNR_g/1/Mean(var)/Bottom use proxy constant var; prefer Var(mu) vs Random"
            bund["snr_ablation"] = snr
            fold_rows.append(bund)
            preds[(seed, fid)] = (mu, te_norm)
            print(f"  seed{seed} fold{fid} PCC={bund['pcc_mean']:.4f}", flush=True)
        per_seed[str(seed)] = {
            "folds": fold_rows,
            "aggregate": {
                "test_pcc": sample_mean_std([r["pcc_mean"] for r in fold_rows]),
                "test_spearman": sample_mean_std([r["spearman_mean"] for r in fold_rows]),
                "test_mse": sample_mean_std([r["mse"] for r in fold_rows]),
                "test_mae": sample_mean_std([r["mae"] for r in fold_rows]),
            },
        }

    ensembles = {}
    for name, seed_list in [("Midnight_seed_42_43", [42, 43]), ("Midnight_seed_42_43_44", [42, 43, 44])]:
        fold_rows = []
        for fold in folds:
            fid = fold["fold"]
            mus = [preds[(s, fid)][0] for s in seed_list]
            y = preds[(seed_list[0], fid)][1]
            mu_e = np.mean(np.stack(mus, 0), 0)
            epi = np.var(np.stack(mus, 0), 0)
            bund = regression_bundle(mu_e, y, sg=None)
            bund["epistemic_var_mean"] = float(epi.mean())
            bund["epistemic_var_per_gene_mean"] = epi.mean(0).tolist()[:50]  # truncated in report via json size ok for 50
            bund.update({"fold": fid, "test": fold["test"], "n_seeds": len(seed_list)})
            fold_rows.append(bund)
        ensembles[name] = {
            "folds": fold_rows,
            "aggregate": {
                "test_pcc": sample_mean_std([r["pcc_mean"] for r in fold_rows]),
                "test_spearman": sample_mean_std([r["spearman_mean"] for r in fold_rows]),
                "test_mse": sample_mean_std([r["mse"] for r in fold_rows]),
                "test_mae": sample_mean_std([r["mae"] for r in fold_rows]),
            },
        }

    seed_means = [per_seed[str(s)]["aggregate"]["test_pcc"]["mean"] for s in seeds]
    out = {
        "protocol": "HEST-Bench Task5 COAD Midnight gauss σ=2, 2 patient folds × 3 seeds",
        "ddof": DDOF,
        "sigma2_available": False,
        "calibration": "skipped_no_sigma2",
        "metric_source": "reload expr_model_fold*.pt on cached embeddings + adata expr (eval-only)",
        "seeds": per_seed,
        "ensembles": ensembles,
        "across_seeds_test_pcc": sample_mean_std(seed_means),
        "task_ref": str(task)[:200] if task else None,
    }
    dump(out, SUITE / "metrics/phase2_closeout_eval.json")
    return out


# ---------------------------------------------------------------------------
# Phase 3 — Visium
# ---------------------------------------------------------------------------
def eval_phase3():
    import importlib.util

    print("[P3] Visium eval-only reload", flush=True)
    OUT = SUITE / "checkpoints/visium_real"
    V42C = REPO / "experiments/mosaic_v4_2c_crc_polish"

    def _boot():
        spec_c = importlib.util.spec_from_file_location(
            "src.common",
            V42C / "src" / "common.py",
            submodule_search_locations=[str(V42C / "src")],
        )
        common = importlib.util.module_from_spec(spec_c)
        sys.modules["src.common"] = common
        assert spec_c.loader is not None
        spec_c.loader.exec_module(common)
        common.ROOT = OUT

        def _load(name: str, file: str):
            path = V42C / "src" / file
            spec = importlib.util.spec_from_file_location(
                name, path, submodule_search_locations=[str(V42C / "src")]
            )
            mod = importlib.util.module_from_spec(spec)
            mod.__package__ = "src"
            sys.modules[name] = mod
            assert spec.loader is not None
            spec.loader.exec_module(mod)
            return mod

        models = _load("src.models", "models.py")
        train_utils = _load("src.train_utils", "train_utils.py")
        step4 = _load("src.step4_visiumhd_3fold", "step4_visiumhd_3fold.py")
        step4.CKPT = OUT / "checkpoints" / "v42c_visiumhd_3fold"
        return common, models, train_utils, step4

    common, models, train_utils, step4 = _boot()
    HeteroHead, HeteroImg2Expr = models.HeteroHead, models.HeteroImg2Expr
    predict_a8, predict_embed_head = train_utils.predict_a8, train_utils.predict_embed_head
    fuse_5050 = common.fuse_5050
    VS = common.VISIUM_SAMPLES
    vb = step4._v42b()
    loaded = step4._load_all_samples()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    CKPT = OUT / "checkpoints" / "v42c_visiumhd_3fold"

    gene_lists = [loaded[s]["genes"] for s in VS]
    common = sorted(set(gene_lists[0]).intersection(*gene_lists[1:]))
    for s in VS:
        gmap = {g: i for i, g in enumerate(loaded[s]["genes"])}
        cidx = np.array([gmap[g] for g in common], dtype=np.int64)
        loaded[s]["counts"] = loaded[s]["counts"][:, cidx]
        loaded[s]["genes"] = common

    folds = [
        {"fold": 0, "train": ["P2CRC", "P5CRC"], "test": "P1CRC"},
        {"fold": 1, "train": ["P1CRC", "P5CRC"], "test": "P2CRC"},
        {"fold": 2, "train": ["P1CRC", "P2CRC"], "test": "P5CRC"},
    ]
    # also ingest existing JSON metrics for Ridge/MLP (no saved .pt)
    existing = {
        f["fold"]: json.loads((SUITE / f"checkpoints/visium_real/metrics/step4_visiumhd_fold_{f['fold']}.json").read_text())
        for f in folds
    }

    CONFIGS_INFER = [
        "Midnight_M4b",
        "SecondFM_M4b",
        "A8_M4_pure_bnll",
        "Fuse_50_50",
        "Fuse_50_50_A8_SecondFM",
    ]
    CONFIGS_JSON_ONLY = [
        "Ridge_Midnight",
        "Ridge_SecondFM",
        "MLP_Midnight_noKNN",
        "Fuse_PW_cal_scalar",
    ]
    keeps = (1.0, 0.8, 0.6, 0.4, 0.2, 0.1)
    canon = ["PIGR", "EPCAM", "CEACAM5", "MUC2", "VIM", "COL1A1"]
    fold_results = []

    for fold in folds:
        fid, train_ids, test_id = fold["fold"], fold["train"], fold["test"]
        print(f"[P3] fold{fid} test={test_id}", flush=True)
        mid_ck = torch.load(CKPT / f"midnight_f{fid}.pt", map_location="cpu", weights_only=False)
        hvg_names = mid_ck["hvg_names"]
        mean, std = np.asarray(mid_ck["mean"], np.float32), np.asarray(mid_ck["std"], np.float32)
        hvg_idx = np.array([common.index(g) for g in hvg_names], dtype=np.int64)

        img_te, rec_te, counts_te, emb_te, emb_sf_te = step4._pack(loaded, [test_id], vb)
        y_te = vb._densify_log1p_z(counts_te, hvg_idx, mean, std)
        knn_te = step4._knn_per_slide(rec_te)
        n_genes = len(hvg_names)
        xy_te = np.array([[r["cx"], r["cy"]] for r in rec_te], np.float64)
        um_per_px = float(loaded[test_id].get("um_per_px", 0.2125))

        # Midnight
        mid = HeteroHead(n_genes, emb_te.shape[1]).to(device)
        mid.load_state_dict(mid_ck["state_dict"])
        mu_m, sg_m = predict_embed_head(mid, emb_te, knn_te, np.arange(len(emb_te)), device)
        del mid
        torch.cuda.empty_cache()

        # Second FM
        sf = HeteroHead(n_genes, emb_sf_te.shape[1]).to(device)
        sf_ck = torch.load(CKPT / f"second_fm_f{fid}.pt", map_location="cpu", weights_only=False)
        sf.load_state_dict(sf_ck["state_dict"] if isinstance(sf_ck, dict) and "state_dict" in sf_ck else sf_ck)
        mu_sf, sg_sf = predict_embed_head(sf, emb_sf_te, knn_te, np.arange(len(emb_sf_te)), device)
        del sf
        torch.cuda.empty_cache()

        # A8
        a8 = HeteroImg2Expr(n_genes).to(device)
        a8_ck = torch.load(CKPT / f"a8_f{fid}.pt", map_location="cpu", weights_only=False)
        a8.load_state_dict(a8_ck["state_dict"] if isinstance(a8_ck, dict) and "state_dict" in a8_ck else a8_ck)
        mu_c, sg_c = predict_a8(a8, img_te, rec_te, knn_te, np.arange(len(rec_te)), device)
        del a8
        torch.cuda.empty_cache()

        mu_50, sg_50 = fuse_5050(mu_c, sg_c, mu_m, sg_m)
        mu_a8sf, sg_a8sf = fuse_5050(mu_c, sg_c, mu_sf, sg_sf)

        pred_map = {
            "Midnight_M4b": (mu_m, sg_m),
            "SecondFM_M4b": (mu_sf, sg_sf),
            "A8_M4_pure_bnll": (mu_c, sg_c),
            "Fuse_50_50": (mu_50, sg_50),
            "Fuse_50_50_A8_SecondFM": (mu_a8sf, sg_a8sf),
        }

        fres = {"fold": fid, "train": train_ids, "test": test_id, "n_hvgs": n_genes, "configs": {}}
        for name, (mu, sg) in pred_map.items():
            bund = regression_bundle(mu, y_te, sg)
            bund["multiscale_pcc"] = vb._multiscale_pcc(mu, y_te, xy_te, um_per_px=um_per_px)
            if name == "Fuse_50_50":
                bund["snr_ablation"] = snr_ablation_isolated(mu, sg, y_te, keeps=keeps, gene_names=hvg_names)
                # compartment control
                epi_genes = [g for g in ["PIGR", "EPCAM", "CEACAM5", "MUC2"] if g in hvg_names]
                str_genes = [g for g in ["VIM", "COL1A1"] if g in hvg_names]
                compartment = {
                    "criterion": "bins assigned by mean y_true of epithelial vs stromal canonical markers",
                    "epithelial_markers": epi_genes,
                    "stromal_markers": str_genes,
                    "markers_requested": canon,
                    "markers_present": [g for g in canon if g in hvg_names],
                }
                if epi_genes and str_genes:
                    epi_score = y_te[:, [hvg_names.index(g) for g in epi_genes]].mean(1)
                    str_score = y_te[:, [hvg_names.index(g) for g in str_genes]].mean(1)
                    epi_mask = epi_score >= str_score
                    str_mask = ~epi_mask
                    per_marker = {}
                    for g in canon:
                        if g not in hvg_names:
                            per_marker[g] = {"present": False}
                            continue
                        j = hvg_names.index(g)
                        per_marker[g] = {
                            "present": True,
                            "pcc_epithelial_bins": gene_pcc(mu[epi_mask, j], y_te[epi_mask, j]) if epi_mask.sum() > 10 and y_te[epi_mask, j].std() > 1e-8 else None,
                            "pcc_stromal_bins": gene_pcc(mu[str_mask, j], y_te[str_mask, j]) if str_mask.sum() > 10 and y_te[str_mask, j].std() > 1e-8 else None,
                            "n_epithelial": int(epi_mask.sum()),
                            "n_stromal": int(str_mask.sum()),
                        }
                    compartment["per_marker"] = per_marker
                bund["compartment_control"] = compartment
            # also light SNR for other calibrated heads of interest
            if name in ("Midnight_M4b", "A8_M4_pure_bnll", "Fuse_PW_cal_scalar"):
                bund["snr_ablation_light"] = snr_ablation_isolated(mu, sg, y_te, keeps=(1.0, 0.8, 0.6, 0.4, 0.2))
            fres["configs"][name] = bund
            print(f"  {name} PCC={bund['pcc_mean']:.4f} MAE={bund['mae']:.4f}", flush=True)

        # JSON-only configs: copy metrics + note MAE missing
        ej = existing[fid]["configs"]
        for name in CONFIGS_JSON_ONLY:
            src = ej[name]
            fres["configs"][name] = {
                "pcc_mean": src.get("pcc_mean"),
                "spearman_mean": src.get("spearman_mean"),
                "mse": src.get("mse"),
                "mae": None,
                "mae_note": "not recomputed (no saved .pt / PW needs val temps); values from step4 JSON",
                "spearman_unc_err": src.get("spearman_unc_err"),
                "multiscale_pcc": src.get("multiscale_pcc"),
                "snr_retention_from_step4": src.get("snr_retention"),
                "n_cells": src.get("n_cells"),
                "source": "step4_visiumhd_fold_json",
            }
            if name == "Fuse_PW_cal_scalar":
                # approximate calib from JSON unc only
                fres["configs"][name]["calibration_note"] = "full NLL/ENCE/coverage require re-infer with T_c/T_m; not redone to avoid val refit"

        fold_results.append(fres)
        dump(fres, SUITE / f"metrics/phase3_closeout_fold_{fid}.json")
        gc.collect()
        torch.cuda.empty_cache()

    # aggregates
    by_config = {}
    all_names = CONFIGS_INFER + CONFIGS_JSON_ONLY
    for cfg in all_names:
        by_config[cfg] = {
            "pcc_mean": sample_mean_std([f["configs"][cfg]["pcc_mean"] for f in fold_results if f["configs"][cfg].get("pcc_mean") is not None]),
            "spearman_mean": sample_mean_std([f["configs"][cfg]["spearman_mean"] for f in fold_results if f["configs"][cfg].get("spearman_mean") is not None]),
            "mse": sample_mean_std([f["configs"][cfg]["mse"] for f in fold_results if f["configs"][cfg].get("mse") is not None]),
            "mae": sample_mean_std([f["configs"][cfg]["mae"] for f in fold_results if f["configs"][cfg].get("mae") is not None]),
        }
        if cfg in CONFIGS_INFER:
            by_config[cfg]["gaussian_nll"] = sample_mean_std([f["configs"][cfg]["gaussian_nll"] for f in fold_results])
            by_config[cfg]["ence"] = sample_mean_std([f["configs"][cfg]["ence"] for f in fold_results if f["configs"][cfg].get("ence") is not None])

    # SNR ablation aggregate for Fuse_50_50
    snr_agg = {"keeps": {}, "ddof": DDOF}
    crit_names = ["SNR_g", "Var(mu)", "1/Mean(var)", "Bottom", "Oracle_per_fold", "Random"]
    for crit in crit_names:
        snr_agg["keeps"][crit] = {}
        for k in keeps:
            key = f"keep_{int(k * 100)}"
            vals = []
            for f in fold_results:
                abl = f["configs"]["Fuse_50_50"]["snr_ablation"]
                for c in abl["criteria"]:
                    if c["criterion"] == crit or (crit == "Random" and c["criterion"] == "Random"):
                        cell = c["keeps"][key]
                        vals.append(cell["mean"] if crit == "Random" else cell["pcc_mean"])
            snr_agg["keeps"][crit][key] = sample_mean_std(vals)

    dump(snr_agg, SUITE / "metrics/phase3_snr_ablation.json")

    # multiscale aggregate Fuse
    ms_agg = {}
    for scale in ["16", "55", "110", "220"]:
        ms_agg[scale] = sample_mean_std([
            f["configs"]["Fuse_50_50"]["multiscale_pcc"][scale] for f in fold_results
        ])

    out = {
        "protocol": "VisiumHD CRC 3-fold LOPO P1/P2/P5",
        "ddof": DDOF,
        "n_hvg_intersection_file": 815,
        "metric_source": "reload midnight/second_fm/a8 .pt + fuse (eval-only); Ridge/MLP/PW from step4 JSON",
        "per_fold": fold_results,
        "by_config": by_config,
        "fuse_50_50_multiscale_aggregate": ms_agg,
        "snr_ablation_path": str(SUITE / "metrics/phase3_snr_ablation.json"),
    }
    dump(out, SUITE / "metrics/phase3_closeout_eval.json")
    return out


def main():
    t0 = time.time()
    os.chdir(REPO)
    print("=== eval_v6_closeout START ===", flush=True)
    p1_path = SUITE / "metrics/phase1_closeout_eval.json"
    if p1_path.exists() and os.environ.get("FORCE_P1") != "1":
        print("[P1] reuse existing phase1_closeout_eval.json", flush=True)
        p1 = json.loads(p1_path.read_text())
    else:
        p1 = eval_phase1()
    p2 = eval_phase2()
    p3 = eval_phase3()
    summary = {
        "elapsed_s": time.time() - t0,
        "ddof": DDOF,
        "phase1_overall_test_pcc": p1["overall_test_pcc_9folds"],
        "phase2_across_seeds_test_pcc": p2["across_seeds_test_pcc"],
        "phase3_fuse_50_50_pcc": p3["by_config"]["Fuse_50_50"]["pcc_mean"],
        "no_training": True,
        "no_synthetic_fallback": True,
    }
    dump(summary, SUITE / "metrics/closeout_eval_summary.json")
    print(json.dumps(summary, indent=2), flush=True)
    print("=== eval_v6_closeout DONE ===", flush=True)


if __name__ == "__main__":
    main()
