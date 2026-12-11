from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.neighbors import NearestNeighbors

from .paths import CACHE, CKPT, CLASSES, METRICS, REPORTS, SEEDS, dump_json


def _mean_seed_ckpt(model: str, fold: int) -> Path | None:
    # prefer seed 42
    p = CKPT / f"{model}_f{fold}_s42_g100"
    if (p / "model.pt").exists():
        return p
    return None


def ood_auroc() -> dict:
    import torch
    from .models_capsnet import build_model

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    stress = CACHE / "seed42" / "stress"
    if not stress.exists():
        return {"status": "skipped", "reason": "no stress cache"}

    out = {"by_model": {}, "note": "μ-space proxy stress; NI blocked"}
    for model_name in ["V1_CapsNet_Pure", "V3_CapsNet_UncGated", "Baseline_MLP_CE"]:
        ck = _mean_seed_ckpt(model_name, 0)
        if ck is None:
            continue
        blob = torch.load(ck / "model.pt", map_location="cpu", weights_only=False)
        n_genes = int(np.asarray(blob["mean"]).shape[-1])
        model = build_model(model_name, n_genes)
        model.load_state_dict(blob["state_dict"])
        model.to(device).eval()
        mean, std = blob["mean"], blob["std"]
        lv_mean, lv_std = blob["lv_mean"], blob["lv_std"]

        scores = {"neg_max_v": {}, "routing_entropy": {}, "softmax_entropy": {}, "mean_sigma2": {}}
        labels_ood = {}
        for fname in ["L0", "L1_stain", "L2_blur", "L3_jpeg"]:
            z = np.load(stress / f"{fname}.npz")
            mu = (z["mu"].astype(np.float32) - mean) / std
            lv = (np.log(np.maximum(z["sg"].astype(np.float32), 1e-8)) - lv_mean) / lv_std
            with torch.no_grad():
                xb = torch.tensor(mu, device=device)
                lb = torch.tensor(lv, device=device)
                o = model(xb, lb)
                logits = o["logits"]
                if o["v"] is not None:
                    neg_max = -o["v"].norm(dim=-1).max(dim=-1).values.cpu().numpy()
                else:
                    neg_max = -torch.softmax(logits, dim=-1).max(dim=-1).values.cpu().numpy()
                if o["coupling"] is not None:
                    c = o["coupling"].clamp_min(1e-8)
                    ent = (-(c * c.log()).sum(dim=-1)).mean(dim=1).cpu().numpy()
                else:
                    ent = np.full(len(mu), np.nan)
                p = torch.softmax(logits, dim=-1).cpu().numpy()
                sent = -(p * np.log(np.maximum(p, 1e-8))).sum(axis=1)
            scores["neg_max_v"][fname] = neg_max
            scores["routing_entropy"][fname] = ent
            scores["softmax_entropy"][fname] = sent
            scores["mean_sigma2"][fname] = z["sg"].astype(np.float32).mean(axis=1)
            labels_ood[fname] = 0 if fname == "L0" else 1

        aurocs = {}
        for metric, d in scores.items():
            y = np.concatenate([np.full(len(d["L0"]), 0), np.full(len(d["L1_stain"]), 1), np.full(len(d["L2_blur"]), 1), np.full(len(d["L3_jpeg"]), 1)])
            s = np.concatenate([d["L0"], d["L1_stain"], d["L2_blur"], d["L3_jpeg"]])
            m = np.isfinite(s)
            if m.sum() < 10 or len(np.unique(y[m])) < 2:
                aurocs[metric] = None
            else:
                aurocs[metric] = float(roc_auc_score(y[m], s[m]))
            # per family
            for fam in ["L1_stain", "L2_blur", "L3_jpeg"]:
                y2 = np.concatenate([np.zeros(len(d["L0"])), np.ones(len(d[fam]))])
                s2 = np.concatenate([d["L0"], d[fam]])
                m2 = np.isfinite(s2)
                aurocs[f"{metric}__{fam}"] = float(roc_auc_score(y2[m2], s2[m2])) if m2.sum() > 10 else None
        out["by_model"][model_name] = aurocs

    dump_json(out, METRICS / "ood_auroc.json")
    return out


def leiden_ari_nmi() -> dict:
    try:
        import scanpy as sc
        import anndata as ad
        from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
    except Exception as e:
        return {"status": "failed", "error": str(e)}

    out = {"folds": {}}
    resolutions = [round(x, 2) for x in np.linspace(0.1, 1.2, 12)]
    for fold in range(4):
        te = np.load(CACHE / "seed42" / f"fold{fold}" / "fuse_test.npz")
        y = te["labels"]
        mu = te["mu"].astype(np.float32)
        # subsample for speed
        rng = np.random.RandomState(42)
        n = min(8000, len(y))
        idx = rng.choice(len(y), size=n, replace=False)
        y_s, mu_s = y[idx], mu[idx]
        snr_order = np.load(CACHE / "seed42" / f"fold{fold}" / "snr_order.npy")
        mu20 = mu_s[:, snr_order[: max(1, int(0.2 * mu_s.shape[1]))]]

        def run_leiden(X, tag):
            adata = ad.AnnData(X.astype(np.float32))
            sc.pp.scale(adata, max_value=10)
            sc.pp.pca(adata, n_comps=min(50, X.shape[1] - 1, X.shape[0] - 1))
            sc.pp.neighbors(adata, n_neighbors=15, random_state=42)
            best = None
            for r in resolutions:
                sc.tl.leiden(adata, resolution=r, key_added="leiden", random_state=42)
                lab = adata.obs["leiden"].astype(int).to_numpy()
                ari = float(adjusted_rand_score(y_s, lab))
                nmi = float(normalized_mutual_info_score(y_s, lab))
                row = {"resolution": r, "ari": ari, "nmi": nmi, "n_clusters": int(len(np.unique(lab)))}
                if best is None or row["ari"] > best["ari"]:
                    best = row
            return {"best": best, "tag": tag}

        fold_out = {
            "mu_100": run_leiden(mu_s, "mu_100"),
            "mu_snr20": run_leiden(mu20, "mu_snr20"),
        }
        for model_name in ["V1_CapsNet_Pure", "V3_CapsNet_UncGated"]:
            # average capsules across seeds if present; else seed42
            vecs = []
            win = []
            for seed in SEEDS:
                p = CKPT / f"{model_name}_f{fold}_s{seed}_g100" / "test_v.npy"
                if p.exists():
                    v = np.load(p).astype(np.float32)[idx]
                    vecs.append(v.reshape(len(v), -1))
                    # winner capsule
                    norms = np.linalg.norm(v, axis=-1)
                    widx = norms.argmax(axis=1)
                    win.append(v[np.arange(len(v)), widx])
            if vecs:
                V = np.mean(np.stack(vecs, 0), 0)
                W = np.mean(np.stack(win, 0), 0)
                fold_out[f"{model_name}_caps144"] = run_leiden(V, "caps144")
                fold_out[f"{model_name}_winner16"] = run_leiden(W, "winner16")
        out["folds"][str(fold)] = fold_out

    dump_json(out, METRICS / "leiden_ari_nmi.json")
    return out


def interpretability() -> dict:
    import torch
    from .models_capsnet import build_model

    rows = []
    coup_mats = {}
    for fold in range(4):
        for model_name in ["V1_CapsNet_Pure", "V3_CapsNet_UncGated"]:
            ck = _mean_seed_ckpt(model_name, fold)
            if ck is None:
                continue
            coup_path = ck / "test_coupling.npy"
            pred_path = ck / "test_pred.npy"
            if not coup_path.exists():
                continue
            c = np.load(coup_path).astype(np.float32)  # [N, M, K]
            pred = np.load(pred_path)
            # mean coupling conditioned on predicted lineage
            mat = np.zeros((24, 9), dtype=np.float64)
            for k in range(9):
                m = pred == k
                if m.any():
                    mat[:, k] = c[m].mean(axis=0).mean(axis=0) if False else c[m].mean(axis=0)[:, k]
                    # c[m]: [n,k?]; mean over cells -> [M,K], take column k
                    mat[:, k] = c[m].mean(axis=0)[:, k]
            coup_mats[f"{model_name}_fold{fold}"] = mat
            blob = torch.load(ck / "model.pt", map_location="cpu", weights_only=False)
            model = build_model(model_name, int(np.asarray(blob["mean"]).shape[-1]))
            model.load_state_dict(blob["state_dict"])
            # primary projection last linear weights: [M*dp, 256] then first linear [256,G]
            # approximate gene importance via ||W1|| chained
            primary = model.primary.proj
            # Linear0: G->256, Linear1: 256->M*dp
            w0 = primary[0].weight.detach().cpu().numpy()  # [256, G]
            w1 = primary[4].weight.detach().cpu().numpy()  # [M*dp, 256]
            # module gene scores: for each primary module, L2 over d_p rows of w1 @ w0
            M, dp = 24, 8
            gene_scores = []
            for m in range(M):
                wm = w1[m * dp : (m + 1) * dp]  # [dp, 256]
                # effective [dp, G]
                eff = wm @ w0
                gene_scores.append(np.linalg.norm(eff, axis=0))
            gene_scores = np.stack(gene_scores, 0)  # [M,G]
            for k, name in enumerate(CLASSES):
                top_mods = np.argsort(-mat[:, k])[:3]
                for m in top_mods:
                    top_genes = np.argsort(-gene_scores[m])[:10].tolist()
                    rows.append(
                        {
                            "fold": fold,
                            "model": model_name,
                            "lineage": name,
                            "primary_module": int(m),
                            "mean_coupling": float(mat[m, k]),
                            "top10_gene_indices": top_genes,
                        }
                    )
    df = pd.DataFrame(rows)
    out_csv = REPORTS / "routing_interpretability.csv"
    df.to_csv(out_csv, index=False)
    # save mean coupling over folds for V1
    mats = [v for k, v in coup_mats.items() if k.startswith("V1_")]
    if mats:
        mean_c = np.mean(np.stack(mats, 0), 0)
        np.savetxt(REPORTS / "coupling_cij_V1_mean.csv", mean_c, delimiter=",")
    dump_json({"n_rows": len(df), "csv": str(out_csv)}, METRICS / "interpretability.json")
    return {"n_rows": len(df), "csv": str(out_csv)}


def run_analyses() -> dict:
    return {
        "ood": ood_auroc(),
        "leiden": leiden_ari_nmi(),
        "interpretability": interpretability(),
    }
