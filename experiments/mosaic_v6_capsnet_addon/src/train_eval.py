from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    precision_recall_fscore_support,
)
from torch.utils.data import DataLoader, TensorDataset

from .models_capsnet import MAIN_CONFIGS, SNR_CONFIGS, WeightedMarginLoss, build_model
from .paths import CACHE, CKPT, CLASSES, DDOF, METRICS, RARE, SEEDS, dump_json, load_json


def inv_sqrt_weights(y: np.ndarray, n_cls: int = 9) -> torch.Tensor:
    counts = np.bincount(y.astype(int), minlength=n_cls).astype(np.float64)
    w = 1.0 / np.sqrt(np.maximum(counts, 1.0))
    w = w / w.sum() * n_cls
    return torch.tensor(w, dtype=torch.float32)


def load_split(seed: int, fold: int, role: str):
    p = CACHE / f"seed{seed}" / f"fold{fold}" / f"fuse_{role}.npz"
    z = np.load(p)
    return z["mu"].astype(np.float32), z["sg"].astype(np.float32), z["y_true"].astype(np.float32), z["labels"].astype(np.int64)


def snr_select(mu, sg, snr_order, frac: float):
    if frac >= 0.999:
        return mu, sg
    k = max(1, int(round(mu.shape[1] * frac)))
    idx = snr_order[:k]
    return mu[:, idx], sg[:, idx]


def _metrics_pack(y_true, y_pred, n_cls=9):
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    # inv-sqrt weighted macro-ish: weight per-class f1 by inv-sqrt freq of true labels
    counts = np.bincount(y_true, minlength=n_cls).astype(np.float64)
    w = 1.0 / np.sqrt(np.maximum(counts, 1.0))
    w = w / w.sum()
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=list(range(n_cls)), zero_division=0)
    inv_f1 = float(np.sum(w * f))
    bal = float(balanced_accuracy_score(y_true, y_pred))
    per = {}
    for i, name in enumerate(CLASSES):
        per[name] = {
            "precision": float(p[i]),
            "recall": float(r[i]),
            "f1": float(f[i]),
            "support": int(s[i]),
        }
    rare_f1 = float(np.mean([per[c]["f1"] for c in RARE]))
    return {
        "macro_f1": macro_f1,
        "macro_f1_inv_sqrt": inv_f1,
        "balanced_accuracy": bal,
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "rare_f1_mean": rare_f1,
        "per_lineage": per,
    }


def train_one(
    model_name: str,
    seed: int,
    fold: int,
    gene_frac: float = 1.0,
    max_epochs: int = 30,
    batch_size: int = 1024,
    patience: int = 5,
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tag = f"{model_name}_f{fold}_s{seed}_g{int(gene_frac*100)}"
    out_dir = CKPT / tag
    out_dir.mkdir(parents=True, exist_ok=True)
    done = out_dir / "DONE.json"
    if done.exists():
        return load_json(done)

    # Phase1 vector cache is seed42; classifier initialization/seed varies
    mu_tr, sg_tr, _, y_tr = load_split(42, fold, "train")
    mu_va, sg_va, _, y_va = load_split(42, fold, "val")
    mu_te, sg_te, _, y_te = load_split(42, fold, "test")
    snr_order = np.load(CACHE / "seed42" / f"fold{fold}" / "snr_order.npy")

    # Cap train/val sizes for throughput while keeping class balance approx.
    rng = np.random.RandomState(seed + 17 * fold)
    def _cap(mu, sg, y, n_max):
        if len(y) <= n_max:
            return mu, sg, y
        idx = rng.choice(len(y), size=n_max, replace=False)
        return mu[idx], sg[idx], y[idx]

    mu_tr, sg_tr, y_tr = _cap(mu_tr, sg_tr, y_tr, 60_000)
    mu_va, sg_va, y_va = _cap(mu_va, sg_va, y_va, 25_000)
    # keep full test for reported metrics (may be large; OK)

    mu_tr, sg_tr = snr_select(mu_tr, sg_tr, snr_order, gene_frac)
    mu_va, sg_va = snr_select(mu_va, sg_va, snr_order, gene_frac)
    mu_te, sg_te = snr_select(mu_te, sg_te, snr_order, gene_frac)

    # z-score on train
    mean = mu_tr.mean(0, keepdims=True)
    std = np.maximum(mu_tr.std(0, keepdims=True), 1e-6)
    mu_tr_n = (mu_tr - mean) / std
    mu_va_n = (mu_va - mean) / std
    mu_te_n = (mu_te - mean) / std
    # log var features
    lv_tr = np.log(np.maximum(sg_tr, 1e-8))
    lv_va = np.log(np.maximum(sg_va, 1e-8))
    lv_te = np.log(np.maximum(sg_te, 1e-8))
    lv_mean, lv_std = lv_tr.mean(0, keepdims=True), np.maximum(lv_tr.std(0, keepdims=True), 1e-6)
    lv_tr_n = (lv_tr - lv_mean) / lv_std
    lv_va_n = (lv_va - lv_mean) / lv_std
    lv_te_n = (lv_te - lv_mean) / lv_std

    torch.manual_seed(seed)
    np.random.seed(seed)
    n_genes = mu_tr_n.shape[1]
    model = build_model(model_name, n_genes).to(device)
    w = inv_sqrt_weights(y_tr).to(device)
    if model_name == "Baseline_MLP_CE":
        crit = nn.CrossEntropyLoss(weight=w)
        use_margin = False
    else:
        crit = WeightedMarginLoss(weights=w)
        use_margin = True

    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=2)

    def loader(mu, lv, y, shuffle):
        ds = TensorDataset(
            torch.tensor(mu, dtype=torch.float32),
            torch.tensor(lv, dtype=torch.float32),
            torch.tensor(y, dtype=torch.long),
        )
        return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, drop_last=False)

    tr_loader = loader(mu_tr_n, lv_tr_n, y_tr, True)
    va_loader = loader(mu_va_n, lv_va_n, y_va, False)

    best_f1, best_state, wait = -1.0, None, 0
    history = []
    t0 = time.time()
    for epoch in range(1, max_epochs + 1):
        model.train()
        for xb, lb, yb in tr_loader:
            xb, lb, yb = xb.to(device), lb.to(device), yb.to(device)
            opt.zero_grad(set_to_none=True)
            out = model(xb, lb)
            if use_margin:
                if out["v"] is None:
                    # MLP margin: treat softmax preactivations as 1-d capsules via abs-normalized scores
                    v = F.normalize(out["logits"].unsqueeze(-1), dim=1)
                    # expand to fake d=16 by repeat for margin on norms of logits mapped
                    # simpler: convert logits to probability-like vectors via softplus norms
                    norms = torch.sigmoid(out["logits"])
                    v = norms.unsqueeze(-1).expand(-1, -1, 16) / (16 ** 0.5)
                    loss = crit(v, yb)
                else:
                    loss = crit(out["v"], yb)
                if model_name == "V2_CapsNet_Recon" and hasattr(model, "reconstruct"):
                    rec = model.reconstruct(out["v"], yb)
                    loss = loss + 0.001 * F.mse_loss(rec, xb)
            else:
                loss = crit(out["logits"], yb)
            loss.backward()
            opt.step()

        # val
        model.eval()
        preds, gts = [], []
        with torch.no_grad():
            for xb, lb, yb in va_loader:
                xb, lb = xb.to(device), lb.to(device)
                out = model(xb, lb)
                pred = out["logits"].argmax(dim=-1)
                preds.append(pred.cpu().numpy())
                gts.append(yb.numpy())
        yp, yt = np.concatenate(preds), np.concatenate(gts)
        vf1 = float(f1_score(yt, yp, average="macro", zero_division=0))
        history.append({"epoch": epoch, "val_macro_f1": vf1})
        sched.step(vf1)
        if vf1 > best_f1:
            best_f1 = vf1
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            wait = 0
        else:
            wait += 1
            if wait >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    # do not keep large .pt in final bundle; still save for analyses then optional delete
    torch.save({"state_dict": best_state, "mean": mean, "std": std, "lv_mean": lv_mean, "lv_std": lv_std, "snr_order": snr_order, "gene_frac": gene_frac}, out_dir / "model.pt")

    def predict(mu_n, lv_n):
        model.eval()
        preds = []
        extras = {"v": [], "coupling": [], "logits": []}
        ds = DataLoader(
            TensorDataset(torch.tensor(mu_n), torch.tensor(lv_n)),
            batch_size=1024,
            shuffle=False,
        )
        with torch.no_grad():
            for xb, lb in ds:
                xb, lb = xb.to(device), lb.to(device)
                out = model(xb, lb)
                logits = out["logits"]
                preds.append(logits.argmax(-1).cpu().numpy())
                extras["logits"].append(logits.cpu().numpy())
                if out["v"] is not None:
                    extras["v"].append(out["v"].cpu().numpy())
                if out["coupling"] is not None:
                    extras["coupling"].append(out["coupling"].cpu().numpy())
        pred = np.concatenate(preds)
        for k in list(extras):
            extras[k] = np.concatenate(extras[k], 0) if extras[k] else None
        return pred, extras

    pred_te, extras = predict(mu_te_n, lv_te_n)
    metrics = _metrics_pack(y_te, pred_te)
    metrics.update(
        {
            "model": model_name,
            "seed": seed,
            "fold": fold,
            "gene_frac": gene_frac,
            "best_val_macro_f1": best_f1,
            "epochs_ran": len(history),
            "seconds": time.time() - t0,
            "history": history,
            "n_train": int(len(y_tr)),
            "n_val": int(len(y_va)),
            "n_test": int(len(y_te)),
            "n_genes": int(n_genes),
        }
    )
    # save compact extras for analyses (float16)
    if extras["v"] is not None:
        np.save(out_dir / "test_v.npy", extras["v"].astype(np.float16))
    if extras["coupling"] is not None:
        np.save(out_dir / "test_coupling.npy", extras["coupling"].astype(np.float16))
    np.save(out_dir / "test_logits.npy", extras["logits"].astype(np.float16))
    np.save(out_dir / "test_pred.npy", pred_te.astype(np.int16))
    dump_json(metrics, done)
    dump_json(metrics, METRICS / f"{tag}.json")
    return metrics


def sample_mean_std(vals):
    a = np.asarray(vals, dtype=np.float64)
    if len(a) == 0:
        return {"mean": None, "std": None, "n": 0}
    if len(a) == 1:
        return {"mean": float(a[0]), "std": 0.0, "n": 1}
    return {"mean": float(a.mean()), "std": float(a.std(ddof=DDOF)), "n": int(len(a))}


def run_grid() -> dict:
    results = {"main_100": {}, "snr_curve": {}, "deltas": {}}
    # main 6 configs × 4 folds × 3 seeds at 100%
    for name in MAIN_CONFIGS:
        rows = []
        for fold in range(4):
            if not (CACHE / "seed42" / f"fold{fold}" / "fuse_train.npz").exists():
                continue
            for seed in SEEDS:
                rows.append(train_one(name, seed, fold, gene_frac=1.0))
        results["main_100"][name] = {
            "runs": rows,
            "agg_macro_f1_inv_sqrt": sample_mean_std([r["macro_f1_inv_sqrt"] for r in rows]),
            "agg_macro_f1": sample_mean_std([r["macro_f1"] for r in rows]),
            "agg_bal_acc": sample_mean_std([r["balanced_accuracy"] for r in rows]),
            "agg_rare_f1": sample_mean_std([r["rare_f1_mean"] for r in rows]),
        }

    # SNR curve
    for name in SNR_CONFIGS:
        results["snr_curve"][name] = {}
        for frac in (1.0, 0.4, 0.2, 0.1):
            rows = []
            for fold in range(4):
                if not (CACHE / "seed42" / f"fold{fold}" / "fuse_train.npz").exists():
                    continue
                for seed in SEEDS:
                    rows.append(train_one(name, seed, fold, gene_frac=frac))
            results["snr_curve"][name][str(frac)] = {
                "runs": [{"fold": r["fold"], "seed": r["seed"], "macro_f1_inv_sqrt": r["macro_f1_inv_sqrt"], "rare_f1_mean": r["rare_f1_mean"]} for r in rows],
                "agg": sample_mean_std([r["macro_f1_inv_sqrt"] for r in rows]),
            }

    # paired deltas vs baselines per fold (mean over seeds)
    base_names = ["Baseline_MLP_CE", "Control_MLP_Margin", "Control_Caps_R1"]
    for name in ["V1_CapsNet_Pure", "V2_CapsNet_Recon", "V3_CapsNet_UncGated"]:
        results["deltas"][name] = {}
        for b in base_names:
            deltas_f1, deltas_rare = [], []
            for fold in range(4):
                a = [r for r in results["main_100"][name]["runs"] if r["fold"] == fold]
                bb = [r for r in results["main_100"][b]["runs"] if r["fold"] == fold]
                if not a or not bb:
                    continue
                ma = float(np.mean([x["macro_f1_inv_sqrt"] for x in a]))
                mb = float(np.mean([x["macro_f1_inv_sqrt"] for x in bb]))
                ra = float(np.mean([x["rare_f1_mean"] for x in a]))
                rb = float(np.mean([x["rare_f1_mean"] for x in bb]))
                deltas_f1.append(ma - mb)
                deltas_rare.append(ra - rb)
            results["deltas"][name][b] = {
                "delta_macro_f1_inv_sqrt": sample_mean_std(deltas_f1),
                "delta_rare_f1": sample_mean_std(deltas_rare),
                "per_fold_delta_macro": deltas_f1,
                "per_fold_delta_rare": deltas_rare,
            }

    dump_json(results, METRICS / "grid_results.json")
    return results
