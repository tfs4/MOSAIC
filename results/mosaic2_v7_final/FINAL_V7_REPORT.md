# MOSAIC-2 v7 — NComm uncertainty / SNR bundle

- Generated (UTC): `2026-12-09T04:10:05.625308+00:00`
- Suite root: `/workspace/mosaic2_v7`
- ddof: **1** (sample sd); no synthetic fallbacks
- AMLC protocol: **3-fold 1/1/1 (UC1, UC6, UC7)** — UC9 = `BLOCKED_MISSING_DATA`

## Status

```json
{
  "phase0_bootstrap": {
    "status": "DONE",
    "at": "2026-12-08T21:22:05.315425+00:00",
    "amlc": "READY",
    "hest": {
      "status": "READY",
      "path": "/workspace/mosaic2_v7/data/hest_bench/COAD"
    },
    "visium": {
      "status": "ATTEMPTED",
      "rc": 0,
      "log": "/workspace/mosaic2_v7/logs/visium_download_orch.log"
    },
    "uc9": "BLOCKED_MISSING_DATA"
  },
  "block1_uncertainty_ood": {
    "status": "RUNNING",
    "at": "2026-12-08T21:22:05.315448+00:00"
  },
  "block2_snr_vs_trainvar": {
    "status": "DONE",
    "at": "2026-12-08T16:44:00.194819+00:00"
  },
  "block3_tcga_baselines": {
    "status": "pending"
  },
  "block4_st_baselines": {
    "status": "pending"
  },
  "updated_at": "2026-12-08T21:22:05.315837+00:00",
  "pack": {
    "status": "DONE",
    "at": "2026-12-08T16:44:00.202424+00:00",
    "zip": "/workspace/mosaic2_v7/bundles/mosaic2_v7_ncomm_bundle.zip",
    "sha256": "6556cf3ff07489c84cb99dafb17bd2b08010e3afa98f289c5aa81e2dcc0d1fa9",
    "report": "/workspace/mosaic2_v7/reports/FINAL_V7_REPORT.md"
  }
}
```

## Block 1 — Uncertainty, calibration, OOD

### AMLC — `midnight12k`

| Metric | mean ± sd (ddof=1) |
|---|---|
| Mix NLL (correct σ²_mix) | 1.4603 ± 0.1996 |
| Mix NLL (wrong ¼(σ1²+σ2²)) | 1.9979 ± 0.3350 |
| ΔNLL (wrong−correct) | 0.5376 ± 0.1356 |
| Deep-ensemble NLL (total var) | 1.4585 ± 0.1982 |
| Deep-ensemble ENCE | 0.5147 ± 0.0129 |

Split conformal (per fold):

```json
[
  {
    "fold": 0,
    "seed": 42,
    "alpha_0.1": {
      "q": 0.5370425879953948,
      "empirical_coverage": 0.8881942035282722,
      "mean_width": 0.9123932850553578,
      "n_cal": 66562920
    },
    "alpha_0.2": {
      "q": 0.3032839617388737,
      "empirical_coverage": 0.7878159520186581,
      "mean_width": 0.5152556917104444,
      "n_cal": 66562920
    }
  },
  {
    "fold": 1,
    "seed": 42,
    "alpha_0.1": {
      "q": 0.6929635043040946,
      "empirical_coverage": 0.9027114727655902,
      "mean_width": 1.296243008228677,
      "n_cal": 66562920
    },
    "alpha_0.2": {
      "q": 0.3878305358759965,
      "empirical_coverage": 0.8000894508081756,
      "mean_width": 0.7254676723728741,
      "n_cal": 66562920
    }
  },
  {
    "fold": 2,
    "seed": 42,
    "alpha_0.1": {
      "q": 0.6788977230698473,
      "empirical_coverage": 0.8975948621244381,
      "mean_width": 1.2103997359857137,
      "n_cal": 102939260
    },
    "alpha_0.2": {
      "q": 0.3880595137640723,
      "empirical_coverage": 0.8002360773836243,
      "mean_width": 0.6918672975994832,
      "n_cal": 102939260
    }
  }
]
```

OOD L1–L3: `{
  "status": "DEFERRED_NO_PERTURBED_NPZ",
  "note": "L1\u2013L3 AUROC requires perturbed test npz (stain/defocus/jpeg); clean-domain ensemble/mix/conformal completed. Perturbation inference queued when stress patches available."
}`

### AMLC — `convnext_tiny`

| Metric | mean ± sd (ddof=1) |
|---|---|
| Mix NLL (correct σ²_mix) | 2.8822 ± 0.4392 |
| Mix NLL (wrong ¼(σ1²+σ2²)) | 4.7716 ± 0.8682 |
| ΔNLL (wrong−correct) | 1.8894 ± 0.4308 |
| Deep-ensemble NLL (total var) | 2.8067 ± 0.4081 |
| Deep-ensemble ENCE | 0.5374 ± 0.0382 |

Split conformal (per fold):

```json
[
  {
    "fold": 0,
    "seed": 42,
    "alpha_0.1": {
      "q": 0.5114507345724727,
      "empirical_coverage": 0.8904171919116283,
      "mean_width": 1.0803805336618435,
      "n_cal": 66562920
    },
    "alpha_0.2": {
      "q": 0.2940655606348278,
      "empirical_coverage": 0.7879690924110547,
      "mean_width": 0.6211794916978576,
      "n_cal": 66562920
    }
  },
  {
    "fold": 1,
    "seed": 42,
    "alpha_0.1": {
      "q": 0.6425230828780921,
      "empirical_coverage": 0.9017987792024151,
      "mean_width": 1.4621977377644575,
      "n_cal": 66562920
    },
    "alpha_0.2": {
      "q": 0.3558863220794896,
      "empirical_coverage": 0.7932202640664019,
      "mean_width": 0.8098949110357102,
      "n_cal": 66562920
    }
  },
  {
    "fold": 2,
    "seed": 42,
    "alpha_0.1": {
      "q": 0.6221725312493712,
      "empirical_coverage": 0.8980747238853103,
      "mean_width": 1.4169634695293087,
      "n_cal": 102939260
    },
    "alpha_0.2": {
      "q": 0.3629170649297822,
      "empirical_coverage": 0.8053523793727799,
      "mean_width": 0.8265235085863772,
      "n_cal": 102939260
    }
  }
]
```

OOD L1–L3: `{
  "status": "DEFERRED_NO_PERTURBED_NPZ",
  "note": "L1\u2013L3 AUROC requires perturbed test npz (stain/defocus/jpeg); clean-domain ensemble/mix/conformal completed. Perturbation inference queued when stress patches available."
}`

## Block 2 — SNR_g vs Var(y_train)

### AMLC — `midnight12k`

| Method | 100% | 80% | 60% | 40% | 20% | 10% |
| Method | 100% | 80% | 60% | 40% | 20% | 10% |
|---|---|---|---|---|---|---|
| SNR_g | 0.2036 ± 0.0112 | 0.2405 ± 0.0132 | 0.2789 ± 0.0135 | 0.3292 ± 0.0134 | 0.4123 ± 0.0136 | 0.4892 ± 0.0179 |
| Var(mu_hat) | 0.2036 ± 0.0112 | 0.2383 ± 0.0127 | 0.2745 ± 0.0127 | 0.3212 ± 0.0095 | 0.4023 ± 0.0195 | 0.4707 ± 0.0278 |
| Var(y_train) | 0.2036 ± 0.0112 | 0.2010 ± 0.0096 | 0.1970 ± 0.0085 | 0.2222 ± 0.0113 | 0.2351 ± 0.0167 | 0.2350 ± 0.0218 |
| Random | 0.2036 ± 0.0112 | 0.2042 ± 0.0113 | 0.2022 ± 0.0113 | 0.2044 ± 0.0117 | 0.2006 ± 0.0144 | 0.1955 ± 0.0146 |
| Oracle | 0.2036 ± 0.0112 | 0.2456 ± 0.0133 | 0.2943 ± 0.0143 | 0.3559 ± 0.0147 | 0.4507 ± 0.0141 | 0.5324 ± 0.0137 |

### AMLC — `convnext_tiny`

| Method | 100% | 80% | 60% | 40% | 20% | 10% |
| Method | 100% | 80% | 60% | 40% | 20% | 10% |
|---|---|---|---|---|---|---|
| SNR_g | 0.1991 ± 0.0201 | 0.2339 ± 0.0226 | 0.2717 ± 0.0257 | 0.3185 ± 0.0248 | 0.3889 ± 0.0200 | 0.4594 ± 0.0264 |
| Var(mu_hat) | 0.1991 ± 0.0201 | 0.2200 ± 0.0171 | 0.2462 ± 0.0128 | 0.2769 ± 0.0102 | 0.3199 ± 0.0101 | 0.3421 ± 0.0322 |
| Var(y_train) | 0.1991 ± 0.0201 | 0.2169 ± 0.0207 | 0.2357 ± 0.0187 | 0.2556 ± 0.0137 | 0.3057 ± 0.0185 | 0.3709 ± 0.0358 |
| Random | 0.1991 ± 0.0201 | 0.1997 ± 0.0203 | 0.1978 ± 0.0206 | 0.1999 ± 0.0215 | 0.1962 ± 0.0236 | 0.1915 ± 0.0229 |
| Oracle | 0.1991 ± 0.0201 | 0.2397 ± 0.0241 | 0.2862 ± 0.0271 | 0.3444 ± 0.0269 | 0.4316 ± 0.0252 | 0.5057 ± 0.0257 |

## Artifacts

- `/workspace/mosaic2_v7/metrics/block1_uncertainty_ood.json`
- `/workspace/mosaic2_v7/metrics/block2_snr_vs_trainvar.json`
- Checkpoints / npz under `/workspace/mosaic2_v7/checkpoints`

