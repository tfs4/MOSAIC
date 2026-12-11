# MOSAIC-2 v7 — NComm uncertainty / SNR bundle

- Generated (UTC): `2026-12-09T12:08:41.835127+00:00`
- Suite root: `/workspace/mosaic2_v7`
- ddof: **1** (sample sd); no synthetic fallbacks
- AMLC protocol: **3-fold 1/1/1 (UC1, UC6, UC7)** — UC9 = `BLOCKED_MISSING_DATA`

## Status

```json
{
  "phase0_bootstrap": {
    "status": "DONE"
  },
  "block1_uncertainty_ood": {
    "status": "DONE",
    "at": "2026-12-09T04:10:05.630690+00:00",
    "amlc_ready": {
      "midnight12k": true,
      "convnext_tiny": true
    }
  },
  "block2_snr_vs_trainvar": {
    "status": "DONE"
  },
  "pack": {
    "status": "DONE",
    "zip": "/workspace/mosaic2_v7/bundles/mosaic2_v7_ncomm_bundle.zip",
    "sha256": "74e90114eab8bbdddc90c310eeb0af48a5efe68dc02c1186f8fb052fdc18a4c4",
    "report": "/workspace/mosaic2_v7/reports/FINAL_V7_REPORT.md"
  },
  "updated_at": "2026-12-09T04:10:05.630700+00:00",
  "note": "ConvNeXt resumed after import fix; Midnight reused from DONE.json"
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

#### OOD L1–L3 (`DONE`)

**Single-branch aleatoric σ²** — AUROC / PCC (mean±sd over folds)

| Condition | AUROC | PCC |
|---|---|---|
| defocus_blur/L1 | 0.4971 ± 0.0041 | 0.2037 ± 0.0108 |
| defocus_blur/L2 | 0.5007 ± 0.0351 | 0.1954 ± 0.0121 |
| defocus_blur/L3 | 0.4471 ± 0.1563 | 0.1684 ± 0.0107 |
| jpeg_noise/L1 | 0.2894 ± 0.1221 | 0.1401 ± 0.0106 |
| jpeg_noise/L2 | 0.3269 ± 0.1646 | 0.1134 ± 0.0059 |
| jpeg_noise/L3 | 0.4470 ± 0.1939 | 0.0662 ± 0.0054 |
| stain_shift/L1 | 0.5035 ± 0.0290 | 0.1988 ± 0.0103 |
| stain_shift/L2 | 0.3677 ± 0.0581 | 0.1798 ± 0.0113 |
| stain_shift/L3 | 0.3115 ± 0.0404 | 0.1578 ± 0.0126 |

**Mix variance (correct)** — AUROC / PCC (mean±sd over folds)

| Condition | AUROC | PCC |
|---|---|---|
| defocus_blur/L1 | 0.4971 ± 0.0041 | 0.2050 ± 0.0109 |
| defocus_blur/L2 | 0.5007 ± 0.0354 | 0.1966 ± 0.0121 |
| defocus_blur/L3 | 0.4471 ± 0.1560 | 0.1697 ± 0.0105 |
| jpeg_noise/L1 | 0.2889 ± 0.1180 | 0.1418 ± 0.0093 |
| jpeg_noise/L2 | 0.3273 ± 0.1583 | 0.1158 ± 0.0044 |
| jpeg_noise/L3 | 0.4471 ± 0.1884 | 0.0682 ± 0.0051 |
| stain_shift/L1 | 0.5035 ± 0.0290 | 0.2002 ± 0.0105 |
| stain_shift/L2 | 0.3675 ± 0.0583 | 0.1815 ± 0.0112 |
| stain_shift/L3 | 0.3116 ± 0.0401 | 0.1599 ± 0.0123 |

**Mix variance (wrong/naive)** — AUROC / PCC (mean±sd over folds)

| Condition | AUROC | PCC |
|---|---|---|
| defocus_blur/L1 | 0.4972 ± 0.0041 | 0.2050 ± 0.0109 |
| defocus_blur/L2 | 0.5008 ± 0.0354 | 0.1966 ± 0.0121 |
| defocus_blur/L3 | 0.4472 ± 0.1561 | 0.1697 ± 0.0105 |
| jpeg_noise/L1 | 0.2880 ± 0.1187 | 0.1418 ± 0.0093 |
| jpeg_noise/L2 | 0.3257 ± 0.1594 | 0.1158 ± 0.0044 |
| jpeg_noise/L3 | 0.4450 ± 0.1898 | 0.0682 ± 0.0051 |
| stain_shift/L1 | 0.5035 ± 0.0290 | 0.2002 ± 0.0105 |
| stain_shift/L2 | 0.3672 ± 0.0581 | 0.1815 ± 0.0112 |
| stain_shift/L3 | 0.3111 ± 0.0400 | 0.1599 ± 0.0123 |

**Branch disagreement (μ1−μ2)²** — AUROC / PCC (mean±sd over folds)

| Condition | AUROC | PCC |
|---|---|---|
| defocus_blur/L1 | 0.4980 ± 0.0005 | 0.2050 ± 0.0109 |
| defocus_blur/L2 | 0.4606 ± 0.0053 | 0.1966 ± 0.0121 |
| defocus_blur/L3 | 0.4212 ± 0.0785 | 0.1697 ± 0.0105 |
| jpeg_noise/L1 | 0.7952 ± 0.1370 | 0.1418 ± 0.0093 |
| jpeg_noise/L2 | 0.8845 ± 0.0873 | 0.1158 ± 0.0044 |
| jpeg_noise/L3 | 0.9249 ± 0.0677 | 0.0682 ± 0.0051 |
| stain_shift/L1 | 0.5093 ± 0.0343 | 0.2002 ± 0.0105 |
| stain_shift/L2 | 0.6032 ± 0.1235 | 0.1815 ± 0.0112 |
| stain_shift/L3 | 0.6875 ± 0.1214 | 0.1599 ± 0.0123 |

**Deep-ensemble epistemic** — AUROC / PCC (mean±sd over folds)

| Condition | AUROC | PCC |
|---|---|---|
| defocus_blur/L1 | 0.4983 ± 0.0004 | 0.2052 ± 0.0109 |
| defocus_blur/L2 | 0.4571 ± 0.0032 | 0.1969 ± 0.0121 |
| defocus_blur/L3 | 0.4192 ± 0.0888 | 0.1701 ± 0.0109 |
| jpeg_noise/L1 | 0.8118 ± 0.1314 | 0.1430 ± 0.0104 |
| jpeg_noise/L2 | 0.9011 ± 0.0769 | 0.1168 ± 0.0056 |
| jpeg_noise/L3 | 0.9518 ± 0.0385 | 0.0693 ± 0.0058 |
| stain_shift/L1 | 0.5124 ± 0.0355 | 0.2003 ± 0.0104 |
| stain_shift/L2 | 0.6161 ± 0.1281 | 0.1817 ± 0.0110 |
| stain_shift/L3 | 0.7093 ± 0.1221 | 0.1603 ± 0.0124 |

**Deep-ensemble total** — AUROC / PCC (mean±sd over folds)

| Condition | AUROC | PCC |
|---|---|---|
| defocus_blur/L1 | 0.4971 ± 0.0041 | 0.2052 ± 0.0109 |
| defocus_blur/L2 | 0.5006 ± 0.0351 | 0.1969 ± 0.0121 |
| defocus_blur/L3 | 0.4468 ± 0.1560 | 0.1701 ± 0.0109 |
| jpeg_noise/L1 | 0.2911 ± 0.1209 | 0.1430 ± 0.0104 |
| jpeg_noise/L2 | 0.3300 ± 0.1629 | 0.1168 ± 0.0056 |
| jpeg_noise/L3 | 0.4509 ± 0.1922 | 0.0693 ± 0.0058 |
| stain_shift/L1 | 0.5036 ± 0.0290 | 0.2003 ± 0.0104 |
| stain_shift/L2 | 0.3681 ± 0.0584 | 0.1817 ± 0.0110 |
| stain_shift/L3 | 0.3125 ± 0.0405 | 0.1603 ± 0.0124 |

**Split conformal coverage under shift**

| Condition | Coverage | Width |
|---|---|---|
| defocus_blur/L1/alpha_0.1 | 0.8956 ± 0.0064 | 1.1386 ± 0.1978 |
| defocus_blur/L1/alpha_0.2 | 0.7951 ± 0.0059 | 0.6436 ± 0.1108 |
| defocus_blur/L2/alpha_0.1 | 0.9010 ± 0.0089 | 1.1412 ± 0.2182 |
| defocus_blur/L2/alpha_0.2 | 0.8062 ± 0.0123 | 0.6451 ± 0.1226 |
| defocus_blur/L3/alpha_0.1 | 0.9039 ± 0.0209 | 1.1381 ± 0.3069 |
| defocus_blur/L3/alpha_0.2 | 0.8144 ± 0.0396 | 0.6434 ± 0.1734 |
| jpeg_noise/L1/alpha_0.1 | 0.8234 ± 0.0691 | 1.0578 ± 0.2808 |
| jpeg_noise/L1/alpha_0.2 | 0.6880 ± 0.1075 | 0.5980 ± 0.1586 |
| jpeg_noise/L2/alpha_0.1 | 0.8098 ± 0.0725 | 1.0921 ± 0.3170 |
| jpeg_noise/L2/alpha_0.2 | 0.6856 ± 0.1099 | 0.6175 ± 0.1794 |
| jpeg_noise/L3/alpha_0.1 | 0.8250 ± 0.0437 | 1.1689 ± 0.3328 |
| jpeg_noise/L3/alpha_0.2 | 0.7311 ± 0.0744 | 0.6609 ± 0.1884 |
| stain_shift/L1/alpha_0.1 | 0.8930 ± 0.0061 | 1.1379 ± 0.1755 |
| stain_shift/L1/alpha_0.2 | 0.7932 ± 0.0075 | 0.6432 ± 0.0982 |
| stain_shift/L2/alpha_0.1 | 0.8734 ± 0.0098 | 1.0624 ± 0.1583 |
| stain_shift/L2/alpha_0.2 | 0.7639 ± 0.0212 | 0.6005 ± 0.0883 |
| stain_shift/L3/alpha_0.1 | 0.8599 ± 0.0130 | 1.0333 ± 0.1658 |
| stain_shift/L3/alpha_0.2 | 0.7436 ± 0.0278 | 0.5841 ± 0.0928 |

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

#### OOD L1–L3 (`DONE`)

**Single-branch aleatoric σ²** — AUROC / PCC (mean±sd over folds)

| Condition | AUROC | PCC |
|---|---|---|
| defocus_blur/L1 | 0.4976 ± 0.0044 | 0.1986 ± 0.0203 |
| defocus_blur/L2 | 0.4663 ± 0.0324 | 0.1814 ± 0.0290 |
| defocus_blur/L3 | 0.4043 ± 0.0574 | 0.1557 ± 0.0328 |
| jpeg_noise/L1 | 0.6034 ± 0.0803 | 0.1911 ± 0.0104 |
| jpeg_noise/L2 | 0.5997 ± 0.0651 | 0.1565 ± 0.0132 |
| jpeg_noise/L3 | 0.6170 ± 0.1237 | 0.1092 ± 0.0174 |
| stain_shift/L1 | 0.4886 ± 0.0148 | 0.2017 ± 0.0108 |
| stain_shift/L2 | 0.4709 ± 0.0613 | 0.1606 ± 0.0095 |
| stain_shift/L3 | 0.5214 ± 0.1327 | 0.1231 ± 0.0129 |

**Mix variance (correct)** — AUROC / PCC (mean±sd over folds)

| Condition | AUROC | PCC |
|---|---|---|
| defocus_blur/L1 | 0.4977 ± 0.0044 | 0.2024 ± 0.0197 |
| defocus_blur/L2 | 0.4657 ± 0.0328 | 0.1854 ± 0.0281 |
| defocus_blur/L3 | 0.4001 ± 0.0617 | 0.1593 ± 0.0327 |
| jpeg_noise/L1 | 0.6156 ± 0.0905 | 0.1948 ± 0.0108 |
| jpeg_noise/L2 | 0.6159 ± 0.0803 | 0.1636 ± 0.0114 |
| jpeg_noise/L3 | 0.6362 ± 0.1440 | 0.1175 ± 0.0166 |
| stain_shift/L1 | 0.4906 ± 0.0165 | 0.2053 ± 0.0114 |
| stain_shift/L2 | 0.4788 ± 0.0681 | 0.1636 ± 0.0107 |
| stain_shift/L3 | 0.5297 ± 0.1355 | 0.1283 ± 0.0138 |

**Mix variance (wrong/naive)** — AUROC / PCC (mean±sd over folds)

| Condition | AUROC | PCC |
|---|---|---|
| defocus_blur/L1 | 0.4977 ± 0.0044 | 0.2024 ± 0.0197 |
| defocus_blur/L2 | 0.4658 ± 0.0327 | 0.1854 ± 0.0281 |
| defocus_blur/L3 | 0.4005 ± 0.0613 | 0.1593 ± 0.0327 |
| jpeg_noise/L1 | 0.6152 ± 0.0905 | 0.1948 ± 0.0108 |
| jpeg_noise/L2 | 0.6135 ± 0.0791 | 0.1636 ± 0.0114 |
| jpeg_noise/L3 | 0.6309 ± 0.1417 | 0.1175 ± 0.0166 |
| stain_shift/L1 | 0.4906 ± 0.0166 | 0.2053 ± 0.0114 |
| stain_shift/L2 | 0.4777 ± 0.0678 | 0.1636 ± 0.0107 |
| stain_shift/L3 | 0.5266 ± 0.1340 | 0.1283 ± 0.0138 |

**Branch disagreement (μ1−μ2)²** — AUROC / PCC (mean±sd over folds)

| Condition | AUROC | PCC |
|---|---|---|
| defocus_blur/L1 | 0.4996 ± 0.0016 | 0.2024 ± 0.0197 |
| defocus_blur/L2 | 0.4731 ± 0.0190 | 0.1854 ± 0.0281 |
| defocus_blur/L3 | 0.4279 ± 0.0906 | 0.1593 ± 0.0327 |
| jpeg_noise/L1 | 0.6333 ± 0.0385 | 0.1948 ± 0.0108 |
| jpeg_noise/L2 | 0.7790 ± 0.0296 | 0.1636 ± 0.0114 |
| jpeg_noise/L3 | 0.8841 ± 0.0097 | 0.1175 ± 0.0166 |
| stain_shift/L1 | 0.5104 ± 0.0212 | 0.2053 ± 0.0114 |
| stain_shift/L2 | 0.6012 ± 0.0178 | 0.1636 ± 0.0107 |
| stain_shift/L3 | 0.6937 ± 0.0548 | 0.1283 ± 0.0138 |

**Deep-ensemble epistemic** — AUROC / PCC (mean±sd over folds)

| Condition | AUROC | PCC |
|---|---|---|
| defocus_blur/L1 | 0.4992 ± 0.0019 | 0.2027 ± 0.0203 |
| defocus_blur/L2 | 0.4695 ± 0.0197 | 0.1857 ± 0.0289 |
| defocus_blur/L3 | 0.4288 ± 0.0959 | 0.1605 ± 0.0332 |
| jpeg_noise/L1 | 0.6452 ± 0.0384 | 0.1959 ± 0.0106 |
| jpeg_noise/L2 | 0.7944 ± 0.0488 | 0.1638 ± 0.0129 |
| jpeg_noise/L3 | 0.9120 ± 0.0339 | 0.1193 ± 0.0185 |
| stain_shift/L1 | 0.5144 ± 0.0193 | 0.2057 ± 0.0112 |
| stain_shift/L2 | 0.6123 ± 0.0213 | 0.1659 ± 0.0099 |
| stain_shift/L3 | 0.7155 ± 0.0609 | 0.1298 ± 0.0136 |

**Deep-ensemble total** — AUROC / PCC (mean±sd over folds)

| Condition | AUROC | PCC |
|---|---|---|
| defocus_blur/L1 | 0.4974 ± 0.0046 | 0.2027 ± 0.0203 |
| defocus_blur/L2 | 0.4647 ± 0.0339 | 0.1857 ± 0.0289 |
| defocus_blur/L3 | 0.4006 ± 0.0612 | 0.1605 ± 0.0332 |
| jpeg_noise/L1 | 0.6094 ± 0.0854 | 0.1959 ± 0.0106 |
| jpeg_noise/L2 | 0.6109 ± 0.0724 | 0.1638 ± 0.0129 |
| jpeg_noise/L3 | 0.6364 ± 0.1358 | 0.1193 ± 0.0185 |
| stain_shift/L1 | 0.4887 ± 0.0149 | 0.2057 ± 0.0112 |
| stain_shift/L2 | 0.4734 ± 0.0636 | 0.1659 ± 0.0099 |
| stain_shift/L3 | 0.5291 ± 0.1391 | 0.1298 ± 0.0136 |

**Split conformal coverage under shift**

| Condition | Coverage | Width |
|---|---|---|
| defocus_blur/L1/alpha_0.1 | 0.8972 ± 0.0056 | 1.3172 ± 0.2046 |
| defocus_blur/L1/alpha_0.2 | 0.7966 ± 0.0083 | 0.7510 ± 0.1117 |
| defocus_blur/L2/alpha_0.1 | 0.9060 ± 0.0087 | 1.2893 ± 0.1826 |
| defocus_blur/L2/alpha_0.2 | 0.8176 ± 0.0136 | 0.7351 ± 0.0979 |
| defocus_blur/L3/alpha_0.1 | 0.9159 ± 0.0140 | 1.2371 ± 0.1708 |
| defocus_blur/L3/alpha_0.2 | 0.8444 ± 0.0245 | 0.7054 ± 0.0928 |
| jpeg_noise/L1/alpha_0.1 | 0.8776 ± 0.0071 | 1.4830 ± 0.3173 |
| jpeg_noise/L1/alpha_0.2 | 0.7482 ± 0.0059 | 0.8458 ± 0.1795 |
| jpeg_noise/L2/alpha_0.1 | 0.8562 ± 0.0062 | 1.4677 ± 0.2943 |
| jpeg_noise/L2/alpha_0.2 | 0.7087 ± 0.0083 | 0.8370 ± 0.1653 |
| jpeg_noise/L3/alpha_0.1 | 0.8450 ± 0.0062 | 1.4349 ± 0.3044 |
| jpeg_noise/L3/alpha_0.2 | 0.6985 ± 0.0140 | 0.8177 ± 0.1665 |
| stain_shift/L1/alpha_0.1 | 0.8923 ± 0.0065 | 1.3002 ± 0.2134 |
| stain_shift/L1/alpha_0.2 | 0.7862 ± 0.0087 | 0.7413 ± 0.1168 |
| stain_shift/L2/alpha_0.1 | 0.8862 ± 0.0061 | 1.2703 ± 0.2438 |
| stain_shift/L2/alpha_0.2 | 0.7788 ± 0.0094 | 0.7244 ± 0.1362 |
| stain_shift/L3/alpha_0.1 | 0.8853 ± 0.0084 | 1.3008 ± 0.2965 |
| stain_shift/L3/alpha_0.2 | 0.7859 ± 0.0176 | 0.7418 ± 0.1678 |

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

## Block v9 — Reconciled panels (post-OOD)

- Generated (UTC): `2026-12-09T13:34:17.638628+00:00`
- No retrain; used frozen AMLC val/test `.npz` only.
- Shared metric suite: `nll_with_const` (+½log2π), `nll_no_const`, PCC, Spearman, MSE, MAE, ENCE (15 eq-freq bins).

### A — Single-seed / homogeneous ensembles

#### `convnext_tiny` — 9 seed-folds mean±sd

| Metric | mean ± sd |
|---|---|
| nll_with_const | 3.0054 ± 0.4363 |
| nll_no_const | 2.0865 ± 0.4363 |
| PCC | 0.1991 ± 0.0176 |
| Spearman | 0.1682 ± 0.0101 |
| MSE | 4.1139 ± 0.8073 |
| MAE | 0.5827 ± 0.0214 |
| ENCE | 0.5258 ± 0.0325 |

**Ensemble 2 seeds (42+43)**

| Metric | naive ¼(σ₁²+σ₂²) | mix (1/S)∑σ²+Var(μ) |
|---|---|---|
| nll_with_const | 4.7716 ± 0.8682 | 2.8729 ± 0.4348 |
| nll_no_const | 3.8526 ± 0.8682 | 1.9540 ± 0.4348 |
| PCC | 0.2029 ± 0.0197 | 0.2029 ± 0.0197 |
| ENCE | 0.2064 ± 0.0211 | 0.5331 ± 0.0355 |

**Ensemble 3 seeds (42+43+44)**

| Metric | naive | mix |
|---|---|---|
| nll_with_const | 6.5806 ± 1.2111 | 2.8067 ± 0.4081 |
| nll_no_const | 5.6617 ± 1.2111 | 1.8878 ± 0.4081 |
| PCC | 0.2032 ± 0.0202 | 0.2032 ± 0.0202 |
| ENCE | 0.1486 ± 0.0125 | 0.5374 ± 0.0382 |

#### `midnight12k` — 9 seed-folds mean±sd

| Metric | mean ± sd |
|---|---|
| nll_with_const | 1.4640 ± 0.1735 |
| nll_no_const | 0.5451 ± 0.1735 |
| PCC | 0.2037 ± 0.0098 |
| Spearman | 0.1682 ± 0.0058 |
| MSE | 1.5966 ± 0.3969 |
| MAE | 0.3799 ± 0.0262 |
| ENCE | 0.5121 ± 0.0109 |

**Ensemble 2 seeds (42+43)**

| Metric | naive ¼(σ₁²+σ₂²) | mix (1/S)∑σ²+Var(μ) |
|---|---|---|
| nll_with_const | 1.9979 ± 0.3350 | 1.4587 ± 0.1988 |
| nll_no_const | 1.0789 ± 0.3350 | 0.5398 ± 0.1988 |
| PCC | 0.2050 ± 0.0114 | 0.2050 ± 0.0114 |
| ENCE | 0.2523 ± 0.0029 | 0.5145 ± 0.0133 |

**Ensemble 3 seeds (42+43+44)**

| Metric | naive | mix |
|---|---|---|
| nll_with_const | 2.6777 ± 0.4681 | 1.4585 ± 0.1982 |
| nll_no_const | 1.7588 ± 0.4681 | 0.5395 ± 0.1982 |
| PCC | 0.2052 ± 0.0114 | 0.2052 ± 0.0114 |
| ENCE | 0.1367 ± 0.0061 | 0.5147 ± 0.0129 |

### B — Fuse 50/50 CNN+FM (convnext + midnight)

**Seed 42 — naive vs mix**

| Metric | naive | mix |
|---|---|---|
| nll_with_const | 3.7924 ± 0.3652 | 2.3834 ± 0.1945 |
| nll_no_const | 2.8734 ± 0.3652 | 1.4644 ± 0.1945 |
| ENCE | 0.1760 ± 0.0123 | 0.4804 ± 0.0277 |
| PCC | 0.2120 ± 0.0154 | 0.2120 ± 0.0154 |

**Split conformal on σ_mix (seed 42)**

- α=0.1: coverage 0.8966 ± 0.0066, width 1.2513 ± 0.2029
  - by patient: UC1 0.8897, UC6 0.9030, UC7 0.8972
  - gene cov median 0.9528 ± 0.0028, IQR 0.1132 ± 0.0080, frac±5% 0.2732 ± 0.0160

- α=0.2: coverage 0.7960 ± 0.0071, width 0.7149 ± 0.1188
  - by patient: UC1 0.7884, UC6 0.7970, UC7 0.8026
  - gene cov median 0.8790 ± 0.0079, IQR 0.2513 ± 0.0085, frac±5% 0.1341 ± 0.0066

### C — SNR_g baselines (seed 42, mean±sd over folds)

#### `midnight12k`

| Method | 100% | 80% | 60% | 40% | 20% | 10% |
|---|---|---|---|---|---|---|
| SNR_g | 0.2036 ± 0.0112 | 0.2405 ± 0.0132 | 0.2789 ± 0.0135 | 0.3292 ± 0.0134 | 0.4123 ± 0.0136 | 0.4892 ± 0.0179 |
| Var(mu_hat) | 0.2036 ± 0.0112 | 0.2383 ± 0.0127 | 0.2745 ± 0.0127 | 0.3212 ± 0.0095 | 0.4023 ± 0.0195 | 0.4707 ± 0.0278 |
| Val_PCC | 0.2036 ± 0.0112 | 0.2420 ± 0.0124 | 0.2855 ± 0.0131 | 0.3420 ± 0.0144 | 0.4256 ± 0.0142 | 0.4975 ± 0.0146 |
| Mean_y_train | 0.2036 ± 0.0112 | 0.2348 ± 0.0140 | 0.2578 ± 0.0217 | 0.2840 ± 0.0313 | 0.3112 ± 0.0379 | 0.3475 ± 0.0514 |
| Detect_rate_train | 0.2036 ± 0.0112 | 0.2346 ± 0.0142 | 0.2552 ± 0.0224 | 0.2810 ± 0.0306 | 0.3030 ± 0.0346 | 0.3319 ± 0.0321 |
| Var(y_train) | 0.2036 ± 0.0112 | 0.2354 ± 0.0140 | 0.2597 ± 0.0221 | 0.2884 ± 0.0289 | 0.3283 ± 0.0341 | 0.3712 ± 0.0442 |
| Random | 0.2036 ± 0.0112 | 0.2042 ± 0.0113 | 0.2022 ± 0.0113 | 0.2044 ± 0.0117 | 0.2006 ± 0.0144 | 0.1955 ± 0.0146 |
| Oracle | 0.2036 ± 0.0112 | 0.2456 ± 0.0133 | 0.2943 ± 0.0143 | 0.3559 ± 0.0147 | 0.4507 ± 0.0141 | 0.5324 ± 0.0137 |

#### `convnext_tiny`

| Method | 100% | 80% | 60% | 40% | 20% | 10% |
|---|---|---|---|---|---|---|
| SNR_g | 0.1991 ± 0.0201 | 0.2339 ± 0.0226 | 0.2717 ± 0.0257 | 0.3185 ± 0.0248 | 0.3889 ± 0.0200 | 0.4594 ± 0.0264 |
| Var(mu_hat) | 0.1991 ± 0.0201 | 0.2200 ± 0.0171 | 0.2462 ± 0.0128 | 0.2769 ± 0.0102 | 0.3199 ± 0.0101 | 0.3421 ± 0.0322 |
| Val_PCC | 0.1991 ± 0.0201 | 0.2363 ± 0.0222 | 0.2775 ± 0.0228 | 0.3306 ± 0.0205 | 0.4081 ± 0.0161 | 0.4673 ± 0.0225 |
| Mean_y_train | 0.1991 ± 0.0201 | 0.2296 ± 0.0240 | 0.2532 ± 0.0329 | 0.2807 ± 0.0414 | 0.3095 ± 0.0493 | 0.3454 ± 0.0626 |
| Detect_rate_train | 0.1991 ± 0.0201 | 0.2295 ± 0.0242 | 0.2510 ± 0.0332 | 0.2774 ± 0.0410 | 0.3022 ± 0.0443 | 0.3293 ± 0.0442 |
| Var(y_train) | 0.1991 ± 0.0201 | 0.2301 ± 0.0242 | 0.2550 ± 0.0329 | 0.2843 ± 0.0393 | 0.3251 ± 0.0455 | 0.3699 ± 0.0547 |
| Random | 0.1991 ± 0.0201 | 0.1997 ± 0.0203 | 0.1978 ± 0.0206 | 0.1999 ± 0.0215 | 0.1962 ± 0.0236 | 0.1915 ± 0.0229 |
| Oracle | 0.1991 ± 0.0201 | 0.2397 ± 0.0241 | 0.2862 ± 0.0271 | 0.3444 ± 0.0269 | 0.4316 ± 0.0252 | 0.5057 ± 0.0257 |

#### `fuse_50_50`

| Method | 100% | 80% | 60% | 40% | 20% | 10% |
|---|---|---|---|---|---|---|
| SNR_g | 0.2120 ± 0.0154 | 0.2497 ± 0.0177 | 0.2891 ± 0.0189 | 0.3402 ± 0.0165 | 0.4221 ± 0.0110 | 0.4957 ± 0.0128 |
| Var(mu_hat) | 0.2120 ± 0.0154 | 0.2381 ± 0.0129 | 0.2735 ± 0.0126 | 0.3170 ± 0.0109 | 0.3811 ± 0.0146 | 0.4522 ± 0.0202 |
| Val_PCC | 0.2120 ± 0.0154 | 0.2518 ± 0.0164 | 0.2959 ± 0.0171 | 0.3524 ± 0.0140 | 0.4351 ± 0.0102 | 0.4965 ± 0.0144 |
| Mean_y_train | 0.2120 ± 0.0154 | 0.2444 ± 0.0186 | 0.2684 ± 0.0272 | 0.2956 ± 0.0365 | 0.3239 ± 0.0439 | 0.3603 ± 0.0573 |
| Detect_rate_train | 0.2120 ± 0.0154 | 0.2443 ± 0.0188 | 0.2659 ± 0.0278 | 0.2923 ± 0.0358 | 0.3156 ± 0.0398 | 0.3442 ± 0.0385 |
| Var(y_train) | 0.2120 ± 0.0154 | 0.2451 ± 0.0187 | 0.2703 ± 0.0275 | 0.2998 ± 0.0342 | 0.3409 ± 0.0395 | 0.3850 ± 0.0491 |
| Random | 0.2120 ± 0.0154 | 0.2127 ± 0.0156 | 0.2107 ± 0.0158 | 0.2130 ± 0.0165 | 0.2089 ± 0.0192 | 0.2035 ± 0.0190 |
| Oracle | 0.2120 ± 0.0154 | 0.2553 ± 0.0184 | 0.3047 ± 0.0201 | 0.3664 ± 0.0192 | 0.4594 ± 0.0155 | 0.5378 ± 0.0114 |

## Artifacts (v9)

- `/workspace/mosaic2_v7/metrics/block1_v9_reconciled.json`
- Bundle zip updated with v9 JSON

