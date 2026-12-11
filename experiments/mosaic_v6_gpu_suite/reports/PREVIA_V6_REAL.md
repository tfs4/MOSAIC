# Prévia — MOSAIC-2 v6 real (GPU suite)

**Snapshot:** 2026-12-07 ~21:42 UTC  
**Host:** Vast A100-SXM4-40GB (`root@38.49.42.120:54237`)  
**Suite:** `/workspace/mosaic2_v6/experiments/mosaic_v6_gpu_suite`  
**Orquestrador:** `run_v6_real.py` (tmux `v6real`, RELAUNCH7)  
**Regra:** anti-legacy / anti-proxy — treinos e inferências reais; splits/blocked items documentados sem claim falso.

---

## Status geral

| Estágio | Status | Notas |
|---|---|---|
| Etapa 0 — inventário + auditorias | **done** | HEST 0.3866 forense; dados AMLC/HEST/Visium/TCGA |
| Phase1 — AMLC A8 LOPO | **done** | UC1/UC6/UC7, split explícito **1/1/1** (não 2/1/1) |
| Phase2 — HEST Midnight gauss σ=2 | **done** | seeds 42/43/44, 2 patient folds |
| Phase3 — Visium HD P1/P2/P5 | **done** | step3 embeds + step4 3-fold |
| Phase4 — TCGA-COAD streaming | **em andamento** | ~3/179 npz; slide grande atual |
| verify + pack | **pending** | após Phase4 |

**ETA Phase4 (restante):** ~5–10 dias (faixa ~4–14 d), dominada por SVS grandes.

---

## Blocked / não claimados

Documentados em `state/status_real.json` e `PHASE1_SPLIT_NOTE.json`:

- **UC9** inflamed com 9 lineages oficiais — `BLOCKED_MISSING_DATA` (CSV GDrive desalinhado / patches Unlabeled removidos).
- **UC1_NI / UC6_NI** labeled patches — bloqueados (zarr incompleto ou CSV desalinhado).
- **Phase1 4-fold 2/1/1** — bloqueado; rodado apenas **3-fold 1/1/1** com nota explícita. **Proibido claimar 2/1/1.**

---

## Phase1 — AMLC (A8, Midnight embeds)

- **Slides:** UC1, UC6, UC7  
- **Genes:** 460  
- **Protocolo:** LOPO 3-fold × seeds 42/43/44  
- **Métrica reportada nos folds:** `best_val_pcc`  
- **Agregado (9 folds):** **0.229 ± 0.015**

| Seed | Fold | Train → Val / Test | best_val_pcc | ~tempo |
|---:|---:|---|---:|---:|
| 42 | 0 | UC7 → UC6 / UC1 | 0.248 | ~3.1 h |
| 42 | 1 | UC1 → UC7 / UC6 | 0.214 | ~2.9 h |
| 42 | 2 | UC6 → UC1 / UC7 | 0.227 | ~3.0 h |
| 43 | 0 | … | 0.248 | ~3.0 h |
| 43 | 1 | … | 0.213 | ~2.9 h |
| 43 | 2 | … | 0.227 | ~3.0 h |
| 44 | 0 | … | 0.247 | ~3.0 h |
| 44 | 1 | … | 0.213 | ~2.9 h |
| 44 | 2 | … | 0.227 | ~3.0 h |

**Artefatos:** `checkpoints/amlc_real/a8/seed{42,43,44}/fold*/` (`a8_model.pt`, `a8_metrics.json`, `DONE.json`)  
**Embeds:** `embeddings/amlc/midnight12k/{UC1,UC6,UC7}.npy`

---

## Phase2 — HEST-Bench Task5 COAD (gauss σ=2)

- **Backbone:** Midnight-12k frozen, pooling **gauss(σ=2.0)**, no-CLS, embed 1536  
- **Métrica:** mean per-gene Pearson nos 50 HVGs oficiais (**test**, não val)  
- **Protocolo:** 2 patient folds × seeds 42/43/44  
- **Resultado agregado (média das seeds):** **0.372 ± 0.001**

| Seed | pearson_mean ± std | fold0 test | fold1 test |
|---:|---:|---:|---:|
| 42 | 0.3705 ± 0.0186 | 0.3892 | 0.3519 |
| 43 | 0.3715 ± 0.0140 | 0.3854 | 0.3575 |
| 44 | 0.3728 ± 0.0205 | 0.3933 | 0.3523 |

Folds: `TENX111` ↔ `{TENX147, TENX148, TENX149}`.

**Auditoria prévia (legado 0.3866):** `reports/AUDIT_HEST_0387.md` — confirmou test PCC, sem leak óbvio de z-score no teste; run v6 real usa pipeline gauss sob `results/v2/…`.

**Artefatos:** `checkpoints/hest_real/seed{42,43,44}/results_kfold.json` + ckpts em `results/v2/mosaic_v6_real_hest_gauss/`.

---

## Phase3 — Visium HD CRC (P1 / P2 / P5)

- **Step3:** embeds Midnight + Second FM (`owkin/phikon-v2`, dim 1024); ~1 h/slide; bins ~105k–110k  
- **Step4:** 3-fold LOPO — Fold0 P2+P5→P1; Fold1 P1+P5→P2; Fold2 P1+P2→P5  
- **HVG intersection:** 815 genes  
- **Anti-touch v4:** treino real em `checkpoints/visium_real` (não sobrescreve v4.2c)

| Config | PCC mean ± std (3 folds) |
|---|---:|
| Ridge_Midnight | 0.340 ± 0.043 |
| Ridge_SecondFM | 0.305 ± 0.038 |
| MLP_Midnight_noKNN | 0.349 ± 0.044 |
| Midnight_M4b | 0.349 ± 0.044 |
| SecondFM_M4b | 0.324 ± 0.042 |
| A8_M4_pure_bnll | 0.332 ± 0.040 |
| **Fuse_50_50** | **0.352 ± 0.044** |
| Fuse_PW_cal_scalar | 0.351 ± 0.044 |
| Fuse_50_50_A8_SecondFM | 0.342 ± 0.044 |

**Artefatos:** `checkpoints/visium_real/DONE.json`, `metrics/step4_visiumhd_3fold_summary.json`, ckpts `v42c_visiumhd_3fold/*.pt`.

---

## Phase4 — TCGA-COAD streaming (em andamento)

- **Entrada:** manifest unbiased COAD (~458 rows no JSON de inventário; fila de infer **new_to_infer=179** no RELAUNCH7)  
- **Método:** download GDC SVS → Midnight infer streaming → npz em `checkpoints/tcga_real/cache/patient_outputs/TCGA-COAD/`  
- **Reuse v4.3:** `reused_v43=0`  
- **Skip fixo:** `6baf61b6-…` (hang prévio)  
- **Hardening:** timeouts GDC / SIGALRM ~900 s/slide; soft-continue no orquestrador  
- **Pré-existente (diagnóstico READ legado, não é o run streaming):** Fuse mean_r ≈ 0.0006 (n=807 genes); gate `false` até streaming + agregação final

### Progresso RELAUNCH7 (desde 2026-12-07 12:54 UTC)

| Case ID | Resultado | Tiles | Tempo |
|---|---|---:|---:|
| `c59d90a6-…` | **OK** | 721 | 677 s (~11 min) |
| `b76d1de7-…` | SKIP rede → retry → **OK** | 3999 | 11958 s (~3,3 h) |
| `c1e141af-…` | SKIP rede ×2 (abandonado) | — | — |
| `565e2726-…` | **em inferência** (SVS ~155 MB desde ~16:25 UTC) | — | >5 h wall no snapshot |

**npz concluídos:** 3 (`6e9e0c2f`, `c59d90a6`, `b76d1de7`)  
**Restam:** ~176 slides  
**Disco /workspace:** ~20 GB livres (85% usado)  
**Processo:** `train_phase4_tcga_real.py` ativo (~9 h de wall no RELAUNCH7)

---

## Incidentes e correções (resumo)

1. Phase2: assert/probe embed 3072 → pipeline gauss 1536 sob `results/v2/`.  
2. Phase3: scaffold Visium, deps (`pyarrow`, `tifffile`), prep disk-safe por sample.  
3. Phase4: `skimage` ausente → install + restart; hangs GDC → timeouts + `skip_case_ids` + RELAUNCH7.  
4. Slides muito grandes (milhares de tiles) alongam a fila (ex.: 3999 tiles ≈ 3,3 h).

---

## Próximos passos

1. Terminar streaming Phase4 (todos os SVS viáveis → npz).  
2. Agregar métricas TCGA / gates em `phase4_tcga_summary.json`.  
3. `verify_v6_real` + pack + download local com sha256.  
4. Não claimar UC9 / 2/1/1 / NI sem dados autenticados.

---

## Ponteiros de artefatos

| Item | Caminho (remoto) |
|---|---|
| Status estágios | `state/status_real.json` |
| Phase1 summary | `checkpoints/amlc_real/summary.json` |
| Phase2 kfold | `checkpoints/hest_real/seed*/results_kfold.json` |
| Phase3 DONE | `checkpoints/visium_real/DONE.json` |
| Phase4 outputs | `checkpoints/tcga_real/cache/patient_outputs/TCGA-COAD/` |
| Log orquestrador | `logs/run_v6_real.log` |
| Audit HEST | `reports/AUDIT_HEST_0387.md` |
| Split note Phase1 | `checkpoints/amlc_real/PHASE1_SPLIT_NOTE.json` |

*Prévia gerada a partir dos JSONs/logs no Vast no timestamp acima; números de Phase4 mudam conforme o streaming avança.*
