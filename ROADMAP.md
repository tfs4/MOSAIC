# MOSAIC v2 roadmap

`main` is the development line. The published experiment is frozen at tag
**`v1.1.0`** / branch **`paper/v1`**. Read [`paper/README.md`](paper/README.md)
before changing training code.

## Goal

Improve the **Phase A expression matrix** (histology → 460 genes). Phase B
stays a read-out of that matrix: if the genes get better, lineage accuracy
should follow without changing the classifier much.

Paper ceiling on the same split: MLP on **measured** Xenium reaches 94.7 %
accuracy; MOSAIC on predicted expression reaches 63.4 %. The gap is almost
entirely Phase A.

## Baseline that every v2 run must beat

Same split, same cells (reuse `--indices_dir results/mosaic_k6_seed42` when
the seed is 42):

| Metric | Paper (v1.1.0) |
|---|---|
| Test PCC | 0.222 |
| Spearman | 0.174 |
| Accuracy | 0.634 |
| Macro F1 | 0.544 |

Write new runs under `results/v2/<date>_<name>/`.

## Priority 1 — better visual features (the investment)

The paper encoder is ConvNeXt-Tiny pretrained on ImageNet. That is a natural
image backbone, not a histology one, and it is trained from a 128×128 crop.
Most of the remaining error is likely in this representation.

Work in this order:

1. **Pathology foundation encoder, frozen then fine-tuned**
   Swap ConvNeXt-Tiny for a model trained on H&E (UNI, UNI2, Virchow, CONCH,
   Phikon, H-optimus). First freeze the encoder and train only GAP/GeM,
   attention and the gene head; then unfreeze the last blocks. Same patches,
   same split. This is the cheapest test of “better features, same pipeline”.

2. **Multi-scale / larger context per cell**
   Keep the nucleus-centred 128×128 patch and add a second crop (e.g. 256×256
   or 512×512 at the same centre, or a downsampled neighbourhood tile).
   Concatenate or gate the two embeddings. Morphology that predicts TAGLN /
   EPCAM may live at a different scale from immune markers.

3. **Stain- and scanner-robust pretraining on our slides**
   Short contrastive or masked-image run on UC6 patches only (never UC1) so
   the encoder sees this stain and this panel before the gene head.

4. **Pooling and tokenisation**
   Replace GAP‖GeM with a small set of learned queries over the ConvNeXt /
   ViT feature map (token pooling). The gene head then sees spatial structure
   inside the patch, not one vector.

5. **Gene-aware head, not a denser encoder**
   Shared backbone, per-gene residual (already present) plus a light
   gene-gene graph or a marker-conditioned adapter. Use the USP marker table
   as structure, not only as a ×2 MSE weight.

Do **not** start by adding K = 8 or a new attention formula. The K ablation
already showed that neighbourhood helps, and seed noise is small; the
representation of each patch is the bottleneck.

## Priority 2 — keep the evaluation honest

- Always report PCC, Spearman, MAE, RMSE, accuracy, macro F1 on the **same
  UC1 10 % cells** as seed 42.
- Run seeds 0 and 20 only after a variant beats the baseline on seed 42.
- Do not tune on UC1.
- Lymphatic endothelial cells (n = 161) remain a known failure mode; do not
  chase that class until overall PCC moves.

## Priority 3 — later (data, not the encoder)

HEST-1k colon Xenium is wired as an **external Phase A test** and as a source
of extra H&E nuclei for encoder pretraining. It is not extra 460-gene
supervision. Cloud run: [`cloud/v2_hest/README.md`](cloud/v2_hest/README.md).

- Download TENX114 (healthy) and TENX111 (CRC); optional TENX139 / TENX147.
- Reconstruct nucleus-centred 128 px patches (not the ready-made 224 px spots).
- Score the paper checkpoint on the gene intersection. Do not run Phase B
  without a new label transfer.
- Exclude TENX127 (mouse). Count TENX147/148/149 as one donor.

Only after a feature-extraction variant is clearly better on the frozen UC1
split:

- Rotate which patient is held out (script already exists:
  `scripts/run_slide_rotation.py`).
- Physical coordinates (µm) if microns-per-pixel can be recovered for AMLC.
- Orthogonal labels (pathologist / IHC) for a subset of cells — depends on
  collaborators, not on this repo.

## Working rule

One idea, one folder, one `run_config.json`. If it does not beat 0.222 PCC
or 0.634 accuracy on the frozen split, it does not replace the paper model.
