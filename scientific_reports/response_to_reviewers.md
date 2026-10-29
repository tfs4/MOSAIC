# Point-by-point response to the Editor and Reviewers

**Manuscript:** MOSAIC (Morphology-Oriented Spatial Attention for Inferring Cell Expression)
**Former title:** MOSAIC: single-cell expression from H&E histology
**Submission ID:** 296576d6-46b5-4128-b5f7-4500327bef62
**Journal:** Scientific Reports

Dear Dr Walther-Antonio, Ms Singh and Reviewers,

We thank the Editors and the three Reviewers for their careful reading of the manuscript and for comments that have led to a substantially more complete revision. In response, we (i) retrained the full pipeline under three random seeds; (ii) ran ablations over the neighbourhood size (K = 0, 4, 6) and the aggregation operator (attention versus mean pooling); (iii) added Spearman correlation, MAE and RMSE to the evaluation of Phase A; (iv) documented the cell-type annotation procedure in full, including integration parameters, clustering settings, cluster-to-lineage assignments, a UMAP of the clusters and the marker genes examined; (v) clarified how the lineage labels relate to the test slide; (vi) deposited the code in a DOI-assigning repository; and (vii) revised the title, the statement on lymphatic endothelial cells and the Discussion as requested.

All additional experiments were run on the same patient-disjoint protocol as the original submission. The primary numbers reported in the revised manuscript come from a re-run of the paper protocol on a single GPU with the released code; they differ marginally from the original submission (mean per-gene PCC 0.222 versus 0.205; Phase B accuracy 63.4% versus 60.0%) because the original runs were performed on different hardware before the code was frozen for release. We report the re-run values so that every number in the manuscript can be reproduced exactly from the deposited code and configuration files. The conclusions are unchanged.

Below, each comment is reproduced in italics, followed by our response and the location of the corresponding change. Line numbers refer to the revised manuscript with line numbering enabled.

---

## Editor comments

> *"Some items were found in need of revision by our reviewers. Please elaborate on the source of lineage labels vs evaluation. Provide all needed information to allow full reproducibility, including cell-type annotation procedure, integration parameters and lineage assignment criteria. Uncertainty estimates such as multi-seed evaluation and confidence intervals may be needed. Please address all comments made by our reviewers in your revision."*

**Response.** We have addressed each point.

- *Source of lineage labels versus evaluation.* Methods now contains a dedicated paragraph, "Label derivation and the test slide", which states explicitly that the Leiden clustering used all seven challenge samples, including the test slide UC1, and sets out why this does not leak information into the models evaluated: the annotation used measured Xenium expression only (no H&E, patch or coordinate), both phases were fitted on UC6 cells from a different patient, and the labels are fixed before training and used on UC1 solely for scoring. The residual limitation, namely that Phase B is scored against a transcriptomic clustering rather than an orthogonal histological reference, is stated in the same paragraph and in the Discussion. See also our response to Reviewer 2, Major comment 1.

- *Reproducibility of the annotation.* The subsection "Expression preprocessing and cell-type annotation" now reports quality-control thresholds, normalisation, scaling, the number of principal components, the integration method and batch covariate, the neighbourhood-graph size, the clustering algorithm and resolution, the number of clusters obtained, the mapping from clusters to lineages, and software versions. A UMAP of the 13 clusters coloured by lineage (Extended Data Fig. 2) and the ten most differentially expressed genes per lineage (Extended Data Table 10) have been added. See our response to Reviewer 2, Minor comment 2.

- *Uncertainty estimates.* We repeated the complete protocol with three random seeds (0, 20 and 42). Each seed redraws the stratified validation and test subsets and retrains both phases from scratch. The new subsection "Seed robustness" and its table report all Phase A and Phase B metrics per seed with mean and sample standard deviation. Because each seed re-samples the test cells, the seed-to-seed standard deviation incorporates the sampling variability that a bootstrap over cells would capture, in addition to variability from initialisation and training. We have not added bootstrap confidence intervals over cells within a fixed seed, and we state this explicitly in Results, Methods and the limitations paragraph of the Discussion. We consider the three-seed standard deviation the more informative estimate for this design, since the dominant source of uncertainty is between-section variation (see Reviewer 3, third comment), which no within-slide resampling can capture.

> *In-house editorial comment: "the title should have a clear, precise scientific meaning and should not contain a colon. Where possible, the title should be read as one concise sentence."*

**Response.** The title has been changed to "MOSAIC (Morphology-Oriented Spatial Attention for Inferring Cell Expression)". It contains no colon and states the method's purpose in a single phrase. The acronym is retained because it is used throughout the manuscript and in the code repository.

---

## Reviewer 1

> *"The manuscript is methodologically sound, appropriately cautious in its claims (noting the modest correlation of 0.205 and the proof-of-concept nature of the work), and now fully compliant with journal policies on data availability and ethics. The data and code availability statements are transparent, and the response to the editorial query has been properly handled. I recommend acceptance without further revision."*

**Response.** We thank the Reviewer for this assessment. We have preserved the cautious framing that the Reviewer noted: the Abstract and Discussion continue to describe the work as a proof-of-concept under conservative evaluation and do not claim clinical utility or generalisation beyond this dataset. The additional experiments requested by Reviewer 2 have not altered this position; the revised primary numbers (PCC 0.222, accuracy 63.4%) are within the range one would expect from re-running the same protocol and are presented as such, not as an improvement.

---

## Reviewer 2

> *"The manuscript presents MOSAIC, a two-stage framework for predicting a 460-gene expression panel from H&E images at single-cell resolution and subsequently assigning cell lineages from the predicted profiles. The patient/section-disjoint evaluation is a strength, and the authors appropriately acknowledge the relatively modest expression-prediction performance and current limitations. However, several methodological issues need to be addressed before the conclusions can be fully supported."*

We thank the Reviewer for the constructive assessment and for the specific requests, all of which we have addressed with new experiments or new text.

### Major comments

> **M1.** *"The Phase B lineage labels were derived from integrated transcriptomic profiles of all seven samples, including the test sample. This may introduce circularity when measured Xenium expression is subsequently used to predict these expression-derived labels. The authors should clarify this issue and, if possible, construct test labels independently."*

**Response.** We agree that this required explicit treatment. We have added a paragraph to Methods ("Label derivation and the test slide", subsection "Expression preprocessing and cell-type annotation") and two sentences to the limitations paragraph of the Discussion.

The paragraph acknowledges that UC1 cells were part of the population in which the nine lineage clusters were defined, and then distinguishes two questions. The first is whether test information reaches the models. It does not: (i) the annotation used measured Xenium expression only; no H&E image, patch or spatial coordinate entered the clustering, so the labels carry no information about the image-to-expression mapping that Phase A learns; (ii) UC6, UC7 and UC1 are sections from three different patients, and both phases were fitted on UC6 cells only, so no UC1 cell (patch, expression vector or label) was used to fit weights, normalisation statistics or early stopping; (iii) the labels are fixed before training and are used on UC1 solely to score predictions, as any reference annotation would be. Clustering all samples jointly is what defines the label vocabulary consistently across patients, which is a prerequisite for a nine-way classification to be scorable across slides.

The second question is whether the labels constitute an independent reference. They do not, and we state this as a limitation: Phase B accuracy should be read as agreement with a transcriptomic clustering, not with histological ground truth.

Regarding the construction of independent test labels: the challenge release provides no pathologist annotation, immunostaining or other orthogonal per-cell reference for UC1, and re-annotating UC1 in isolation from Xenium expression would produce labels from the same modality with a less stable vocabulary. We therefore could not construct independent test labels with the available data. We have added a paragraph to the Discussion (see Reviewer 3, third comment) specifying that future datasets for this task should include a subset of cells with pathologist annotation or immunostaining precisely so that Phase B can be scored against a histological reference.

> **M2.** *"The contribution of the spatial-neighbour attention module is not sufficiently demonstrated. Key ablations, such as target-cell only, mean aggregation of neighbours, and attention-based aggregation, should be provided."*

**Response.** We ran the three ablations requested, all with seed 42 and the same validation and test cells as the primary run, so that differences reflect the architecture alone. Results are in the new Results subsection "Neighbourhood-size ablation" and its table.

- *Target cell only (K = 0).* Test PCC 0.212, accuracy 0.605, macro F1 0.515.
- *Attention over K = 4 neighbours.* Test PCC 0.218, accuracy 0.628, macro F1 0.541.
- *Attention over K = 6 neighbours (primary).* Test PCC 0.222, accuracy 0.634, macro F1 0.544.
- *Mean pooling over K = 6 neighbours.* Accuracy 0.6226, compared with 0.6336 for attention.

Removing the neighbourhood lowers test PCC by 0.010 and accuracy by 0.029; replacing attention by unweighted mean pooling lowers accuracy by 0.011. Both effects exceed the seed-to-seed standard deviation of the primary configuration (0.0012 for PCC, 0.0057 for accuracy; see M3). We describe the mean-pooling result in neutral terms and note that attention was retained as the primary configuration. The Methods paragraph "Neighbourhood construction" and the "Implementation" paragraph have been updated accordingly.

> **M3.** *"The results are based on a single train/validation/test split and one random seed. Multi-seed experiments, repeated sampling, or additional held-out sections are needed to demonstrate robustness."*

**Response.** We repeated the full protocol (K = 6, attention, same slide assignment) with seeds 0 and 20 in addition to the original seed 42. Each seed redraws the stratified 20% UC7 validation and 10% UC1 test subsets and retrains Phase A and Phase B from scratch, so this constitutes both multi-seed evaluation and repeated sampling of the held-out cells. The new Results subsection "Seed robustness" and its table report validation PCC, test PCC, Spearman, MAE, RMSE, accuracy, macro F1 and weighted F1 for each seed, together with the mean and sample standard deviation.

Across the three seeds, test PCC is 0.2228 ± 0.0012, accuracy 0.6309 ± 0.0057 and macro F1 0.5456 ± 0.0026 (mean ± s.d., n = 3). The seed-42 run used for the primary results has the lowest test PCC of the three, so the primary numbers are not a favourable draw. The standard deviations are several times smaller than the effects measured in the ablation (M2), which supports the interpretation that the ablation differences reflect the architecture rather than run-to-run variation.

Additional held-out sections were not added. The challenge release contains three inflamed UC sections from distinct patients, all of which are already used (train, validation, test). Rotating the slide roles would reassign the same three patients rather than add new ones; we did not consider this an independent test and have instead discussed the need for more patients in the Discussion (see Reviewer 3, third comment).

> **M4.** *"Phase A is mainly evaluated using Pearson correlation. Additional metrics such as Spearman correlation and MAE/RMSE would provide a more comprehensive assessment of expression prediction accuracy."*

**Response.** We now report mean per-gene Spearman correlation, MAE and RMSE alongside PCC. On UC1 test cells the primary run gives mean per-gene PCC 0.222 (median 0.201), mean per-gene Spearman 0.174 (median 0.155), MAE 0.343 and RMSE 0.968, the latter two computed on per-gene z-scores, which is the Phase A training space. These values appear in Results ("Gene expression from histology"), in Extended Data Tables 1 and 2, and for all three seeds in the seed-robustness table. The Statistics subsection of Methods defines each metric. In Results we note that Spearman below Pearson is expected when a subset of genes drives the linear association, and that an RMSE near one standard deviation indicates that magnitude is only partly recovered; both observations are carried into the Discussion to support the proof-of-concept framing. The script that computes these metrics (`scripts/expression_metrics.py`) is part of the deposited code.

### Minor comments

> **m1.** *"Please clarify whether UC6, UC7, and UC1 correspond to completely independent patients or only different tissue sections."*

**Response.** UC6, UC7 and UC1 are sections from three different patients. We now state this explicitly in Results ("Study design and data": "Each of these three slides comes from a different patient, so the split is both slide-disjoint and patient-disjoint") and again in Methods ("Label derivation and the test slide"). The Abstract and Introduction refer to the split as patient-disjoint.

> **m2.** *"More details should be provided for the cell-type annotation procedure, including the integration method, Leiden resolution, marker genes, and criteria used for lineage assignment."*

**Response.** The subsection "Expression preprocessing and cell-type annotation" has been rewritten to give the complete procedure. In summary: all seven AMLC colon samples (1,089,822 cells) were concatenated; cells with fewer than five total counts and genes detected in fewer than two cells were removed; counts were normalised to 10,000 per cell and log1p-transformed; all 460 panel genes were retained (no highly-variable-gene selection, given the targeted panel); expression was centred and scaled (`sc.pp.scale`, `max_value = 10`); PCA with 30 components was followed by Harmony integration (harmonypy v0.0.10, sample identity as batch covariate) through Scanpy v1.10.3 in Python v3.9.20; the neighbourhood graph used 15 neighbours on the 30 Harmony-corrected components; Leiden clustering (leidenalg v0.10.2) at resolution 0.2 yielded 13 clusters. Lineages were assigned by manual curation of marker-expression patterns across clusters using the top differentially expressed genes per cluster. Clusters 6 and 7 were assigned to B cells, clusters 0 and 11 to vascular smooth muscle, and clusters 5, 9 and 10 to myeloid cells; all 13 clusters received a label, no cell was left unlabelled, and no confidence threshold or automated rejection rule was applied.

Two Extended Data items have been added: Extended Data Fig. 2, a UMAP of the 13 Leiden clusters coloured by the nine lineages, and Extended Data Table 10, the ten most differentially expressed genes per lineage (`sc.tl.rank_genes_groups`), which are the genes examined during manual assignment and include the canonical markers (for example *CD79A*, *CD3D*, *EPCAM*, *DCN*, *PROX1*, *S100B*, *ACTA2*). The Results paragraph on study design now points to these items.

> **m3.** *"The choice of K = 6 neighbours should be better justified, and sensitivity to different K values should preferably be reported."*

**Response.** Sensitivity to K is now reported in the "Neighbourhood-size ablation" subsection and table (K = 0, 4, 6; see M2). Expression recovery and lineage assignment both improve from K = 0 to K = 4 and again, more modestly, from K = 4 to K = 6. K = 6 was fixed before the experiments as the primary configuration and was not tuned on the test slide; the ablation shows that most of the neighbourhood benefit is present at K = 4 and that K = 6 is not a sensitive choice. We did not extend the sweep to K = 8, as stated in Results and Methods, because the gain from K = 4 to K = 6 was already small and each additional configuration requires retraining both phases.

> **m4.** *"Comparisons with previously published methods in Extended Data Table 8 should be interpreted cautiously because the datasets, gene panels, resolutions, and evaluation protocols differ substantially."*

**Response.** We agree. The caption of Extended Data Table 8 now reads "Illustrative literature context for histology-to-expression PCC (settings differ; not a head-to-head benchmark)", and the table note lists the differences in dataset, resolution, gene panel and split protocol. In Results ("Gene expression from histology") the corresponding sentence states that our magnitudes are lower than many literature values obtained under random cell-level splits and that we treat the gap as a consequence of slide-disjoint evaluation, not as a claim that MOSAIC underperforms those systems. No cross-method ranking is made anywhere in the manuscript.

---

## Reviewer 3

> *"Modify statement on Lymphatic endothelial cells — both recall and precision are low, not only recall. Add a statement explaining why this is the case, perhaps add limitations of the study section."*

**Response.** The statement has been corrected. Results ("Lineage assignment from predicted expression") now reads: "Lymphatic endothelial cells are rare on the UC1 test subset (n = 161, 0.8%) and show both low precision (0.181) and low recall (0.081; F1 0.112)." The same paragraph explains the likely causes: the confusion matrix (Fig. 2) shows that many of these cells are assigned to vascular smooth muscle, consistent with overlapping H&E morphology among stromal and vascular lineages and with labels derived from transcriptomic clustering rather than histology. The limitations paragraph of the Discussion names lymphatic endothelial cells as a clear failure mode (low precision and recall, rare class, morphological overlap), and the new Discussion paragraph on data design recommends deliberate sampling or enrichment of rare lineages. Extended Data Table 3 reports precision, recall, F1 and support for all nine classes.

> *"Code must be deposited prior to review."*

**Response.** The code is deposited. The Code availability section now reads: all code (data preparation, Phase A and Phase B training, neighbourhood and aggregation ablations, seed sweeps and the computation of PCC, Spearman, MAE and RMSE) is available at https://github.com/tfs4/MOSAIC under the MIT License, and the version used for the reported results (release v1.0.2) is archived on Zenodo at https://doi.org/10.5281/zenodo.22551311. The repository includes configuration files, seeds and step-by-step instructions to reproduce every table in the manuscript.

> *"I would suggest to the authors to add a paragraph in the Discussion section, detailing how a better training and validation sets must be designed and collected based on the results of their study."*

**Response.** A paragraph has been added at the end of the Discussion. It draws five recommendations from the results: (1) the unit of held-out evaluation should be the patient rather than the cell, because seed-to-seed variation within a fixed slide assignment was small while class frequencies shifted markedly between sections, so future datasets need enough patients to rotate several held-out sections and report dispersion across them; (2) lineage references should be at least partly independent of the predicted modality, for example a subset of cells with pathologist annotation or immunostaining, so that Phase B can be scored against a histological reference; (3) rare lineages should be sampled deliberately, since per-class estimates with n = 161 are unstable; (4) acquisitions should record calibrated coordinates and microns-per-pixel so that neighbourhoods can be defined in physical units; and (5) including inflamed and non-inflamed sections from the same patients would separate disease-related from inter-individual variation.

> *"In my version of the PDF, some tables/references were mixed (ref 1 appearing before Table A4, etc.)."*

**Response.** We apologise for this. The issue arose from float placement in the previous compilation. In the revised manuscript all Extended Data figures and tables are placed in a single appendix section that precedes the reference list, numbered consecutively (Extended Data Fig. 1–2, Extended Data Table 1–10), and the PDF has been checked so that no reference-list entry appears before or between Extended Data items.

---

## Additional changes

- **Authorship.** Dyego Fernandes (University of Colorado Boulder) has been added as an author; the author order has been revised with agreement of all co-authors. The Author contributions statement has been updated.
- **Primary results.** As noted above, all primary numbers were regenerated from the released code on a single GPU; values in the Abstract, Results, Table 1, Fig. 2 (confusion matrix) and Extended Data Tables 1–3 and 9 have been updated accordingly.
- **Language.** Minor edits for clarity throughout; no change in claims.

We believe the revised manuscript addresses every point raised and thank the Editors and Reviewers again for their time.

Yours sincerely,

Thiago Fernandes, on behalf of all authors
Universidade Federal de Goiás
thiago.sousa@ifg.edu.br
