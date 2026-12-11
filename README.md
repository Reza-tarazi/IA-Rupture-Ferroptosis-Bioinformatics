# Integrated Multi-Cohort Transcriptomic & Machine Learning Analysis of Ferroptosis and Inflammation in Intracranial Aneurysm Rupture

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.12](https://img.shields.io/badge/Python-3.12-green.svg)](https://www.python.org/)

Reproducible bioinformatics and leakage-free machine learning pipeline for **Manuscript V2**:
> *"Integrated Multi-Cohort Transcriptomic and Machine Learning Analysis Identifies ACSL1-Driven Ferroptosis and TLR4-Mediated Inflammation Associated with Intracranial Aneurysm Rupture"*

## Multi-Cohort Study Design & Key Findings

1. **Acute Ruptured IA Peripheral Blood Discovery Cohort (`GSE36791`, `GPL10558`, $n = 61$):**
   - **43 acute ruptured IA (aSAH)** patients vs. **18 healthy controls** (34 females, 27 males).
   - Identified **410 significant DEGs** ($\text{FDR} < 0.05$, $|\log_2\text{FC}| > 0.585$: 198 upregulated, 212 downregulated) enriched in **39 pathways**, including *Inflammatory Response (GO:0006954, FDR = $1.09 \times 10^{-4}$)* and *Hematopoietic Cell Lineage (FDR = $4.16 \times 10^{-9}$)*.
   - Intersecting with 175 curated ferroptosis genes (`FerrDb V2` / `KEGG` / `WikiPathways`) isolated **7 ferroptosis-related DEGs (FR-DEGs)**: `PGD`, `PEBP1`, `ACSL1`, `SLC2A3`, `TLR4`, `SLC40A1`, and `LCN2`.
   - **Confounder Adjustment:** All 7 FR-DEGs remained significant after sex adjustment ($\text{FDR} \le 0.018$). Adjusting for a transcriptomic neutrophil-to-lymphocyte ratio (`NLR`) proxy showed that circulating `ACSL1`, `SLC40A1`, and `LCN2` elevation tracks post-rupture myeloid mobilization, whereas **`TLR4`** remained independently associated ($P = 0.034$).

2. **Leakage-Free Repeated Nested Stratified Cross-Validation (`5-Fold × 20 Repeats = 100 Splits`):**
   - Feature standardization (`StandardScaler`) and L1-penalized `LASSO` / `Random Forest` training were executed **strictly inside each training fold** to prevent data leakage.
   - **`ACSL1`** achieved **100% selection stability** across 100 nested LASSO folds (followed by `LCN2` at 99% and `TLR4` at 69%).
   - **Out-of-Fold (OOF) Performance:**
     - **Nested LASSO Panel:** $\text{OOF AUC} = \mathbf{0.814}$ (95% Bootstrap CI: `0.696 – 0.926`, Brier score = `0.152`).
     - **Single-Gene `ACSL1` Model:** $\text{OOF AUC} = \mathbf{0.809}$ (95% Bootstrap CI: `0.683 – 0.916`, Brier score = `0.149`; Sensitivity = `76.7%`, Specificity = `77.8%` at Youden's threshold).
     - **Random Forest:** $\text{OOF AUC} = \mathbf{0.736}$ (95% Bootstrap CI: `0.567 – 0.898`).

3. **Independent Aneurysm Wall Tissue Validation (`GSE13353`, `GPL570`, $n = 19$):**
   - Direct comparison of **ruptured IA dome walls ($n = 11$)** vs. **unruptured IA dome walls ($n = 8$)** confirmed concordant local vascular wall dysregulation for:
     - **`ACSL1`:** $\log_2\text{FC} = +1.578$, $P = 0.0063$, $\text{Tissue AUC} = \mathbf{0.852}$
     - **`SLC2A3`:** $\log_2\text{FC} = +1.465$, $P = 0.0017$, $\text{Tissue AUC} = \mathbf{0.898}$
     - **`PGD`:** $\log_2\text{FC} = +0.764$, $P = 0.0092$, $\text{Tissue AUC} = \mathbf{0.830}$
     - **`TLR4`:** $\log_2\text{FC} = +0.680$, $P = 0.0269$, $\text{Tissue AUC} = \mathbf{0.795}$
     - **`PEBP1`:** $\log_2\text{FC} = -1.011$, $P = 0.0114$, $\text{Tissue AUC} = \mathbf{0.841}$

4. **Longitudinal Convalescent Cohort Testing (`GSE73378`, `GPL10558`, $n = 210$):**
   - Sample attrition audit verified that 16 technical entries (`GSM1892273`–`GSM1892288`) lacked expression `VALUE` columns, leaving **210 quality-verified profiles** (**103 prior aSAH cases $\ge 2$ years post-hemorrhage** vs. **107 controls**).
   - Applying the **frozen `GSE36791` scaler and `ACSL1` model without refitting** yielded $\text{AUC} = \mathbf{0.581}$ (95% CI: `0.498 – 0.651`), confirming that circulating `ACSL1` elevation is specific to the **acute rupture phase** rather than a permanent baseline trait years after recovery.

## Reproducible Pipeline Structure

- `step1_explore_geo.py` — Automated HTTPS download and metadata inspection of `GSE36791` and `GSE73378`.
- `step2_check_groups_and_genes.py` — Clinical group stratification and `GPL10558` probe-to-gene mapping inspection.
- `step3_preprocess_and_deg.py` — Probe collapsing, $\log_2$ transformation, and FDR-adjusted differential expression analysis (`410 DEGs`).
- `step4_ferroptosis_and_volcano.py` — Intersection with `FerrDb`/`KEGG`/`WikiPathways` (175 genes) and **Figure 1** (`results/Fig1_Volcano_Plot.png`).
- `step5_ml_and_validation.py` — Exploratory full-cohort feature ranking (`LASSO` & `Random Forest`) and **Figure 3** (`results/Fig2_ML_and_ROC_Validation.png`).
- `step6_enrichment_and_heatmap.py` — `GO`/`KEGG` enrichment analysis and **Figure 2** (`results/Fig3_Enrichment_and_Heatmap.png`).
- `step7_rigorous_audit_and_nested_cv.py` — `GSE73378` sample audit, `Sex` & `NLR` confounder adjustment, leakage-free Repeated Nested CV (`5-fold × 20 repeats`), calibration audit, frozen-model convalescent testing, and **Figure 4** (`results/Fig4_NestedCV_Calibration_Audit.png`).
- `step8_tissue_validation.py` — Independent ruptured vs. unruptured IA dome tissue validation (`GSE13353`) and **Figure 5** (`results/Fig5_Aneurysm_Wall_Tissue_Validation.png`).