# Integrated Multi-Cohort Transcriptomic Analysis of Ferroptosis-Associated and Inflammatory Signatures in Intracranial Aneurysm Rupture

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.12](https://img.shields.io/badge/Python-3.12-green.svg)](https://www.python.org/)

Reproducible bioinformatics and **strict nested-CV** machine learning pipeline (**V4**):
> *"Integrated Multi-Cohort Transcriptomic Analysis Reveals Ferroptosis-Associated and Inflammatory Signatures in Intracranial Aneurysm Rupture"*

## Key V4 Findings

1. **Discovery Cohort — Acute Ruptured IA Blood (`GSE36791`, `GPL10558`, n = 61):**
   - 43 acute ruptured IA (aSAH) vs. 18 controls; **410 significant DEGs** (FDR < 0.05, |log2FC| > 0.585) enriched in 39 GO/KEGG pathways.
   - **Confounder Adjustment:** All 7 ferroptosis-related DEGs remained significant after sex adjustment (FDR ≤ 0.018). After adjusting for sex and a **transcriptomic NLR proxy**, `TLR4` remained nominally significant (P = 0.034, FDR = 0.239), whereas `ACSL1`, `SLC40A1`, and `LCN2` attenuated (FDR = 0.991).

2. **Strict Nested CV (`step7_v4_nested_cv.py`):**
   - Evaluated on the **independent prior-knowledge ferroptosis pool (n = 140 genes)** with `Pipeline([StandardScaler, LogisticRegression])` nested **inside `GridSearchCV`**, and **inner-OOF Youden thresholds** (5 outer folds × 20 repeats = 100 splits).
   - **Full-Pool Random Forest:** Pooled OOF AUC = **0.831** (95% CI: `0.689–0.946`; Repeat Mean±SD: `0.822±0.015`; Brier = `0.150`).
   - **Single-Gene `ACSL1`:** Pooled OOF AUC = **0.809** (95% CI: `0.683–0.916`; Repeat Mean±SD: `0.808±0.008`; Brier = `0.149`; Inner-OOF Sens `75.6%`, Spec `67.5%`).
   - **Full-Pool Nested LASSO (`GridSearchCV`):** Pooled OOF AUC = **0.788** (95% CI: `0.664–0.897`; Repeat Mean±SD: `0.737±0.044`; Brier = `0.175`; Inner-OOF Sens `73.5%`, Spec `63.3%`).
   - Top selected genes across 100 strict folds: `ATG16L1` (79%), `GSR` (71%), `TXN` (69%), `MYD88` (55%), `FAR1` (55%), `ACSL1` (50%), `AKR1C3` (49%), `SIRT3` (48%), `ABCC1` (47%), `VDAC3` (40%).

3. **Aneurysm Wall Tissue Validation (`step8_v4_tissue_validation.py`, `GSE13353`, n = 19):**
   - Explicitly mapped GSM labels (11 ruptured vs. 8 unruptured IA dome walls; linear scale `max=17183.0` → `log2(x+1)`), FDR correction, and 1,000/1,000 valid bootstraps:
     - `SLC2A3`: log2FC = +1.465, FDR = 0.012, AUC = **0.898** (`0.714–1.000`)
     - `ACSL1`: log2FC = +1.578, FDR = 0.020, AUC = **0.852** (`0.644–1.000`)
     - `PEBP1`: log2FC = -1.011, FDR = 0.020, AUC = **0.841** (`0.633–1.000`)
     - `PGD`: log2FC = +0.764, FDR = 0.020, AUC = **0.830** (`0.600–1.000`)
     - `TLR4`: log2FC = +0.680, FDR = 0.038, AUC = **0.795** (`0.560–1.000`)

4. **Convalescent Post-aSAH Cohort Analysis (`GSE73378`, `GPL10558`, n = 210):**
   - 103 individuals with prior aSAH (≥ 2 years earlier) vs. 107 controls.
   - Frozen full-pool LASSO pipeline yielded AUC = **0.570** (95% CI: `0.488–0.644`).

## Pipeline Execution Order
Legacy scripts (`step7_rigorous_audit_and_nested_cv.py`, `step7_v3_*`, `step8_tissue_validation.py`, `step8_v3_*`) are archived in `archive/legacy_analysis/`. Run `step1` through `step6`, then `step7_v4_nested_cv.py` and `step8_v4_tissue_validation.py`.