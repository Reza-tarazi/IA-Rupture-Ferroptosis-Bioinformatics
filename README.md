# Integrated Multi-Cohort Transcriptomic Analysis of Ferroptosis-Associated and Inflammatory Signatures in Intracranial Aneurysm Rupture

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.12](https://img.shields.io/badge/Python-3.12-green.svg)](https://www.python.org/)

Reproducible bioinformatics and **zero-leakage** machine learning pipeline (**V3**):
> *"Integrated Multi-Cohort Transcriptomic Analysis Reveals Ferroptosis-Associated and Inflammatory Signatures in Intracranial Aneurysm Rupture"*

## Key V3 Findings

1. **Discovery Cohort — Acute Ruptured IA Blood (`GSE36791`, `GPL10558`, n = 61):**
   - 43 acute ruptured IA (aSAH) vs. 18 controls; **410 significant DEGs** (FDR < 0.05, |log2FC| > 0.585) enriched in 39 GO/KEGG pathways.
   - **Confounder Adjustment:** All 7 ferroptosis-related DEGs (`PGD`, `PEBP1`, `ACSL1`, `SLC2A3`, `TLR4`, `SLC40A1`, `LCN2`) remained significant after sex adjustment (FDR ≤ 0.018). After adjusting for a **transcriptomic NLR proxy**, `ACSL1`, `SLC40A1`, and `LCN2` attenuated (FDR = 0.991), while `TLR4` showed nominal significance (P = 0.034, FDR = 0.239).

2. **Zero-Leakage Repeated Nested CV (`step7_v3_leakage_free_nested_cv.py`):**
   - Evaluated on the **full prior-knowledge ferroptosis pool (n = 140 genes)** with `StandardScaler` inside `sklearn.pipeline.Pipeline` and training-fold-only Youden thresholds (5 folds × 20 repeats = 100 splits).
   - **Full-Pool Random Forest:** Pooled OOF AUC = **0.831** (95% CI: `0.689–0.946`; Repeat Mean±SD: `0.822±0.015`).
   - **Single-Gene `ACSL1`:** Pooled OOF AUC = **0.809** (95% CI: `0.683–0.916`; Repeat Mean±SD: `0.808±0.008`; Brier = `0.149`; unbiased OOF Sensitivity `76.3%`, Specificity `72.5%`).
   - **Full-Pool Nested LASSO:** Pooled OOF AUC = **0.787** (95% CI: `0.660–0.899`; Repeat Mean±SD: `0.721±0.049`; Brier = `0.173`; unbiased OOF Sensitivity `64.9%`, Specificity `71.7%`). Top selected genes across 100 folds: `GSR` (96%), `ATG16L1` (91%), `FAR1` (81%), `TXN` (76%), `AKR1C3` (73%), `SIRT3` (68%), `ABCC1` (67%), `MYD88` (64%), `ACSL1` (63%), `ALOX15B` (60%).

3. **Aneurysm Wall Tissue Cohort (`step8_v3_tissue_validation.py`, `GSE13353`, n = 19):**
   - Ruptured (n = 11) vs. unruptured (n = 8) IA dome walls with FDR correction and 95% bootstrap CIs:
     - `SLC2A3`: log2FC = +1.465, FDR = 0.012, AUC = **0.898** (`0.693–1.000`)
     - `ACSL1`: log2FC = +1.578, FDR = 0.020, AUC = **0.852** (`0.628–1.000`)
     - `PEBP1`: log2FC = -1.011, FDR = 0.020, AUC = **0.841** (`0.591–1.000`)
     - `PGD`: log2FC = +0.764, FDR = 0.020, AUC = **0.830** (`0.583–1.000`)
     - `TLR4`: log2FC = +0.680, FDR = 0.038, AUC = **0.795** (`0.511–1.000`)

4. **Convalescent Post-aSAH Cohort Analysis (`GSE73378`, `GPL10558`, n = 210):**
   - 103 individuals with prior aSAH (≥ 2 years earlier) vs. 107 controls (16 entries `GSM1892273–GSM1892288` lacked `VALUE` data).
   - Frozen full-pool LASSO model yielded AUC = **0.574** (95% CI: `0.493–0.645`), showing minimal discrimination years after recovery.