# IA-Rupture-Ferroptosis-Bioinformatics
Integrated bioinformatics and machine learning analysis of peripheral blood ferroptosis- and inflammation-related biomarkers for predicting intracranial aneurysm rupture.
# Peripheral Blood Ferroptosis- and Inflammation-Related Biomarkers in Intracranial Aneurysm Rupture

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.12](https://img.shields.io/badge/Python-3.12-green.svg)](https://www.python.org/)

Reproducible bioinformatics and machine learning pipeline for the manuscript:
> *"Identification and Validation of Peripheral Blood Ferroptosis- and Inflammation-Related Biomarkers for Predicting Intracranial Aneurysm Rupture: An Integrated Bioinformatics and Machine Learning Analysis"*

## Overview & Key Findings
- **Discovery Cohort (`GSE36791`, GPL10558):** 61 peripheral blood samples (43 ruptured intracranial aneurysm [SAH] vs. 18 controls). Differential expression analysis (`Adj. P < 0.05`, `|log2FC| > 0.585`) identified **410 DEGs** (198 upregulated, 212 downregulated).
- **Ferroptosis Intersection:** Intersecting DEGs with FerrDb/KEGG ferroptosis gene sets identified **7 ferroptosis-related DEGs** (`PGD`, `PEBP1`, `ACSL1`, `SLC2A3`, `TLR4`, `SLC40A1`, `LCN2`).
- **Machine Learning Feature Selection:** Both **LASSO logistic regression** and **Random Forest** identified **`ACSL1`** as the primary diagnostic biomarker (`Discovery AUC = 0.824`), supported by `SLC2A3` (`AUC = 0.810`) and `TLR4` (`AUC = 0.796`).
- **External Validation (`GSE73378`, GPL10558):** Evaluated across 210 independent whole-blood samples (`Validation AUC = 0.581` for `ACSL1`; `AUC = 0.610` for `SLC40A1`), highlighting specificity for acute rupture-associated ferroptosis.
- **Functional Enrichment:** GO and KEGG analyses revealed **39 significantly enriched pathways**, notably *Inflammatory Response (GO:0006954)*, *Immunoglobulin-Mediated Immune Response (GO:0016064)*, and *Hematopoietic Cell Lineage*.

## Pipeline Execution Order
1. `step1_explore_geo.py` — Automated HTTPS download and metadata inspection of `GSE36791` and `GSE73378`.
2. `step2_check_groups_and_genes.py` — Clinical cohort stratification and `GPL10558` probe-to-gene annotation inspection.
3. `step3_preprocess_and_deg.py` — Probe collapsing, $\log_2$ normalization, and FDR-adjusted differential expression analysis.
4. `step4_ferroptosis_and_volcano.py` — Ferroptosis gene set intersection and generation of **Figure 1** (`Fig1_Volcano_Plot.png`).
5. `step5_ml_and_validation.py` — LASSO & Random Forest feature selection, external validation, and **Figure 2** (`Fig2_ML_and_ROC_Validation.png`).
6. `step6_enrichment_and_heatmap.py` — GO/KEGG enrichment analysis and generation of **Figure 3** (`Fig3_Enrichment_and_Heatmap.png`).