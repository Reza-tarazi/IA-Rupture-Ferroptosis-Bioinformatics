import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegressionCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_curve, auc

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROC_DIR = os.path.join(BASE_DIR, "processed_data")
RES_DIR = os.path.join(BASE_DIR, "results")

# 1. Load cleaned expression matrices, phenotypes, and the 7 candidate genes
expr_disc = pd.read_csv(os.path.join(PROC_DIR, "GSE36791_clean_expr.csv"), index_col=0)
pheno_disc = pd.read_csv(os.path.join(PROC_DIR, "GSE36791_pheno.csv"), index_col=0)

expr_val = pd.read_csv(os.path.join(PROC_DIR, "GSE73378_clean_expr.csv"), index_col=0)
pheno_val = pd.read_csv(os.path.join(PROC_DIR, "GSE73378_pheno.csv"), index_col=0)

ferro_degs = pd.read_csv(os.path.join(RES_DIR, "Ferroptosis_related_DEGs.csv"))
candidate_genes = ferro_degs['Gene_Symbol'].tolist()

# Verify all 7 genes exist in both cohorts
common_candidates = [g for g in candidate_genes if g in expr_disc.index and g in expr_val.index]
print("=" * 65)
print(f"Candidate Ferroptosis DEGs present in both cohorts ({len(common_candidates)}):")
print(common_candidates)

# Prepare Discovery (X_train, y_train) and Validation (X_val, y_val) matrices
X_disc_raw = expr_disc.loc[common_candidates].T
y_disc = (pheno_disc.loc[X_disc_raw.index, 'Group'] == 'Ruptured Aneurysm').astype(int).values

X_val_raw = expr_val.loc[common_candidates].T
y_val = (pheno_val.loc[X_val_raw.index, 'Group'] == 'CASE').astype(int).values

# Z-score standardization per cohort (removes cross-cohort baseline shift)
scaler_disc = StandardScaler()
X_disc = pd.DataFrame(scaler_disc.fit_transform(X_disc_raw), index=X_disc_raw.index, columns=common_candidates)

scaler_val = StandardScaler()
X_val = pd.DataFrame(scaler_val.fit_transform(X_val_raw), index=X_val_raw.index, columns=common_candidates)

# 2. Machine Learning Algorithm 1: LASSO Logistic Regression (L1 Penalty)
lasso = LogisticRegressionCV(
    Cs=20,
    cv=5,
    penalty='l1',
    solver='liblinear',
    scoring='roc_auc',
    random_state=42
)
lasso.fit(X_disc, y_disc)

lasso_coefs = pd.Series(lasso.coef_[0], index=common_candidates)
lasso_selected = lasso_coefs[lasso_coefs.abs() > 1e-4].sort_values(key=abs, ascending=False)

print("\n" + "=" * 65)
print("1. LASSO Selected Biomarkers & Coefficients:")
print(lasso_selected.to_string())

# 3. Machine Learning Algorithm 2: Random Forest Feature Importance
rf = RandomForestClassifier(n_estimators=500, max_depth=4, random_state=42)
rf.fit(X_disc, y_disc)

rf_importance = pd.Series(rf.feature_importances_, index=common_candidates).sort_values(ascending=False)
print("\n2. Random Forest Feature Importance Ranking:")
print(rf_importance.to_string())

# Save ML summary table
ml_summary = pd.DataFrame({
    'Gene_Symbol': common_candidates,
    'LASSO_Coefficient': lasso_coefs.loc[common_candidates].values,
    'RF_Importance': rf_importance.loc[common_candidates].values
}).sort_values('RF_Importance', ascending=False)
ml_summary.to_csv(os.path.join(RES_DIR, "ML_Biomarker_Selection.csv"), index=False)

# 4. Evaluate Diagnostic Performance (ROC-AUC) on Discovery & External Validation
# Multi-gene panel probabilities from LASSO model
prob_disc_panel = lasso.predict_proba(X_disc)[:, 1]
prob_val_panel = lasso.predict_proba(X_val)[:, 1]

fpr_disc, tpr_disc, _ = roc_curve(y_disc, prob_disc_panel)
auc_disc = auc(fpr_disc, tpr_disc)

fpr_val, tpr_val, _ = roc_curve(y_val, prob_val_panel)
auc_val = auc(fpr_val, tpr_val)

print("\n" + "=" * 65)
print(f"Combined Biomarker Panel AUC (Discovery - GSE36791, n=61):  {auc_disc:.3f}")
print(f"Combined Biomarker Panel AUC (Validation - GSE73378, n=210): {auc_val:.3f}")

# Single-gene AUCs in Discovery and Validation cohorts
print("\nSingle-Gene Diagnostic AUC Comparison:")
for gene in rf_importance.index:
    # Flip sign if gene is downregulated (like PEBP1) so AUC >= 0.5 reflects discriminative power
    direction = -1 if ferro_degs.set_index('Gene_Symbol').loc[gene, 'log2FC'] < 0 else 1
    g_auc_disc = auc(*roc_curve(y_disc, direction * X_disc[gene])[:2])
    g_auc_val = auc(*roc_curve(y_val, direction * X_val[gene])[:2])
    print(f" - {gene:8s} | Discovery AUC: {g_auc_disc:.3f} | External Validation AUC: {g_auc_val:.3f}")

# 5. Generate Publication-Ready Figure 2 (3-Panel ML & ROC Figure at 300 DPI)
fig, axes = plt.subplots(1, 3, figsize=(16, 5))

# Panel A: Random Forest Feature Importance
sns.barplot(
    x=rf_importance.values,
    y=rf_importance.index,
    ax=axes[0],
    palette="viridis",
    hue=rf_importance.index,
    legend=False
)
axes[0].set_title("A. Random Forest Importance", fontsize=11, fontweight='bold')
axes[0].set_xlabel("Gini Importance Score", fontsize=10)
axes[0].set_ylabel("Ferroptosis Candidate Genes", fontsize=10)

# Panel B: LASSO Coefficients
colors_lasso = ['#D62728' if c > 0 else '#1F77B4' for c in lasso_coefs.loc[rf_importance.index]]
axes[1].barh(rf_importance.index, lasso_coefs.loc[rf_importance.index], color=colors_lasso)
axes[1].axvline(0, color='black', linestyle='--', linewidth=1)
axes[1].invert_yaxis()
axes[1].set_title("B. LASSO Regression Weights", fontsize=11, fontweight='bold')
axes[1].set_xlabel("LASSO Coefficient (Log-Odds)", fontsize=10)

# Panel C: ROC Curves (Discovery vs Independent Validation)
axes[2].plot(fpr_disc, tpr_disc, color='#D62728', lw=2.2, label=f'Discovery GSE36791 (AUC = {auc_disc:.3f})')
axes[2].plot(fpr_val, tpr_val, color='#1F77B4', lw=2.2, label=f'Validation GSE73378 (AUC = {auc_val:.3f})')
axes[2].plot([0, 1], [0, 1], color='gray', linestyle='--', lw=1)
axes[2].set_title("C. Diagnostic ROC Curve (Biomarker Panel)", fontsize=11, fontweight='bold')
axes[2].set_xlabel("1 - Specificity (False Positive Rate)", fontsize=10)
axes[2].set_ylabel("Sensitivity (True Positive Rate)", fontsize=10)
axes[2].legend(loc="lower right", fontsize=9.5, frameon=True)

plt.tight_layout()
fig2_path = os.path.join(RES_DIR, "Fig2_ML_and_ROC_Validation.png")
plt.savefig(fig2_path, dpi=300)
print(f"\nSaved publication-ready Figure 2 to: {fig2_path}")
plt.show()