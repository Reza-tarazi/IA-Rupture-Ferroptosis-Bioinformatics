import os
import GEOparse
import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.calibration import calibration_curve
from sklearn.metrics import roc_curve, auc, brier_score_loss, confusion_matrix

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "geo_data")
PROC_DIR = os.path.join(BASE_DIR, "processed_data")
RES_DIR = os.path.join(BASE_DIR, "results")

# ==============================================================================
# PART 1: EXACT SAMPLE ATTRITION AUDIT FOR GSE73378 (226 Metadata vs 210 Expr)
# ==============================================================================
print("=" * 70)
print("PART 1: SAMPLE AUDIT FOR GSE73378 (PAST aSAH COHORT)")
print("=" * 70)

gse_val_raw = GEOparse.get_GEO(filepath=os.path.join(DATA_DIR, "GSE73378_family.soft.gz"), silent=True)
pheno_raw_73378 = gse_val_raw.phenotype_data
expr_raw_73378 = gse_val_raw.pivot_samples('VALUE')

missing_gsms = sorted(list(set(pheno_raw_73378.index) - set(expr_raw_73378.columns)))
aligned_pheno_73378 = pheno_raw_73378.loc[expr_raw_73378.columns]

print(f"Total metadata entries in GSE73378: {pheno_raw_73378.shape[0]}")
print(f"Samples with valid expression matrix: {expr_raw_73378.shape[1]}")
print(f"Excluded samples lacking VALUE column ({len(missing_gsms)}): {missing_gsms}")
print("\nExact group breakdown in the 210 analyzed GSE73378 samples:")
print(aligned_pheno_73378['characteristics_ch1.0.disease status'].value_counts().to_string())
print("\nSex breakdown in the 210 analyzed GSE73378 samples:")
print(aligned_pheno_73378['characteristics_ch1.1.Sex'].value_counts().to_string())

# ==============================================================================
# PART 2: CONFOUNDER-ADJUSTED REGRESSION (SEX & TRANSCRIPTOMIC NLR PROXY)
# ==============================================================================
print("\n" + "=" * 70)
print("PART 2: CONFOUNDER-ADJUSTED ANALYSIS IN GSE36791 (SEX & NLR PROXY)")
print("=" * 70)

expr_disc = pd.read_csv(os.path.join(PROC_DIR, "GSE36791_clean_expr.csv"), index_col=0)
pheno_disc = pd.read_csv(os.path.join(PROC_DIR, "GSE36791_pheno.csv"), index_col=0)

expr_val = pd.read_csv(os.path.join(PROC_DIR, "GSE73378_clean_expr.csv"), index_col=0)
pheno_val = pd.read_csv(os.path.join(PROC_DIR, "GSE73378_pheno.csv"), index_col=0)

# Compute Transcriptomic Neutrophil-to-Lymphocyte Ratio (NLR) Proxy in log2 space
neut_markers = [g for g in ['CSF3R', 'FCGR3B', 'S100A8', 'S100A9', 'CXCR2'] if g in expr_disc.index]
lymph_markers = [g for g in ['CD2', 'CD3D', 'CD3E', 'IL2RB', 'CD6'] if g in expr_disc.index]

nlr_proxy = expr_disc.loc[neut_markers].mean(axis=0) - expr_disc.loc[lymph_markers].mean(axis=0)
pheno_disc['NLR_Proxy'] = nlr_proxy.loc[pheno_disc.index]
pheno_disc['Is_Ruptured'] = (pheno_disc['Group'] == 'Ruptured Aneurysm').astype(int)

print(f"Mean Transcriptomic NLR Proxy — Control: {pheno_disc[pheno_disc['Is_Ruptured']==0]['NLR_Proxy'].mean():.2f} "
      f"| Ruptured IA: {pheno_disc[pheno_disc['Is_Ruptured']==1]['NLR_Proxy'].mean():.2f}")

ferro_genes = ['PGD', 'PEBP1', 'ACSL1', 'SLC2A3', 'TLR4', 'SLC40A1', 'LCN2']
adj_records = []

for gene in ferro_genes:
    df_model = pheno_disc[['Is_Ruptured', 'Sex', 'NLR_Proxy']].copy()
    df_model['Expr'] = expr_disc.loc[gene, df_model.index].values
    
    # Model 1: Adjusted for Sex only
    m_sex = smf.ols("Expr ~ Is_Ruptured + C(Sex)", data=df_model).fit()
    # Model 2: Adjusted for both Sex and Leukocyte Shift (NLR_Proxy)
    m_full = smf.ols("Expr ~ Is_Ruptured + C(Sex) + NLR_Proxy", data=df_model).fit()
    
    adj_records.append({
        'Gene': gene,
        'Beta_SexAdj': m_sex.params['Is_Ruptured'],
        'P_SexAdj': m_sex.pvalues['Is_Ruptured'],
        'Beta_Sex_NLR_Adj': m_full.params['Is_Ruptured'],
        'P_Sex_NLR_Adj': m_full.pvalues['Is_Ruptured']
    })

adj_df = pd.DataFrame(adj_records)
adj_df['FDR_SexAdj'] = multipletests(adj_df['P_SexAdj'], method='fdr_bh')[1]
adj_df['FDR_Sex_NLR_Adj'] = multipletests(adj_df['P_Sex_NLR_Adj'], method='fdr_bh')[1]
adj_df.to_csv(os.path.join(RES_DIR, "Confounder_Adjusted_Ferroptosis_DEGs.csv"), index=False)

print("\nConfounder-Adjusted Linear Models for the 7 Ferroptosis DEGs:")
print(adj_df.to_string(index=False))

# ==============================================================================
# PART 3: REPEATED NESTED STRATIFIED CROSS-VALIDATION (ZERO DATA LEAKAGE)
# ==============================================================================
print("\n" + "=" * 70)
print("PART 3: LEAKAGE-FREE REPEATED NESTED CV (5-FOLD x 20 REPEATS) ON GSE36791")
print("=" * 70)

shared_genes = ['ACSL1', 'SLC2A3', 'TLR4', 'SLC40A1', 'LCN2']
X_raw = expr_disc.loc[shared_genes].T.values
y = pheno_disc.loc[expr_disc.columns, 'Is_Ruptured'].values

rskf = RepeatedStratifiedKFold(n_splits=5, n_repeats=20, random_state=42)

oof_probs_lasso = np.zeros((20, len(y)))
oof_probs_rf = np.zeros((20, len(y)))
oof_probs_acsl1 = np.zeros((20, len(y)))
lasso_selection_counts = pd.Series(0, index=shared_genes)

for split_idx, (train_idx, test_idx) in enumerate(rskf.split(X_raw, y)):
    repeat_id = split_idx // 5
    
    # Fit scaler STRICTLY on training fold
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_raw[train_idx])
    X_test = scaler.transform(X_raw[test_idx])
    y_train, y_test = y[train_idx], y[test_idx]
    
    # 1. Nested LASSO Logistic Regression
    lasso_cv = LogisticRegressionCV(
        Cs=15, cv=4, l1_ratios=(1,), use_legacy_attributes=False,
        solver='liblinear', scoring='roc_auc', random_state=42
    )
    lasso_cv.fit(X_train, y_train)
    oof_probs_lasso[repeat_id, test_idx] = lasso_cv.predict_proba(X_test)[:, 1]
    
    # Track feature selection stability across 100 folds
    selected_mask = np.abs(lasso_cv.coef_[0]) > 1e-4
    lasso_selection_counts[selected_mask] += 1
    
    # 2. Random Forest Classifier
    rf = RandomForestClassifier(n_estimators=300, max_depth=3, random_state=42)
    rf.fit(X_train, y_train)
    oof_probs_rf[repeat_id, test_idx] = rf.predict_proba(X_test)[:, 1]
    
    # 3. Single-Biomarker Parsimonious Logistic Model (ACSL1 only, index 0)
    lr_acsl1 = LogisticRegression(random_state=42)
    lr_acsl1.fit(X_train[:, [0]], y_train)
    oof_probs_acsl1[repeat_id, test_idx] = lr_acsl1.predict_proba(X_test[:, [0]])[:, 1]

# Average Out-of-Fold probability per patient across the 20 repeats
mean_oof_lasso = oof_probs_lasso.mean(axis=0)
mean_oof_rf = oof_probs_rf.mean(axis=0)
mean_oof_acsl1 = oof_probs_acsl1.mean(axis=0)

def bootstrap_auc_ci(y_true, y_prob, n_boot=1000, seed=42):
    rng = np.random.RandomState(seed)
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    point_auc = auc(fpr, tpr)
    boot_aucs = []
    for _ in range(n_boot):
        idx = rng.randint(0, len(y_true), len(y_true))
        if len(np.unique(y_true[idx])) < 2:
            continue
        b_fpr, b_tpr, _ = roc_curve(y_true[idx], y_prob[idx])
        boot_aucs.append(auc(b_fpr, b_tpr))
    ci_low, ci_high = np.percentile(boot_aucs, [2.5, 97.5])
    return point_auc, ci_low, ci_high, fpr, tpr

auc_lasso, low_l, high_l, fpr_l, tpr_l = bootstrap_auc_ci(y, mean_oof_lasso)
auc_rf, low_r, high_r, fpr_r, tpr_r = bootstrap_auc_ci(y, mean_oof_rf)
auc_acsl1, low_a, high_a, fpr_a, tpr_a = bootstrap_auc_ci(y, mean_oof_acsl1)

brier_acsl1 = brier_score_loss(y, mean_oof_acsl1)
brier_lasso = brier_score_loss(y, mean_oof_lasso)

# Sensitivity & Specificity at Youden's J optimal threshold for ACSL1 OOF
fpr_tmp, tpr_tmp, thresh_tmp = roc_curve(y, mean_oof_acsl1)
opt_idx = np.argmax(tpr_tmp - fpr_tmp)
opt_thresh = thresh_tmp[opt_idx]
tn, fp, fn, tp = confusion_matrix(y, (mean_oof_acsl1 >= opt_thresh).astype(int)).ravel()
sens = tp / (tp + fn)
spec = tn / (tn + fp)

print("Feature Selection Stability across 100 Nested LASSO Folds (% selected):")
print((lasso_selection_counts).to_string())
print(f"\nOut-of-Fold AUC (Nested LASSO Panel): {auc_lasso:.3f} (95% CI: {low_l:.3f} - {high_l:.3f}) | Brier: {brier_lasso:.3f}")
print(f"Out-of-Fold AUC (Random Forest):      {auc_rf:.3f} (95% CI: {low_r:.3f} - {high_r:.3f})")
print(f"Out-of-Fold AUC (Single-Gene ACSL1):  {auc_acsl1:.3f} (95% CI: {low_a:.3f} - {high_a:.3f}) | Brier: {brier_acsl1:.3f}")
print(f"ACSL1 Optimal Threshold ({opt_thresh:.2f}) -> Sensitivity: {sens*100:.1f}%, Specificity: {spec*100:.1f}%")

# ==============================================================================
# PART 4: LOCKED MODEL EVALUATION ON GSE73378 (NO REFITTING OF SCALER OR MODEL)
# ==============================================================================
print("\n" + "=" * 70)
print("PART 4: FROZEN MODEL EVALUATION ON GSE73378 (PAST aSAH >= 2 YEARS)")
print("=" * 70)

X_val_raw = expr_val.loc[shared_genes].T.values
y_val = (pheno_val.loc[expr_val.columns, 'Group'] == 'CASE').astype(int).values

# Fit final scaler and single-gene ACSL1 model on full discovery cohort (locked)
final_scaler = StandardScaler()
X_disc_scaled = final_scaler.fit_transform(X_raw)
X_val_locked = final_scaler.transform(X_val_raw)  # NO refitting on validation!

locked_acsl1 = LogisticRegression(random_state=42)
locked_acsl1.fit(X_disc_scaled[:, [0]], y)
val_probs_locked = locked_acsl1.predict_proba(X_val_locked[:, [0]])[:, 1]

val_auc, val_low, val_high, fpr_v, tpr_v = bootstrap_auc_ci(y_val, val_probs_locked)
print(f"Locked ACSL1 Model on GSE73378 (n=210, Past aSAH): AUC = {val_auc:.3f} (95% CI: {val_low:.3f} - {val_high:.3f})")

# ==============================================================================
# GENERATE PUBLICATION FIGURE 4 (NESTED CV ROC + CALIBRATION + STABILITY)
# ==============================================================================
fig, axes = plt.subplots(1, 3, figsize=(16, 5))

# Panel A: Out-of-Fold ROC Curves
axes[0].plot(fpr_a, tpr_a, color='#D62728', lw=2.2, label=f'ACSL1 OOF (AUC={auc_acsl1:.3f} [{low_a:.2f}-{high_a:.2f}])')
axes[0].plot(fpr_l, tpr_l, color='#2CA02C', lw=2.0, linestyle='-.', label=f'Nested LASSO (AUC={auc_lasso:.3f} [{low_l:.2f}-{high_l:.2f}])')
axes[0].plot(fpr_r, tpr_r, color='#1F77B4', lw=2.0, linestyle=':', label=f'Random Forest (AUC={auc_rf:.3f} [{low_r:.2f}-{high_r:.2f}])')
axes[0].plot([0, 1], [0, 1], color='gray', linestyle='--', lw=1)
axes[0].set_title("A. Leakage-Free Nested CV ROC (GSE36791)", fontsize=11, fontweight='bold')
axes[0].set_xlabel("1 - Specificity (False Positive Rate)", fontsize=10)
axes[0].set_ylabel("Sensitivity (True Positive Rate)", fontsize=10)
axes[0].legend(loc="lower right", fontsize=8.5, frameon=True)

# Panel B: Calibration Curve (Reliability Diagram)
prob_true, prob_pred = calibration_curve(y, mean_oof_acsl1, n_bins=6, strategy='quantile')
axes[1].plot(prob_pred, prob_true, marker='o', linewidth=2, color='#D62728', label=f'ACSL1 OOF (Brier={brier_acsl1:.3f})')
axes[1].plot([0, 1], [0, 1], linestyle='--', color='gray', label='Perfect Calibration')
axes[1].set_title("B. Out-of-Fold Probability Calibration", fontsize=11, fontweight='bold')
axes[1].set_xlabel("Mean Predicted Rupture Probability", fontsize=10)
axes[1].set_ylabel("Observed Fraction of Ruptured IA", fontsize=10)
axes[1].legend(loc="upper left", fontsize=9, frameon=True)

# Panel C: Feature Selection Stability Across 100 Nested Folds
sns.barplot(
    x=lasso_selection_counts.values,
    y=lasso_selection_counts.index,
    ax=axes[2],
    palette="magma",
    hue=lasso_selection_counts.index,
    legend=False
)
axes[2].set_xlim(0, 105)
axes[2].set_title("C. LASSO Selection Stability (100 Folds)", fontsize=11, fontweight='bold')
axes[2].set_xlabel("Selection Frequency (% of Folds)", fontsize=10)
axes[2].set_ylabel("Candidate Ferroptosis Genes", fontsize=10)

plt.tight_layout()
fig4_path = os.path.join(RES_DIR, "Fig4_NestedCV_Calibration_Audit.png")
plt.savefig(fig4_path, dpi=300)
print(f"\nSaved publication-ready Figure 4 to: {fig4_path}")
plt.show()