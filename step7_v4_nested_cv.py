import os
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.exceptions import ConvergenceWarning
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold, GridSearchCV, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.calibration import calibration_curve
from sklearn.metrics import roc_curve, auc, brier_score_loss

warnings.filterwarnings("ignore", category=ConvergenceWarning)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROC_DIR = os.path.join(BASE_DIR, "processed_data")
RES_DIR = os.path.join(BASE_DIR, "results")
os.makedirs(RES_DIR, exist_ok=True)

# 1. Load cleaned matrices and phenotypes
expr_disc = pd.read_csv(os.path.join(PROC_DIR, "GSE36791_clean_expr.csv"), index_col=0)
pheno_disc = pd.read_csv(os.path.join(PROC_DIR, "GSE36791_pheno.csv"), index_col=0)

expr_val = pd.read_csv(os.path.join(PROC_DIR, "GSE73378_clean_expr.csv"), index_col=0)
pheno_val = pd.read_csv(os.path.join(PROC_DIR, "GSE73378_pheno.csv"), index_col=0)

pheno_disc["Is_Ruptured"] = (pheno_disc["Group"] == "Ruptured Aneurysm").astype(int)

# 2. Prior-knowledge independent Ferroptosis gene set (no peeking at GSE36791 labels)
independent_ferroptosis_genes = sorted(list({
    "GPX4", "ACSL4", "SLC7A11", "NFE2L2", "PTGS2", "TFRC", "FTH1", "FTL", "HMOX1", "HMOX2",
    "SAT1", "ALOX5", "ALOX12", "ALOX15", "ALOX15B", "ALOXE3", "LPCAT3", "GSS", "GCLC", "GCLM",
    "SLC3A2", "VDAC2", "VDAC3", "TP53", "BECN1", "NCOA4", "STEAP3", "CP", "TF", "SLC40A1",
    "DPP4", "NOX1", "NOX4", "CYBB", "G6PD", "PGD", "AKR1C1", "AKR1C2", "AKR1C3", "KEAP1",
    "SQSTM1", "ATF4", "CHAC1", "HSPA5", "FANCD2", "CBS", "CTH", "CISD1", "CISD2", "MT1G",
    "CDKN1A", "BAP1", "OTUB1", "MBOAT1", "MBOAT2", "AIFM2", "DHODH", "GCH1", "POR", "CYB5R1",
    "PROM2", "ZEB1", "YAP1", "WWTR1", "MAPK8", "MAPK14", "PRKAA1", "PRKAA2", "ULK1", "ATG5",
    "ATG7", "MAP1LC3B", "IREB2", "ACO1", "FDFT1", "HMGCR", "SQLE", "TXNRD1", "GSR", "GLRX5",
    "NFS1", "ISCU", "FXN", "ABCB7", "SLC11A2", "SLC39A14", "SLC39A8", "LTF", "HEPH", "FADS1",
    "FADS2", "ELOVL5", "SCD", "PEBP1", "CARS1", "GOT1", "GLS2", "SLC1A5", "SLC38A1", "MTOR",
    "PIK3CA", "AKT1", "KRAS", "HRAS", "NRAS", "EGFR", "STAT3", "HIF1A", "EPAS1", "ARNTL",
    "NUPR1", "LCN2", "ACSL3", "ACSL1", "AGPAT3", "PEX3", "PEX10", "PEX12", "FAR1",
    "GNPAT", "AGPS", "TMEM164", "PLA2G6", "PRDX1", "PRDX6", "TXN", "SLC2A1", "SLC2A3", "PDK4",
    "ACACA", "ACACB", "FASN", "SIRT1", "SIRT3", "BRD4", "EZH2", "KDM3B", "USP7",
    "ATG3", "ATG4D", "ATG16L1", "GABARAPL1", "GABARAPL2", "WIPI1", "WIPI2", "RB1CC1", "FTMT",
    "ABCC1", "GJA1", "MMP13", "TLR4", "MYD88", "NFKB1", "RELA", "IL6", "IL1B", "TNF", "HMGCS1"
}))

candidate_pool = [g for g in independent_ferroptosis_genes if g in expr_disc.index and g in expr_val.index]
print("=" * 74)
print(f"V4 STRICT NESTED CV ON PRIOR-KNOWLEDGE FERROPTOSIS POOL (n={len(candidate_pool)} genes)")
print("=" * 74)

X_all = expr_disc.loc[candidate_pool].T.values
y_all = pheno_disc.loc[expr_disc.columns, "Is_Ruptured"].values

n_splits = 5
n_repeats = 20
rskf = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=42)
param_grid = {"clf__C": np.logspace(-3, 2, 15)}

oof_probs_lasso = np.zeros((n_repeats, len(y_all)))
oof_preds_lasso = np.zeros((n_repeats, len(y_all)), dtype=int)
oof_probs_rf = np.zeros((n_repeats, len(y_all)))
oof_probs_acsl1 = np.zeros((n_repeats, len(y_all)))
oof_preds_acsl1 = np.zeros((n_repeats, len(y_all)), dtype=int)

feature_counts = pd.Series(0, index=candidate_pool)
acsl1_idx = candidate_pool.index("ACSL1")

for split_idx, (train_idx, test_idx) in enumerate(rskf.split(X_all, y_all)):
    rep = split_idx // n_splits
    if split_idx % n_splits == 0:
        print(f"Running repeat {rep + 1}/{n_repeats}...")

    X_tr, y_tr = X_all[train_idx], y_all[train_idx]
    X_te = X_all[test_idx]
    inner_cv = StratifiedKFold(n_splits=4, shuffle=True, random_state=42 + split_idx)

    # 1. Nested LASSO: Pipeline INSIDE GridSearchCV (scaling strictly inside each inner fold)
    inner_pipe_lasso = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(penalty="l1", solver="liblinear", max_iter=2000, random_state=42))
    ])
    search_lasso = GridSearchCV(
        estimator=inner_pipe_lasso,
        param_grid=param_grid,
        cv=inner_cv,
        scoring="roc_auc",
        refit=True
    )
    search_lasso.fit(X_tr, y_tr)
    prob_te_lasso = search_lasso.predict_proba(X_te)[:, 1]
    oof_probs_lasso[rep, test_idx] = prob_te_lasso

    # Inner OOF threshold (no in-sample optimism)
    best_c = search_lasso.best_params_["clf__C"]
    best_pipe_lasso = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(penalty="l1", C=best_c, solver="liblinear", max_iter=2000, random_state=42))
    ])
    inner_oof_lasso = cross_val_predict(
        best_pipe_lasso, X_tr, y_tr, cv=inner_cv, method="predict_proba"
    )[:, 1]
    fpr_in, tpr_in, th_in = roc_curve(y_tr, inner_oof_lasso)
    best_th_lasso = th_in[np.argmax(tpr_in - fpr_in)]
    oof_preds_lasso[rep, test_idx] = (prob_te_lasso >= best_th_lasso).astype(int)

    coefs = search_lasso.best_estimator_.named_steps["clf"].coef_[0]
    feature_counts[np.abs(coefs) > 1e-4] += 1

    # 2. Random Forest with Scaler inside Pipeline
    pipe_rf = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", RandomForestClassifier(n_estimators=300, max_depth=3, random_state=42))
    ])
    pipe_rf.fit(X_tr, y_tr)
    oof_probs_rf[rep, test_idx] = pipe_rf.predict_proba(X_te)[:, 1]

    # 3. Single-gene ACSL1 benchmark with Inner OOF threshold
    pipe_acsl1 = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(random_state=42))
    ])
    pipe_acsl1.fit(X_tr[:, [acsl1_idx]], y_tr)
    prob_te_a = pipe_acsl1.predict_proba(X_te[:, [acsl1_idx]])[:, 1]
    oof_probs_acsl1[rep, test_idx] = prob_te_a

    inner_oof_a = cross_val_predict(
        pipe_acsl1, X_tr[:, [acsl1_idx]], y_tr, cv=inner_cv, method="predict_proba"
    )[:, 1]
    fpr_ia, tpr_ia, th_ia = roc_curve(y_tr, inner_oof_a)
    best_th_a = th_ia[np.argmax(tpr_ia - fpr_ia)]
    oof_preds_acsl1[rep, test_idx] = (prob_te_a >= best_th_a).astype(int)

# Repeat-level AUCs
rep_aucs_lasso = [auc(*roc_curve(y_all, oof_probs_lasso[r])[:2]) for r in range(n_repeats)]
rep_aucs_rf = [auc(*roc_curve(y_all, oof_probs_rf[r])[:2]) for r in range(n_repeats)]
rep_aucs_acsl1 = [auc(*roc_curve(y_all, oof_probs_acsl1[r])[:2]) for r in range(n_repeats)]

# Patient-level conditional bootstrap CI on pooled OOF predictions
def bootstrap_auc_ci(y_true, y_prob, n_boot=1000, seed=42):
    rng = np.random.RandomState(seed)
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    point_auc = auc(fpr, tpr)
    boot_aucs = []
    for _ in range(n_boot):
        idx = rng.randint(0, len(y_true), len(y_true))
        if len(np.unique(y_true[idx])) < 2:
            continue
        boot_aucs.append(auc(*roc_curve(y_true[idx], y_prob[idx])[:2]))
    return point_auc, np.percentile(boot_aucs, 2.5), np.percentile(boot_aucs, 97.5), len(boot_aucs), fpr, tpr

mean_oof_lasso = oof_probs_lasso.mean(axis=0)
mean_oof_rf = oof_probs_rf.mean(axis=0)
mean_oof_acsl1 = oof_probs_acsl1.mean(axis=0)

auc_l, low_l, high_l, nb_l, fpr_l, tpr_l = bootstrap_auc_ci(y_all, mean_oof_lasso)
auc_r, low_r, high_r, nb_r, fpr_r, tpr_r = bootstrap_auc_ci(y_all, mean_oof_rf)
auc_a, low_a, high_a, nb_a, fpr_a, tpr_a = bootstrap_auc_ci(y_all, mean_oof_acsl1)

brier_l = brier_score_loss(y_all, mean_oof_lasso)
brier_r = brier_score_loss(y_all, mean_oof_rf)
brier_a = brier_score_loss(y_all, mean_oof_acsl1)

sens_lasso = (oof_preds_lasso[:, y_all == 1] == 1).mean()
spec_lasso = (oof_preds_lasso[:, y_all == 0] == 0).mean()
sens_acsl1 = (oof_preds_acsl1[:, y_all == 1] == 1).mean()
spec_acsl1 = (oof_preds_acsl1[:, y_all == 0] == 0).mean()

# Frozen full-pool LASSO on Convalescent Cohort (GSE73378, >=2 yrs post-aSAH)
X_val_all = expr_val.loc[candidate_pool].T.values
y_val = (pheno_val.loc[expr_val.columns, "Group"] == "CASE").astype(int).values

final_inner_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
final_search = GridSearchCV(
    estimator=Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(penalty="l1", solver="liblinear", max_iter=2000, random_state=42))
    ]),
    param_grid=param_grid,
    cv=final_inner_cv,
    scoring="roc_auc",
    refit=True
)
final_search.fit(X_all, y_all)
val_prob_lasso = final_search.predict_proba(X_val_all)[:, 1]
v_auc_l, v_low_l, v_high_l, v_nb, _, _ = bootstrap_auc_ci(y_val, val_prob_lasso)

# Save metrics CSV
metrics_df = pd.DataFrame([
    {
        "Model": "Full-Pool Random Forest",
        "Pooled_OOF_AUC": auc_r,
        "CI_95_Low": low_r,
        "CI_95_High": high_r,
        "Valid_Bootstraps": nb_r,
        "Repeat_Mean_AUC": np.mean(rep_aucs_rf),
        "Repeat_SD_AUC": np.std(rep_aucs_rf),
        "Brier_Score": brier_r,
        "InnerOOF_Sens": np.nan,
        "InnerOOF_Spec": np.nan
    },
    {
        "Model": "Single-Gene ACSL1",
        "Pooled_OOF_AUC": auc_a,
        "CI_95_Low": low_a,
        "CI_95_High": high_a,
        "Valid_Bootstraps": nb_a,
        "Repeat_Mean_AUC": np.mean(rep_aucs_acsl1),
        "Repeat_SD_AUC": np.std(rep_aucs_acsl1),
        "Brier_Score": brier_a,
        "InnerOOF_Sens": sens_acsl1,
        "InnerOOF_Spec": spec_acsl1
    },
    {
        "Model": "Full-Pool Nested LASSO (GridSearchCV)",
        "Pooled_OOF_AUC": auc_l,
        "CI_95_Low": low_l,
        "CI_95_High": high_l,
        "Valid_Bootstraps": nb_l,
        "Repeat_Mean_AUC": np.mean(rep_aucs_lasso),
        "Repeat_SD_AUC": np.std(rep_aucs_lasso),
        "Brier_Score": brier_l,
        "InnerOOF_Sens": sens_lasso,
        "InnerOOF_Spec": spec_lasso
    },
    {
        "Model": "Frozen LASSO -> GSE73378 (Convalescent, n=210)",
        "Pooled_OOF_AUC": v_auc_l,
        "CI_95_Low": v_low_l,
        "CI_95_High": v_high_l,
        "Valid_Bootstraps": v_nb,
        "Repeat_Mean_AUC": np.nan,
        "Repeat_SD_AUC": np.nan,
        "Brier_Score": np.nan,
        "InnerOOF_Sens": np.nan,
        "InnerOOF_Spec": np.nan
    }
])
metrics_df.to_csv(os.path.join(RES_DIR, "V4_NestedCV_Metrics.csv"), index=False)

top_selected = feature_counts[feature_counts > 0].sort_values(ascending=False)
top_selected.to_csv(os.path.join(RES_DIR, "V4_LASSO_Feature_Stability.csv"), header=["Selection_Count_of_100"])

print("\nTop 10 Ferroptosis Genes Selected Across 100 Strict Nested LASSO Folds:")
print(top_selected.head(10).to_string())
print("\nV4 Metrics Summary:")
print(metrics_df.to_string(index=False))

# Generate V4 Figure 4
fig, axes = plt.subplots(1, 3, figsize=(16.5, 5))

axes[0].plot(fpr_l, tpr_l, color="#2CA02C", lw=2.2, label=f"Nested LASSO (AUC={auc_l:.3f} [{low_l:.2f}-{high_l:.2f}])")
axes[0].plot(fpr_a, tpr_a, color="#D62728", lw=2.0, linestyle="--", label=f"ACSL1 Alone (AUC={auc_a:.3f} [{low_a:.2f}-{high_a:.2f}])")
axes[0].plot(fpr_r, tpr_r, color="#1F77B4", lw=2.0, linestyle=":", label=f"Random Forest (AUC={auc_r:.3f} [{low_r:.2f}-{high_r:.2f}])")
axes[0].plot([0, 1], [0, 1], color="gray", linestyle="--", lw=1)
axes[0].set_title(f"A. Strict Nested CV ROC ({len(candidate_pool)} Ferroptosis Genes)", fontsize=10.5, fontweight="bold")
axes[0].set_xlabel("1 - Specificity (False Positive Rate)", fontsize=10)
axes[0].set_ylabel("Sensitivity (True Positive Rate)", fontsize=10)
axes[0].legend(loc="lower right", fontsize=8.5, frameon=True)

prob_true_l, prob_pred_l = calibration_curve(y_all, mean_oof_lasso, n_bins=6, strategy="quantile")
prob_true_r, prob_pred_r = calibration_curve(y_all, mean_oof_rf, n_bins=6, strategy="quantile")
axes[1].plot(prob_pred_l, prob_true_l, marker="o", lw=2, color="#2CA02C", label=f"Nested LASSO (Brier={brier_l:.3f})")
axes[1].plot(prob_pred_r, prob_true_r, marker="s", lw=1.8, color="#1F77B4", linestyle=":", label=f"Random Forest (Brier={brier_r:.3f})")
axes[1].plot([0, 1], [0, 1], linestyle="--", color="gray", label="Perfect Calibration")
axes[1].set_title("B. Out-of-Fold Probability Calibration", fontsize=10.5, fontweight="bold")
axes[1].set_xlabel("Mean Predicted Probability", fontsize=10)
axes[1].set_ylabel("Observed Ruptured IA Fraction", fontsize=10)
axes[1].legend(loc="upper left", fontsize=8.5, frameon=True)

top8 = top_selected.head(8)
sns.barplot(x=top8.values, y=top8.index, ax=axes[2], palette="viridis", hue=top8.index, legend=False)
axes[2].set_xlim(0, 105)
axes[2].set_title("C. Unbiased Feature Stability (100 Strict Folds)", fontsize=10.5, fontweight="bold")
axes[2].set_xlabel("Selection Frequency (% of Folds)", fontsize=10)
axes[2].set_ylabel("Ferroptosis Genes", fontsize=10)

plt.tight_layout()
fig4_path = os.path.join(RES_DIR, "Fig4_V4_NestedCV_Calibration.png")
plt.savefig(fig4_path, dpi=300)
print(f"\nSaved V4 Figure 4 to: {fig4_path}")
plt.show()