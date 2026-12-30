import os
import GEOparse
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests
from sklearn.metrics import roc_curve, auc
import matplotlib.pyplot as plt
import seaborn as sns

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "geo_data")
RES_DIR = os.path.join(BASE_DIR, "results")
os.makedirs(RES_DIR, exist_ok=True)

local_file = os.path.join(DATA_DIR, "GSE13353_family.soft.gz")
if not os.path.exists(local_file):
    raise FileNotFoundError(f"Missing {local_file}. Download GSE13353 first.")

gse = GEOparse.get_GEO(filepath=local_file, silent=True)

# Explicit verified GSM-to-group mapping for GSE13353 (11 ruptured, 8 unruptured)
EXPLICIT_GSM_LABELS = {
    "GSM337102": 1, "GSM337103": 1, "GSM337104": 1, "GSM337105": 1, "GSM337106": 1,
    "GSM337109": 1, "GSM337116": 1, "GSM337117": 1, "GSM337118": 1, "GSM337119": 1,
    "GSM337120": 1,
    "GSM337107": 0, "GSM337108": 0, "GSM337110": 0, "GSM337111": 0,
    "GSM337112": 0, "GSM337113": 0, "GSM337114": 0, "GSM337115": 0,
}

gpl_id = list(gse.gpls.keys())[0]
gpl_table = gse.gpls[gpl_id].table
gpl_clean = gpl_table[["ID", "Gene Symbol"]].dropna().copy()
gpl_clean["Gene_Symbol"] = gpl_clean["Gene Symbol"].astype(str).apply(lambda x: x.split(" /// ")[0].strip())
gpl_clean = gpl_clean[(gpl_clean["Gene_Symbol"] != "") & (gpl_clean["Gene_Symbol"] != "---")]

expr = gse.pivot_samples("VALUE")
common_probes = expr.index.intersection(gpl_clean["ID"])
expr = expr.loc[common_probes]
expr["Gene_Symbol"] = gpl_clean.set_index("ID").loc[common_probes, "Gene_Symbol"]
gene_expr = expr.groupby("Gene_Symbol").mean()

raw_max = gene_expr.max().max()
if raw_max > 50:
    print(f"[GSE13353] Linear scale detected (max={raw_max:.2f}). Applying log2(x + 1).")
    gene_expr = np.log2(gene_expr.clip(lower=0) + 1)
else:
    print(f"[GSE13353] Already log2-scaled (max={raw_max:.2f}). No transform applied.")

valid_samples = [s for s in EXPLICIT_GSM_LABELS if s in gene_expr.columns]
y_tissue = pd.Series({s: EXPLICIT_GSM_LABELS[s] for s in valid_samples}, dtype=int)
print(f"Verified samples: {len(valid_samples)} (Ruptured={y_tissue.sum()}, Unruptured={(y_tissue == 0).sum()})")

def bootstrap_auc_ci(y_true, scores, n_boot=1000, seed=42):
    rng = np.random.RandomState(seed)
    point_auc = auc(*roc_curve(y_true, scores)[:2])
    boots = []
    for _ in range(n_boot):
        idx = rng.randint(0, len(y_true), len(y_true))
        if len(np.unique(y_true[idx])) < 2:
            continue
        boots.append(auc(*roc_curve(y_true[idx], scores[idx])[:2]))
    return point_auc, np.percentile(boots, 2.5), np.percentile(boots, 97.5), len(boots)

candidate_genes = ["ACSL1", "SLC2A3", "PGD", "TLR4", "PEBP1", "LCN2", "SLC40A1"]
tissue_results = []

for g in candidate_genes:
    r_vals = gene_expr.loc[g, y_tissue[y_tissue == 1].index]
    u_vals = gene_expr.loc[g, y_tissue[y_tissue == 0].index]
    _, p_val = stats.ttest_ind(r_vals, u_vals, equal_var=False)
    log2_fc = r_vals.mean() - u_vals.mean()
    direction = -1 if g == "PEBP1" else 1
    t_auc, ci_low, ci_high, n_valid = bootstrap_auc_ci(y_tissue.values, direction * gene_expr.loc[g, valid_samples].values)
    tissue_results.append({
        "Gene": g,
        "Tissue_log2FC": log2_fc,
        "Tissue_P_Value": p_val,
        "Tissue_AUC": t_auc,
        "AUC_95CI_Low": ci_low,
        "AUC_95CI_High": ci_high,
        "Valid_Bootstraps": n_valid,
        "Mean_Ruptured_Wall": r_vals.mean(),
        "Mean_Unruptured_Wall": u_vals.mean()
    })

res_tissue_df = pd.DataFrame(tissue_results)
res_tissue_df["Tissue_FDR"] = multipletests(res_tissue_df["Tissue_P_Value"], method="fdr_bh")[1]
res_tissue_df.to_csv(os.path.join(RES_DIR, "V4_GSE13353_Tissue_Validation.csv"), index=False)

print("\nV4 ANEURYSM WALL TISSUE VALIDATION (GSE13353):")
print(res_tissue_df[["Gene", "Tissue_log2FC", "Tissue_P_Value", "Tissue_FDR", "Tissue_AUC", "AUC_95CI_Low", "AUC_95CI_High", "Valid_Bootstraps"]].to_string(index=False))

sig_genes = ["ACSL1", "SLC2A3", "PGD", "TLR4", "PEBP1"]
fig, axes = plt.subplots(1, 5, figsize=(18, 4.3))
group_names = y_tissue.map({0: "Unruptured\nIA Wall", 1: "Ruptured\nIA Wall"})

for idx, g in enumerate(sig_genes):
    df_p = pd.DataFrame({"Group": group_names.values, "Expression": gene_expr.loc[g, valid_samples].values})
    sns.boxplot(data=df_p, x="Group", y="Expression", ax=axes[idx], palette=["#1F77B4", "#D62728"], hue="Group", legend=False, width=0.5)
    sns.stripplot(data=df_p, x="Group", y="Expression", ax=axes[idx], color="black", size=5, jitter=True, alpha=0.7)
    row_info = res_tissue_df[res_tissue_df["Gene"] == g].iloc[0]
    axes[idx].set_title(f"{g}\n(FDR={row_info['Tissue_FDR']:.3f}, AUC={row_info['Tissue_AUC']:.2f})", fontsize=10, fontweight="bold")
    axes[idx].set_xlabel("")
    axes[idx].set_ylabel("Log2 Expression" if idx == 0 else "")

plt.tight_layout()
fig5_path = os.path.join(RES_DIR, "Fig5_V4_Tissue_Validation.png")
plt.savefig(fig5_path, dpi=300)
print(f"\nSaved V4 Figure 5 to: {fig5_path}")
plt.show()