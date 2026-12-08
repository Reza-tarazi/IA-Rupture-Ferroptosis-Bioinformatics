import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
import gseapy as gp

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROC_DIR = os.path.join(BASE_DIR, "processed_data")
RES_DIR = os.path.join(BASE_DIR, "results")

# 1. Load data
deg_df = pd.read_csv(os.path.join(RES_DIR, "GSE36791_all_DEGs.csv"))
sig_degs = deg_df[(deg_df['Adj_P_Value'] < 0.05) & (deg_df['log2FC'].abs() > 0.585)]

expr_disc = pd.read_csv(os.path.join(PROC_DIR, "GSE36791_clean_expr.csv"), index_col=0)
pheno_disc = pd.read_csv(os.path.join(PROC_DIR, "GSE36791_pheno.csv"), index_col=0)

key_genes = ['ACSL1', 'SLC2A3', 'SLC40A1', 'TLR4', 'LCN2']

# 2. Functional Enrichment Analysis (GO Biological Process & KEGG Pathways)
print("=" * 65)
print("Running GO & KEGG Functional Enrichment Analysis on 410 DEGs...")

enr = gp.enrichr(
    gene_list=sig_degs['Gene_Symbol'].tolist(),
    gene_sets=['GO_Biological_Process_2023', 'KEGG_2021_Human'],
    organism='human',
    outdir=None
)

enr_res = enr.results
enr_sig = enr_res[enr_res['Adjusted P-value'] < 0.05].sort_values('Adjusted P-value')
enr_sig.to_csv(os.path.join(RES_DIR, "GO_KEGG_Enrichment_Results.csv"), index=False)

print(f"Total significantly enriched pathways (Adj.P < 0.05): {len(enr_sig)}")
print("\nTop 10 Enriched Pathways / Biological Processes:")
print(enr_sig[['Gene_set', 'Term', 'Overlap', 'Adjusted P-value']].head(10).to_string(index=False))

# 3. Generate Figure 3: Panel A (Enrichment Dotplot) + Panel B (Biomarker Heatmap)
fig = plt.figure(figsize=(15, 6.5))
gs = fig.add_gridspec(1, 2, width_ratios=[1.15, 1.0])

# Panel A: Top 10 Enriched Terms Dotplot
ax1 = fig.add_subplot(gs[0])
top_terms = enr_sig.head(10).copy()
top_terms['neg_log10_p'] = -np.log10(top_terms['Adjusted P-value'])
top_terms['Gene_Count'] = top_terms['Overlap'].apply(lambda x: int(x.split('/')[0]))
# Shorten long GO term names for clean publication layout
top_terms['Short_Term'] = top_terms['Term'].apply(lambda t: t.split(' (GO:')[0][:48])

scatter = ax1.scatter(
    x=top_terms['neg_log10_p'],
    y=top_terms['Short_Term'],
    s=top_terms['Gene_Count'] * 12,
    c=top_terms['neg_log10_p'],
    cmap='YlOrRd',
    edgecolors='black',
    linewidth=0.8
)
ax1.invert_yaxis()
ax1.set_title("A. Top Enriched GO & KEGG Pathways", fontsize=11.5, fontweight='bold')
ax1.set_xlabel("-Log10 Adjusted P-value (FDR)", fontsize=10)
cbar = plt.colorbar(scatter, ax=ax1, pad=0.02)
cbar.set_label("-Log10 FDR", fontsize=9)

# Panel B: Z-Score Expression Heatmap of the 5 Key Ferroptosis Biomarkers
ax2 = fig.add_subplot(gs[1])

# Order samples by clinical group (Control vs Ruptured Aneurysm)
ordered_pheno = pheno_disc.sort_values('Group')
expr_sub = expr_disc.loc[key_genes, ordered_pheno.index]

# Row-wise Z-score normalization for visualization
scaler = StandardScaler()
expr_z = pd.DataFrame(
    scaler.fit_transform(expr_sub.T).T,
    index=key_genes,
    columns=ordered_pheno.index
)

sns.heatmap(
    expr_z,
    cmap='RdBu_r',
    center=0,
    vmin=-2,
    vmax=2,
    xticklabels=False,
    yticklabels=True,
    cbar_kws={'label': 'Row Z-Score'},
    ax=ax2
)

# Add vertical divider line separating Control (n=18) and Ruptured IA (n=43)
n_ctrl = (ordered_pheno['Group'] == 'Control').sum()
ax2.axvline(x=n_ctrl, color='black', linewidth=2)
ax2.text(n_ctrl / 2, -0.15, f"Control (n={n_ctrl})", ha='center', va='bottom', fontsize=9.5, fontweight='bold', color='#1F77B4')
ax2.text(n_ctrl + (len(ordered_pheno) - n_ctrl) / 2, -0.15, f"Ruptured IA (n={len(ordered_pheno) - n_ctrl})", ha='center', va='bottom', fontsize=9.5, fontweight='bold', color='#D62728')
ax2.set_title("B. Peripheral Blood Expression Heatmap", fontsize=11.5, fontweight='bold', pad=32)
ax2.set_ylabel("Ferroptosis Biomarkers", fontsize=10)

plt.subplots_adjust(wspace=0.38)
fig3_path = os.path.join(RES_DIR, "Fig3_Enrichment_and_Heatmap.png")
plt.savefig(fig3_path, dpi=300, bbox_inches='tight')
print(f"\nSaved publication-ready Figure 3 to: {fig3_path}")
plt.show()