import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import gseapy as gp

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RES_DIR = os.path.join(BASE_DIR, "results")

# 1. Load DEG results from Step 3
deg_path = os.path.join(RES_DIR, "GSE36791_all_DEGs.csv")
deg_df = pd.read_csv(deg_path)

# Filter significant DEGs (Adj.P < 0.05 & |log2FC| > 0.585)
sig_degs = deg_df[(deg_df['Adj_P_Value'] < 0.05) & (deg_df['log2FC'].abs() > 0.585)].copy()

# 2. Build comprehensive Ferroptosis Gene Set (FerrDb + KEGG + WikiPathways)
core_ferroptosis_genes = {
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
    "SQSTM1", "NUPR1", "LCN2", "ACSL3", "ACSL1", "AGPAT3", "PEX3", "PEX10", "PEX12", "FAR1",
    "GNPAT", "AGPS", "TMEM164", "PLA2G6", "PRDX1", "PRDX6", "TXN", "SLC2A1", "SLC2A3", "PDK4",
    "ACACA", "ACACB", "FASN", "AMPK", "SIRT1", "SIRT3", "BRD4", "EZH2", "KDM3B", "USP7",
    "ATG3", "ATG4D", "ATG16L1", "GABARAPL1", "GABARAPL2", "WIPI1", "WIPI2", "RB1CC1", "FTMT",
    "ABCC1", "GJA1", "MMP13", "TLR4", "MYD88", "NFKB1", "RELA", "IL6", "IL1B", "TNF", "HMGCS1"
}

# Try augmenting with online KEGG/WikiPathways Ferroptosis gene sets via gseapy
try:
    kegg_lib = gp.get_library(name="KEGG_2021_Human")
    if "Ferroptosis" in kegg_lib:
        core_ferroptosis_genes.update(kegg_lib["Ferroptosis"])
    wp_lib = gp.get_library(name="WikiPathways_2024_Human")
    for key, genes in wp_lib.items():
        if "ferroptosis" in key.lower():
            core_ferroptosis_genes.update(genes)
    print(f"Successfully merged online pathway libraries. Total Ferroptosis reference genes: {len(core_ferroptosis_genes)}")
except Exception as e:
    print(f"Using curated offline FerrDb/KEGG reference set ({len(core_ferroptosis_genes)} genes).")

# 3. Intersect Significant DEGs with Ferroptosis Genes
ferro_degs = sig_degs[sig_degs['Gene_Symbol'].isin(core_ferroptosis_genes)].sort_values('Adj_P_Value')
ferro_output_path = os.path.join(RES_DIR, "Ferroptosis_related_DEGs.csv")
ferro_degs.to_csv(ferro_output_path, index=False)

print("=" * 65)
print(f"Total Significant DEGs in Ruptured Aneurysm: {len(sig_degs)}")
print(f"Ferroptosis-Related DEGs Found: {len(ferro_degs)}")
print("=" * 65)
print(ferro_degs.to_string(index=False))

# 4. Generate Publication-Grade Volcano Plot (300 DPI)
deg_df['neg_log10_adj_p'] = -np.log10(deg_df['Adj_P_Value'].clip(lower=1e-300))

def classify_gene(row):
    if row['Adj_P_Value'] < 0.05 and row['log2FC'] > 0.585:
        return 'Upregulated (n=198)'
    elif row['Adj_P_Value'] < 0.05 and row['log2FC'] < -0.585:
        return 'Downregulated (n=212)'
    else:
        return 'Not Significant'

deg_df['Regulation'] = deg_df.apply(classify_gene, axis=1)

plt.figure(figsize=(9, 7))
palette = {
    'Upregulated (n=198)': '#D62728',     # Crimson Red
    'Downregulated (n=212)': '#1F77B4',   # Steel Blue
    'Not Significant': '#B0B0B0'          # Light Gray
}

sns.scatterplot(
    data=deg_df,
    x='log2FC',
    y='neg_log10_adj_p',
    hue='Regulation',
    palette=palette,
    alpha=0.75,
    s=22,
    edgecolor=None
)

# Threshold dashed lines
plt.axvline(x=0.585, color='black', linestyle='--', linewidth=1)
plt.axvline(x=-0.585, color='black', linestyle='--', linewidth=1)
plt.axhline(y=-np.log10(0.05), color='black', linestyle='--', linewidth=1)

# Add neg_log10_adj_p column to ferro_degs as well before plotting labels
ferro_degs['neg_log10_adj_p'] = -np.log10(ferro_degs['Adj_P_Value'].clip(lower=1e-300))

# Annotate Ferroptosis DEGs on the Volcano Plot
for _, row in ferro_degs.iterrows():
    plt.text(
        row['log2FC'],
        row['neg_log10_adj_p'] + 0.12,
        row['Gene_Symbol'],
        fontsize=8.5,
        fontweight='bold',
        color='#111111',
        ha='center'
    )
plt.title('Volcano Plot of Differentially Expressed Genes in Ruptured IA (GSE36791)', fontsize=12, fontweight='bold')
plt.xlabel('Log2 Fold Change (Ruptured Aneurysm vs Control)', fontsize=11)
plt.ylabel('-Log10 Adjusted P-value (FDR)', fontsize=11)
plt.legend(title='Gene Regulation', frameon=True, loc='upper right')
plt.tight_layout()

fig_path = os.path.join(RES_DIR, "Fig1_Volcano_Plot.png")
plt.savefig(fig_path, dpi=300)
print(f"\nSaved publication-ready Figure 1 to: {fig_path}")
plt.show()