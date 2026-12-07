import os
import GEOparse
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "geo_data")
PROC_DIR = os.path.join(BASE_DIR, "processed_data")
RES_DIR = os.path.join(BASE_DIR, "results")

os.makedirs(PROC_DIR, exist_ok=True)
os.makedirs(RES_DIR, exist_ok=True)

def process_dataset(gse_id, group_col):
    print("=" * 65)
    print(f"Processing {gse_id}...")
    local_file = os.path.join(DATA_DIR, f"{gse_id}_family.soft.gz")
    gse = GEOparse.get_GEO(filepath=local_file, silent=True)

    # 1. Extract phenotype and expression matrix
    pheno = gse.phenotype_data[[group_col, 'characteristics_ch1.1.Sex']].copy()
    pheno.columns = ['Group', 'Sex']
    expr = gse.pivot_samples('VALUE')

    # Align patient order between pheno and expr
    common_samples = pheno.index.intersection(expr.columns)
    pheno = pheno.loc[common_samples]
    expr = expr[common_samples]

    # 2. Map Probe IDs to Official Human Gene Symbols (GPL10558)
    gpl_id = list(gse.gpls.keys())[0]
    gpl_table = gse.gpls[gpl_id].table[['ID', 'Symbol', 'Entrez_Gene_ID']].dropna(subset=['Symbol'])
    
    # Keep only valid human genes (must have a valid Entrez_Gene_ID; removes phage_lambda_genome etc.)
    gpl_table = gpl_table[gpl_table['Entrez_Gene_ID'].notna()]
    gpl_table['Symbol'] = gpl_table['Symbol'].astype(str).str.strip()
    gpl_table = gpl_table[gpl_table['Symbol'] != '']

    probe_to_gene = gpl_table.set_index('ID')['Symbol']
    expr = expr.loc[expr.index.intersection(probe_to_gene.index)]
    expr['Gene_Symbol'] = probe_to_gene.loc[expr.index]

    # Collapse duplicate probes per gene using Mean
    gene_expr = expr.groupby('Gene_Symbol').mean()

    # 3. Check if log2 transformation is needed
    if gene_expr.max().max() > 50:
        print(f"[{gse_id}] Raw scale detected (max={gene_expr.max().max():.1f}). Applying log2(x + 1)...")
        # Shift if negative values exist before log2
        min_val = gene_expr.min().min()
        if min_val < 0:
            gene_expr = gene_expr - min_val
        gene_expr = np.log2(gene_expr + 1)
    else:
        print(f"[{gse_id}] Data is already in log2 scale (max={gene_expr.max().max():.2f}).")

    # Save cleaned files
    gene_expr.to_csv(os.path.join(PROC_DIR, f"{gse_id}_clean_expr.csv"))
    pheno.to_csv(os.path.join(PROC_DIR, f"{gse_id}_pheno.csv"))
    print(f"[{gse_id}] Saved clean matrix: {gene_expr.shape[0]} unique human genes x {gene_expr.shape[1]} samples.")
    return gene_expr, pheno

# Process both Discovery and Validation cohorts
expr_36791, pheno_36791 = process_dataset("GSE36791", "characteristics_ch1.0.group")
expr_73378, pheno_73378 = process_dataset("GSE73378", "characteristics_ch1.0.disease status")

# 4. Differential Expression Analysis (DEGs) on Discovery Cohort (GSE36791)
print("\n" + "=" * 65)
print("Running Differential Expression Analysis (Ruptured Aneurysm vs Control)...")

case_samples = pheno_36791[pheno_36791['Group'] == 'Ruptured Aneurysm'].index
ctrl_samples = pheno_36791[pheno_36791['Group'] == 'Control'].index

case_data = expr_36791[case_samples]
ctrl_data = expr_36791[ctrl_samples]

# Welch's t-test across all genes
t_stat, p_vals = stats.ttest_ind(case_data, ctrl_data, axis=1, equal_var=False, nan_policy='omit')
log2_fc = case_data.mean(axis=1) - ctrl_data.mean(axis=1)

# FDR (Benjamini-Hochberg) multiple testing correction
_, adj_p_vals, _, _ = multipletests(np.nan_to_num(p_vals, nan=1.0), method='fdr_bh')

deg_df = pd.DataFrame({
    'Gene_Symbol': expr_36791.index,
    'log2FC': log2_fc.values,
    'P_Value': p_vals,
    'Adj_P_Value': adj_p_vals,
    'Mean_Ruptured': case_data.mean(axis=1).values,
    'Mean_Control': ctrl_data.mean(axis=1).values
}).sort_values('Adj_P_Value')

# Save full DEG table
deg_output_path = os.path.join(RES_DIR, "GSE36791_all_DEGs.csv")
deg_df.to_csv(deg_output_path, index=False)

# Filter significant DEGs (|log2FC| > 0.585 [1.5-fold] and Adj_P_Value < 0.05)
sig_degs = deg_df[(deg_df['Adj_P_Value'] < 0.05) & (deg_df['log2FC'].abs() > 0.585)]
up_genes = sig_degs[sig_degs['log2FC'] > 0]
down_genes = sig_degs[sig_degs['log2FC'] < 0]

print(f"Total Significant DEGs (Adj.P < 0.05 & |log2FC| > 0.585): {len(sig_degs)}")
print(f" -> Upregulated in Ruptured Aneurysm: {len(up_genes)}")
print(f" -> Downregulated in Ruptured Aneurysm: {len(down_genes)}")
print("\nTop 15 Most Significant Differentially Expressed Genes:")
print(deg_df.head(15).to_string(index=False))