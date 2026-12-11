import os
import time
import gzip
import requests
from tqdm import tqdm
import GEOparse
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_curve, auc
import matplotlib.pyplot as plt
import seaborn as sns

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "geo_data")
RES_DIR = os.path.join(BASE_DIR, "results")

os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(RES_DIR, exist_ok=True)

gse_id = "GSE13353"
url = "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE13nnn/GSE13353/soft/GSE13353_family.soft.gz"
local_file = os.path.join(DATA_DIR, f"{gse_id}_family.soft.gz")

def is_valid_gzip(filepath):
    if not os.path.exists(filepath):
        return False
    try:
        with gzip.open(filepath, "rb") as f:
            while f.read(1024 * 1024):
                pass
        return True
    except Exception:
        return False

def download_with_resume(url, final_path):
    temp_path = final_path + ".part"
    while True:
        try:
            downloaded_bytes = os.path.getsize(temp_path) if os.path.exists(temp_path) else 0
            headers = {"Range": f"bytes={downloaded_bytes}-"} if downloaded_bytes > 0 else {}
            with requests.get(url, headers=headers, stream=True, timeout=60) as r:
                if r.status_code == 416:
                    break
                r.raise_for_status()
                total_size = int(r.headers.get("content-length", 0)) + downloaded_bytes
                mode = "ab" if downloaded_bytes > 0 else "wb"
                with open(temp_path, mode) as f, tqdm(
                    total=total_size,
                    initial=downloaded_bytes,
                    unit="B",
                    unit_scale=True,
                    desc=os.path.basename(final_path)
                ) as pbar:
                    for chunk in r.iter_content(chunk_size=1024 * 64):
                        if chunk:
                            f.write(chunk)
                            pbar.update(len(chunk))
            break
        except Exception as e:
            print(f"\nConnection interrupted ({type(e).__name__}). Resuming in 3 seconds...")
            time.sleep(3)
    os.replace(temp_path, final_path)

print("=" * 70)
print(f"Downloading & analyzing Aneurysm Wall Tissue dataset ({gse_id})...")
if not is_valid_gzip(local_file):
    if os.path.exists(local_file):
        os.remove(local_file)
    download_with_resume(url, local_file)

gse = GEOparse.get_GEO(filepath=local_file, silent=True)
pheno = gse.phenotype_data
print(f"Total tissue samples in {gse_id}: {pheno.shape[0]}")

# Inspect clinical labels
cols_to_show = [c for c in pheno.columns if any(k in c.lower() for k in ['title', 'source_name', 'characteristics'])]
print("\nClinical labels in GSE13353:")
print(pheno[cols_to_show].to_string())

# Map probes to Gene Symbols
gpl_id = list(gse.gpls.keys())[0]
gpl_table = gse.gpls[gpl_id].table
print(f"\nPlatform ID: {gpl_id} | Columns: {gpl_table.columns.tolist()}")

symbol_col = 'Gene Symbol' if 'Gene Symbol' in gpl_table.columns else 'Symbol'
gpl_clean = gpl_table[['ID', symbol_col]].dropna().copy()
# Affymetrix probes sometimes have ' /// ' for multiple genes; take the primary symbol
gpl_clean['Gene_Symbol'] = gpl_clean[symbol_col].astype(str).apply(lambda x: x.split(' /// ')[0].strip())
gpl_clean = gpl_clean[(gpl_clean['Gene_Symbol'] != '') & (gpl_clean['Gene_Symbol'] != '---')]

expr = gse.pivot_samples('VALUE')
common_probes = expr.index.intersection(gpl_clean['ID'])
expr = expr.loc[common_probes]
expr['Gene_Symbol'] = gpl_clean.set_index('ID').loc[common_probes, 'Gene_Symbol']
gene_expr = expr.groupby('Gene_Symbol').mean()

if gene_expr.max().max() > 50:
    gene_expr = np.log2(gene_expr.clip(lower=0) + 1)

# Classify Ruptured vs Unruptured from title/characteristics
text_labels = pheno[cols_to_show].fillna('').astype(str).apply(lambda row: ' '.join(row.values), axis=1).str.lower()
is_ruptured = text_labels.apply(lambda t: 1 if ('ruptured' in t and 'unruptured' not in t) else (0 if 'unruptured' in t else np.nan))
valid_samples = is_ruptured.dropna().index
y_tissue = is_ruptured.loc[valid_samples].astype(int)

print(f"\nTissue Cohort Breakdown -> Ruptured IA Wall: {(y_tissue==1).sum()} | Unruptured IA Wall: {(y_tissue==0).sum()}")

# Check our 7 Ferroptosis Biomarkers in Aneurysm Dome Tissue (Ruptured vs Unruptured)
candidate_genes = ['ACSL1', 'TLR4', 'SLC40A1', 'SLC2A3', 'LCN2', 'PGD', 'PEBP1']
tissue_results = []

for g in candidate_genes:
    if g in gene_expr.index:
        r_vals = gene_expr.loc[g, y_tissue[y_tissue == 1].index]
        u_vals = gene_expr.loc[g, y_tissue[y_tissue == 0].index]
        t_stat, p_val = stats.ttest_ind(r_vals, u_vals, equal_var=False)
        log2_fc = r_vals.mean() - u_vals.mean()
        
        direction = -1 if g == 'PEBP1' else 1
        fpr, tpr, _ = roc_curve(y_tissue.values, direction * gene_expr.loc[g, valid_samples].values)
        t_auc = auc(fpr, tpr)
        
        tissue_results.append({
            'Gene': g,
            'Tissue_log2FC': log2_fc,
            'Tissue_P_Value': p_val,
            'Tissue_AUC': t_auc,
            'Mean_Ruptured_Wall': r_vals.mean(),
            'Mean_Unruptured_Wall': u_vals.mean()
        })

res_tissue_df = pd.DataFrame(tissue_results)
res_tissue_df.to_csv(os.path.join(RES_DIR, "GSE13353_Tissue_Validation.csv"), index=False)

print("\n" + "=" * 70)
print("FERROPTOSIS BIOMARKERS IN ANEURYSM WALL TISSUE (RUPTURED vs UNRUPTURED):")
print("=" * 70)
print(res_tissue_df.to_string(index=False))

# Plot Boxplots for Top Shared Tissue/Blood Biomarkers (Figure 5)
plot_genes = [g for g in ['ACSL1', 'TLR4', 'SLC40A1', 'LCN2'] if g in gene_expr.index]
if plot_genes:
    fig, axes = plt.subplots(1, len(plot_genes), figsize=(4 * len(plot_genes), 4.5))
    if len(plot_genes) == 1:
        axes = [axes]
    group_names = y_tissue.map({0: 'Unruptured\nIA Wall', 1: 'Ruptured\nIA Wall'})
    
    for idx, g in enumerate(plot_genes):
        df_p = pd.DataFrame({
            'Group': group_names.values,
            'Expression': gene_expr.loc[g, valid_samples].values
        })
        sns.boxplot(data=df_p, x='Group', y='Expression', ax=axes[idx], palette=['#1F77B4', '#D62728'], hue='Group', legend=False, width=0.5)
        sns.stripplot(data=df_p, x='Group', y='Expression', ax=axes[idx], color='black', size=5, jitter=True, alpha=0.7)
        row_info = res_tissue_df[res_tissue_df['Gene'] == g].iloc[0]
        axes[idx].set_title(f"{g}\n(P={row_info['Tissue_P_Value']:.3f}, AUC={row_info['Tissue_AUC']:.2f})", fontsize=10.5, fontweight='bold')
        axes[idx].set_xlabel("")
        axes[idx].set_ylabel("Log2 Expression" if idx == 0 else "")
        
    plt.tight_layout()
    fig5_path = os.path.join(RES_DIR, "Fig5_Aneurysm_Wall_Tissue_Validation.png")
    plt.savefig(fig5_path, dpi=300)
    print(f"\nSaved Figure 5 to: {fig5_path}")
    plt.show()