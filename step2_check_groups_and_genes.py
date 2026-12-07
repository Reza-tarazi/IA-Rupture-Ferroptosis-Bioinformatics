import os
import GEOparse
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "geo_data")

datasets = ["GSE36791", "GSE73378"]

for gse_id in datasets:
    print("=" * 65)
    local_file = os.path.join(DATA_DIR, f"{gse_id}_family.soft.gz")
    gse = GEOparse.get_GEO(filepath=local_file, silent=True)
    
    # 1. Exact group counts in each dataset
    pheno = gse.phenotype_data
    print(f"Dataset: {gse_id} | Total Samples: {pheno.shape[0]}")
    
    group_cols = [c for c in pheno.columns if 'characteristics' in c.lower() or 'source_name' in c.lower()]
    for col in group_cols:
        print(f"\n--- Distribution in '{col}' ---")
        print(pheno[col].value_counts())
        
    # 2. Check Platform (GPL) annotation table to map Probes -> Gene Symbols
    gpl_id = list(gse.gpls.keys())[0]
    gpl_table = gse.gpls[gpl_id].table
    print(f"\nPlatform ID: {gpl_id} | Annotation Columns:")
    print(gpl_table.columns.tolist())
    print("\nFirst 5 rows of Probe-to-Gene mapping:")
    print(gpl_table.head(5).to_string())