import os
import time
import gzip
import requests
from tqdm import tqdm
import GEOparse
import pandas as pd

# Always store geo_data inside the project repository folder
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "geo_data")
os.makedirs(DATA_DIR, exist_ok=True)

datasets = {
    "GSE36791": "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE36nnn/GSE36791/soft/GSE36791_family.soft.gz",
    "GSE73378": "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE73nnn/GSE73378/soft/GSE73378_family.soft.gz",
}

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

for gse_id, url in datasets.items():
    print("=" * 65)
    local_file = os.path.join(DATA_DIR, f"{gse_id}_family.soft.gz")
    
    if not is_valid_gzip(local_file):
        if os.path.exists(local_file):
            os.remove(local_file)
        print(f"Downloading {gse_id}...")
        download_with_resume(url, local_file)
    else:
        print(f"Verified complete local file: {gse_id}_family.soft.gz")

    print(f"Parsing metadata and gene expression matrix for {gse_id}...")
    gse = GEOparse.get_GEO(filepath=local_file, silent=True)
    
    pheno = gse.phenotype_data
    print(f"Total blood samples in {gse_id}: {pheno.shape[0]}")
    
    cols_to_show = [
        c for c in pheno.columns 
        if any(k in c.lower() for k in ['title', 'source_name', 'characteristics'])
    ]
    print("\nSample clinical labels (first 10 patients):")
    print(pheno[cols_to_show].head(10).to_string())
    
    expr = gse.pivot_samples('VALUE')
    print(f"\nExpression Matrix Shape (Probes x Patients): {expr.shape}\n")