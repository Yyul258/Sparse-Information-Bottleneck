import os
import gc
import numpy as np
import pandas as pd
import scanpy as sc
import matplotlib.pyplot as plt

# =========================
# settings
# =========================

h5ad_path = "Data/nature_dataset.h5ad"
top_gene_file = "top200_genes.csv"
output_dir = "UMAP"
os.makedirs(output_dir, exist_ok=True)

# =========================
# load data
# =========================

adata_full = sc.read_h5ad(h5ad_path, backed="r")

# only use cardiac muscle myoblast
mask = (adata_full.obs["cell_type"] == "cardiac muscle myoblast").values
adata = adata_full[mask, :].to_memory()

if adata_full.isbacked:
    adata_full.file.close()

del adata_full
gc.collect()

# =========================
# clean gene names
# =========================

adata.var["gene_ids"] = adata.var_names.values
adata.var_names = adata.var["feature_name"].astype(str).values
adata.var_names_make_unique()

# =========================
# keep only normal / MI
# =========================

adata = adata[
    adata.obs["disease"].isin(
        ["normal", "myocardial infarction"]
    )
].copy()

# =========================
# normalize like training
# =========================

sc.pp.normalize_total(adata, target_sum=1e4)
sc.pp.log1p(adata)

# =========================
# load top200 genes
# =========================

top_genes = pd.read_csv(top_gene_file)["gene"].astype(str).tolist()

# only keep genes found in h5ad
top_genes_found = [
    g for g in top_genes
    if g in adata.var_names
]

print(f"Top genes found: {len(top_genes_found)} / {len(top_genes)}")

if len(top_genes_found) < 10:
    raise ValueError("Too few top genes found. Check whether gene names match feature_name.")

# =========================
# subset to top genes
# =========================

adata_top = adata[:, top_genes_found].copy()

# =========================
# UMAP on SIB-selected genes
# =========================

sc.pp.scale(adata_top, max_value=10)

sc.tl.pca(
    adata_top,
    n_comps=min(50, len(top_genes_found) - 1),
    random_state=42,
)

sc.pp.neighbors(
    adata_top,
    n_neighbors=15,
    n_pcs=min(50, len(top_genes_found) - 1),
)

sc.tl.umap(
    adata_top,
    random_state=42,
)

# =========================
# plot
# =========================

sc.pl.umap(
    adata_top,
    color="disease",
    title="UMAP using SIB-selected Top200 genes",
    save=False,
    show=False,
)

plt.savefig(
    os.path.join(output_dir, "umap_sib_top200_disease.png"),
    dpi=300,
    bbox_inches="tight",
)

plt.show()

print("Saved UMAP figure to UMAP/umap_sib_top200_disease.png")