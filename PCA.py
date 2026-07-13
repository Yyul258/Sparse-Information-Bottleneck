import os
import gc
import scanpy as sc
import pandas as pd
import matplotlib.pyplot as plt

# =========================
# settings
# =========================

top_gene_file = "top100_genes.csv"

output_dir = "PCA"
os.makedirs(output_dir, exist_ok=True)

# =========================
# load data
# =========================

adata_full = sc.read_h5ad("./Data/nature_dataset.h5ad", backed="r")

mask = (adata_full.obs["cell_type"] == "cardiac muscle myoblast").values
adata = adata_full[mask, :].to_memory()

if adata_full.isbacked:
    adata_full.file.close()

del adata_full
gc.collect()

# =========================
# gene names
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
# normalize
# =========================

sc.pp.normalize_total(adata, target_sum=1e4)
sc.pp.log1p(adata)

###########################################################
# PCA using ALL genes
###########################################################

adata_all = adata.copy()

sc.tl.pca(
    adata_all,
    n_comps=50,
    random_state=42
)

fig, ax = plt.subplots(figsize=(7,6))

sc.pl.pca(
    adata_all,
    color="disease",
    ax=ax,
    show=False,
    title="PCA using All Genes"
)

plt.savefig(
    os.path.join(output_dir, "PCA_all_genes.png"),
    dpi=300,
    bbox_inches="tight"
)

plt.close()

###########################################################
# PCA using Top100 genes
###########################################################

top_genes = pd.read_csv(top_gene_file)["gene"].tolist()

top_genes = [
    g for g in top_genes
    if g in adata.var_names
]

print(f"Top genes found: {len(top_genes)}")

adata_top = adata[:, top_genes].copy()

sc.tl.pca(
    adata_top,
    n_comps=min(50, len(top_genes)-1),
    random_state=42
)

fig, ax = plt.subplots(figsize=(7,6))

sc.pl.pca(
    adata_top,
    color="disease",
    ax=ax,
    show=False,
    title="PCA using SIB-selected Top100 Genes"
)

plt.savefig(
    os.path.join(output_dir, "PCA_top100_genes.png"),
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("Finished!")