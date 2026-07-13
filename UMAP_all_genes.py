import scanpy as sc
import matplotlib.pyplot as plt
import os
import gc

h5ad_path = "Data/nature_dataset.h5ad"
output_dir = "UMAP"
os.makedirs(output_dir, exist_ok=True)

# read in backed mode
adata_full = sc.read_h5ad(h5ad_path, backed="r")

# filter cells
mask = (
    (adata_full.obs["cell_type"] == "cardiac muscle myoblast") &
    (adata_full.obs["disease"].isin(["normal", "myocardial infarction"]))
).values

# only load selected cells into memory
adata = adata_full[mask, :].to_memory()

if adata_full.isbacked:
    adata_full.file.close()

del adata_full
gc.collect()

# plot existing UMAP
sc.pl.umap(
    adata,
    color="disease",
    title="UMAP using All Genes",
    show=False
)

plt.savefig(
    os.path.join(output_dir, "umap_all_genes.png"),
    dpi=300,
    bbox_inches="tight"
)

plt.show()