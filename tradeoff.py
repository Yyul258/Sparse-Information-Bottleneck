import pandas as pd
import matplotlib.pyplot as plt
import os

# =========================
# load summary
# =========================

df = pd.read_csv("tradeoff_summary.csv")

# =========================
# output folder
# =========================

output_dir = "Tradeoff Curve"
os.makedirs(output_dir, exist_ok=True)

# =========================
# Figure 1
# Non-zero genes vs Validation Loss
# =========================

plt.figure(figsize=(8,6))

plt.plot(
    df["nonzero_genes"],
    df["val_loss"],
    marker="o",
)

for _, row in df.iterrows():

    plt.annotate(
        f"λ={row['l1_lambda']}",
        (
            row["nonzero_genes"],
            row["val_loss"]
        ),
        xytext=(5,5),
        textcoords="offset points"
    )

plt.xlabel("Number of Selected Genes")
plt.ylabel("Validation Loss")
plt.title("Gene Selection–Performance Trade-off")

plt.grid(True)

plt.tight_layout()

plt.savefig(
    os.path.join(
        output_dir,
        "tradeoff_loss.png"
    ),
    dpi=300
)

plt.close()

# =========================
# Figure 2
# Non-zero genes vs Overlap Top50
# =========================

plt.figure(figsize=(8,6))

plt.plot(
    df["nonzero_genes"],
    df["overlap_top50"],
    marker="o",
)

for _, row in df.iterrows():

    plt.annotate(
        f"λ={row['l1_lambda']}",
        (
            row["nonzero_genes"],
            row["overlap_top50"]
        ),
        xytext=(5,5),
        textcoords="offset points"
    )

plt.xlabel("Number of Selected Genes")
plt.ylabel("Top50 Overlap (%)")
plt.title("Gene Selection Stability Trade-off")

plt.grid(True)

plt.tight_layout()

plt.savefig(
    os.path.join(
        output_dir,
        "tradeoff_overlap.png"
    ),
    dpi=300
)

plt.close()

# =========================
# Figure 3
# Lambda vs Non-zero genes
# =========================

plt.figure(figsize=(8,6))

plt.plot(
    df["l1_lambda"],
    df["nonzero_genes"],
    marker="o",
)

plt.xscale("log")

for _, row in df.iterrows():

    plt.annotate(
        f"{row['nonzero_genes']}",
        (
            row["l1_lambda"],
            row["nonzero_genes"]
        ),
        xytext=(5,5),
        textcoords="offset points"
    )

plt.xlabel("L1 Lambda (log scale)")
plt.ylabel("Number of Selected Genes")
plt.title("Effect of L1 Regularization on Gene Selection")

plt.grid(True)

plt.tight_layout()

plt.savefig(
    os.path.join(
        output_dir,
        "lambda_vs_nonzero.png"
    ),
    dpi=300
)

plt.close()

print("All trade-off figures saved.")