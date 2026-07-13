import pandas as pd
import os

# =========================
# files to compare
# =========================

file_a = "sib_gate_scores_epochs20_seed42_lambda0.001_geneBatch5000_cellBatch512_lr0.001.csv" #baseline 
file_b = "sigmoid_model_sib_gate_scores_epochs80_seed42_lambda0.001_geneBatch5000_cellBatch512_lr0.001.csv"

# =========================
# top-N settings
# =========================

top_n_values = [20, 50, 100]

# =========================
# load csv
# =========================

df_a = pd.read_csv(file_a)
df_b = pd.read_csv(file_b)

# sort by gate importance
df_a = df_a.sort_values(
    "sib_gate_abs",
    ascending=False,
)

df_b = df_b.sort_values(
    "sib_gate_abs",
    ascending=False,
)

# =========================
# compare overlap
# =========================

results = []

for top_n in top_n_values:

    genes_a = set(
        df_a.head(top_n)["gene"]
    )

    genes_b = set(
        df_b.head(top_n)["gene"]
    )

    overlap = genes_a.intersection(genes_b)

    overlap_count = len(overlap)

    overlap_percent = (
        overlap_count / top_n
    ) * 100

    results.append({
        "top_n": top_n,
        "overlap_count": overlap_count,
        "overlap_percent": overlap_percent,
    })

    print(f"\nTop-{top_n} overlap:")
    print(f"Count: {overlap_count}")
    print(f"Percent: {overlap_percent:.2f}%")

    print("\nShared genes:")
    print(sorted(overlap))

results_df = pd.DataFrame(results)

# add compared file names
results_df["file_a"] = file_a
results_df["file_b"] = file_b

# reorder columns
results_df = results_df[
    [
        "file_a",
        "file_b",
        "top_n",
        "overlap_count",
        "overlap_percent",
    ]
]

results_df.to_csv(
    "Overlap comparison/overlap_results.csv",
    index=False,
)

print("\nSaved overlap results to:")
print("Overlap comparison/overlap_results.csv")