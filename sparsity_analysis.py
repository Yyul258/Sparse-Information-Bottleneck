import os
import re
import glob
import pandas as pd

# =========================
# settings
# =========================

input_pattern = "sigmoid_model_sib_gate_scores_*.csv"
output_csv = "sigmoid_model_sparsity.csv"

thresholds = [1e-4, 1e-3, 1e-2, 5e-2, 1e-1]

# =========================
# helper: extract parameters from filename
# =========================

def extract_param(filename, name):
    pattern = rf"{name}([0-9.eE+-]+)"
    match = re.search(pattern, filename)
    return match.group(1) if match else None


# =========================
# collect all result files
# =========================

files = glob.glob(input_pattern)

rows = []

for file in files:
    df = pd.read_csv(file)

    if "sib_gate_abs" not in df.columns:
        print(f"Skipping {file}: no sib_gate_abs column")
        continue

    total_genes = len(df)

    base = os.path.basename(file)

    epochs = extract_param(base, "epochs")
    seed = extract_param(base, "seed")
    l1_lambda = extract_param(base, "lambda")
    gene_batch = extract_param(base, "geneBatch")
    cell_batch = extract_param(base, "cellBatch")
    lr = extract_param(base, "lr")

    for threshold in thresholds:
        nonzero_genes = (df["sib_gate_abs"] > threshold).sum()
        sparsity = 1 - (nonzero_genes / total_genes)

        rows.append({
            "file": base,
            "epochs": epochs,
            "seed": seed,
            "l1_lambda": l1_lambda,
            "gene_batch_size": gene_batch,
            "cell_batch_size": cell_batch,
            "lr": lr,
            "threshold": threshold,
            "nonzero_genes": nonzero_genes,
            "total_genes": total_genes,
            "sparsity": sparsity,
            "sparsity_percent": sparsity * 100,
        })

# =========================
# append to existing sparsity.csv
# =========================

new_df = pd.DataFrame(rows)

if os.path.exists(output_csv):
    old_df = pd.read_csv(output_csv)
    final_df = pd.concat([old_df, new_df], ignore_index=True)

    # avoid duplicate rows if you run script multiple times
    final_df = final_df.drop_duplicates(
        subset=[
            "file",
            "threshold",
        ],
        keep="last",
    )
else:
    final_df = new_df

final_df.to_csv(output_csv, index=False)

print(f"Processed {len(files)} files.")
print(f"Saved sparsity summary to {output_csv}")