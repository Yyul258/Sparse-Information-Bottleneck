import pandas as pd

df = pd.read_csv("sib_gate_scores_epochs20_seed42_lambda0.001_geneBatch5000_cellBatch512_lr0.001.csv")

top200 = (
    df.sort_values(
        by="sib_gate_abs",
        ascending=False
    )
    .head(200)
)

top200.to_csv(
    "top200_genes.csv",
    index=False
)

print(top200.head())