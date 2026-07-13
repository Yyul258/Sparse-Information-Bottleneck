import pandas as pd
df = pd.read_csv("sib_gate_scores_all_genes_epoch=20_SEED=123.csv")
top20 = df.sort_values("sib_gate_abs", ascending=False).head(20)
print(top20)
top20.to_csv("top20_sib_genes_epoch=20_SEED=123.csv", index=False)
