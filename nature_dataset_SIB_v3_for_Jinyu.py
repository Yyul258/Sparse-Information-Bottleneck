"""
Note:
Before running the code, download the dataset from this link:
https://datasets.cellxgene.cziscience.com/54d24dbe-d39a-4844-bb21-07b5f4e173ad.h5ad

and save it in a folder named "Data" besides the Python code.

"""

import time

import gc
import os
import time
import warnings

import numpy as np
import pandas as pd
import scanpy as sc
import scipy.sparse as sp
import psutil

import torch
from torch import mean, nn
from torch.utils.data import Dataset, DataLoader

from sklearn.model_selection import train_test_split

warnings.filterwarnings("ignore")


def mem_gb(label: str = "") -> float:
    """Print and return current process RSS in GB."""
    rss = psutil.Process(os.getpid()).memory_info().rss / 1e9
    print(f"[mem] {label}: {rss:.2f} GB")
    return rss


# ---------------------------------------------------------------------------
# 0. Reproducibility & device
# ---------------------------------------------------------------------------
SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", DEVICE)
mem_gb("start")


# ---------------------------------------------------------------------------
# 1. Load + subset to cardiac muscle myoblast (RAM-friendly)
# ---------------------------------------------------------------------------
adata_full = sc.read_h5ad("./Data/nature_dataset.h5ad", backed="r")
print("Original AnnData (backed):", adata_full.shape)

mask = (adata_full.obs["cell_type"] == "cardiac muscle myoblast").values
print(f"CMM cells: {mask.sum()} / {mask.size}")

adata_cmm = adata_full[mask, :].to_memory()
if adata_full.isbacked:
    adata_full.file.close()
del adata_full, mask
gc.collect()

print("CMM subset shape:", adata_cmm.shape)
mem_gb("after CMM subset; original freed")


# ---------------------------------------------------------------------------
# 2. Clean gene names (consolidated; no redundant .copy() calls)
# ---------------------------------------------------------------------------
adata_cmm.var["gene_ids"] = adata_cmm.var_names.values
adata_cmm.var_names = adata_cmm.var["feature_name"].astype(str).values
adata_cmm.var.index.name = None
adata_cmm.var_names_make_unique()


# ---------------------------------------------------------------------------
# 3. Encode disease labels (myocardial infarction = 1, normal = 0)
# ---------------------------------------------------------------------------
disease = adata_cmm.obs["disease"].astype(str)
print("\nDisease categories in CMM:", disease.unique())

adata_cmm.obs["disease_num"] = (disease == "myocardial infarction").astype("int8")
y_full = adata_cmm.obs["disease_num"].to_numpy().astype("float32")

print("disease_num value counts:")
print(adata_cmm.obs["disease_num"].value_counts())

if set(np.unique(y_full)) != {0, 1}:
    raise ValueError("Expected exactly two classes: normal and myocardial infarction.")


# ---------------------------------------------------------------------------
# 4. Normalize, log1p, then extract X / gene_names and free the AnnData
# ---------------------------------------------------------------------------
sc.pp.normalize_total(adata_cmm, target_sum=1e4)
sc.pp.log1p(adata_cmm)

gene_names = np.array(adata_cmm.var_names)

X_sparse_full = adata_cmm.X
# Cast to float32 if needed (halves memory if it was float64)
if X_sparse_full.dtype != np.float32:
    print(f"Casting X from {X_sparse_full.dtype} -> float32")
    X_sparse_full = X_sparse_full.astype(np.float32)
# Ensure CSR for efficient row slicing inside the Dataset
if not sp.isspmatrix_csr(X_sparse_full):
    X_sparse_full = X_sparse_full.tocsr()

n_cells, n_genes = X_sparse_full.shape
print("Sparse matrix shape (cells, genes):", X_sparse_full.shape)

# Drop the AnnData wrapper — everything downstream uses the bare arrays.
del adata_cmm, disease
gc.collect()
mem_gb("after extracting X; AnnData freed")


# ---------------------------------------------------------------------------
# 5. Compute per-gene mean/std ONCE, in row-chunks
# ---------------------------------------------------------------------------
def chunked_mean_std(X_csr: sp.csr_matrix, chunk_rows: int = 20000):
    n, d = X_csr.shape
    s1 = np.zeros(d, dtype=np.float64)
    s2 = np.zeros(d, dtype=np.float64)
    for i in range(0, n, chunk_rows):
        chunk = X_csr[i:i + chunk_rows]
        s1 += np.asarray(chunk.sum(axis=0)).ravel()
        s2 += np.asarray(chunk.multiply(chunk).sum(axis=0)).ravel()
        del chunk
    mean = s1 / n
    var = np.maximum(s2 / n - mean ** 2, 1e-6)
    return mean.astype(np.float32), np.sqrt(var).astype(np.float32)


print("\nComputing global mean/std for all genes (chunked)...")
t0 = time.time()
global_mean, global_std = chunked_mean_std(X_sparse_full, chunk_rows=20000)
print(f"  done in {time.time() - t0:.2f} s")
mem_gb("after global mean/std")


# ---------------------------------------------------------------------------
# 6. Dataset: stream single rows, subset columns on the fly
# ---------------------------------------------------------------------------
class SparseRowDatasetWithColumns(Dataset):
    """
    - X_sparse: full CSR matrix (cells x genes)
    - col_idx:  indices of selected genes for this batch
    - mean, std: per-gene statistics for these genes
    """
    def __init__(self, X_sparse, y, col_idx, mean, std):
        self.X = X_sparse  # already CSR; do NOT call .tocsr() again (would alias-or-copy)
        self.y = torch.from_numpy(y.astype(np.float32))
        self.col_idx = col_idx
        self.mean = torch.from_numpy(mean)
        self.std = torch.from_numpy(std)

    def __len__(self):
        return self.X.shape[0]

    def __getitem__(self, row_idx):
        row = self.X[row_idx, self.col_idx]              # 1 x D sparse
        row_dense = row.toarray().ravel().astype(np.float32)
        x = torch.from_numpy(row_dense)
        x = (x - self.mean) / self.std                   # standardize
        y_val = self.y[row_idx]
        return x, y_val


# ---------------------------------------------------------------------------
# 7. Sparse Information Bottleneck model
# ---------------------------------------------------------------------------
# class SparseBottleneckNet(nn.Module):
#     """
#     Simple sparse IB model:
#       x: (batch, D), gate: (D,), z = x * gate, y_hat = sigmoid(Linear(z))
#     L1 penalty on the gate encourages sparsity over genes.
#     """
#     def __init__(self, input_dim: int):
#         super().__init__()
#         self.gate = nn.Parameter(torch.ones(input_dim))
#         self.linear = nn.Linear(input_dim, 1)

#     def forward(self, x):
#         z = x * self.gate
#         logits = self.linear(z).squeeze(-1)
#         return torch.sigmoid(logits)

# class SparseBottleneckNet(nn.Module): #deeper SIB model
#     """
#     Deeper SIB model:
#     x -> gate -> hidden layer -> classifier
#     """

#     def __init__(self, input_dim: int, hidden_dim: int = 128):
#         super().__init__()

#         self.gate = nn.Parameter(torch.ones(input_dim))

#         self.classifier = nn.Sequential(
#             nn.Linear(input_dim, hidden_dim),
#             nn.ReLU(),
#             nn.Dropout(p=0.2),
#             nn.Linear(hidden_dim, 1)
#         )

#     def forward(self, x):
#         z = x * self.gate
#         logits = self.classifier(z).squeeze(-1)
#         return torch.sigmoid(logits)

class SparseBottleneckNet(nn.Module): #sigmoid gating SIB model
    """
    SIB with sigmoid gating:
    gate values are constrained to [0, 1]
    """

    def __init__(self, input_dim: int):
        super().__init__()
        self.gate_logits = nn.Parameter(torch.zeros(input_dim) ) # initialize logits to 0 (sigmoid(0) = 0.5)
        self.linear = nn.Linear(input_dim, 1)

    def get_gate(self):
        return torch.sigmoid(self.gate_logits)

    def forward(self, x):
        gate = self.get_gate()
        z = x * gate
        logits = self.linear(z).squeeze(-1)
        return torch.sigmoid(logits)

# class SparseBottleneckNet(nn.Module):  # hard-threshold gating SIB model
#     def __init__(self, input_dim: int, threshold: float = 0.01):
#         super().__init__()
#         self.gate = nn.Parameter(torch.ones(input_dim))
#         self.threshold = threshold
#         self.linear = nn.Linear(input_dim, 1)

#     def get_gate(self):
#         hard_mask = (torch.abs(self.gate) > self.threshold).float()
#         return self.gate * hard_mask

#     def forward(self, x):
#         gate = self.get_gate()
#         z = x * gate
#         logits = self.linear(z).squeeze(-1)
#         return torch.sigmoid(logits)
    
def train_sib_model_streaming(
    X_sparse,
    y,
    col_idx,
    mean,
    std,
    l1_lambda: float = 1e-3,
    epochs: int = 5,
    batch_size: int = 512,
    lr: float = 1e-3,
    verbose: bool = True,
    batch_id: int = 1, # for printing loss in each batch
    ):
    """Train SIB on a given set of columns (genes), streaming row-by-row."""
    #dataset = SparseRowDatasetWithColumns(X_sparse, y, col_idx, mean, std)
    #loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=0)

    #split into train/val/test
    all_idx = np.arange(X_sparse.shape[0])

    train_idx, temp_idx = train_test_split(
        all_idx,
        test_size=0.30,
        random_state=SEED,
        stratify=y,
   )

    val_idx, test_idx = train_test_split(
        temp_idx,
        test_size=0.50,
        random_state=SEED,
        stratify=y[temp_idx],
    )

    train_dataset = torch.utils.data.Subset(
        SparseRowDatasetWithColumns(X_sparse, y, col_idx, mean, std),
        train_idx,
    )

    val_dataset = torch.utils.data.Subset(
        SparseRowDatasetWithColumns(X_sparse, y, col_idx, mean, std),
        val_idx,
    )

    test_dataset = torch.utils.data.Subset(
        SparseRowDatasetWithColumns(X_sparse, y, col_idx, mean, std),
        test_idx,
    )

    loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=0)

    model = SparseBottleneckNet(input_dim=len(col_idx)).to(DEVICE) 
    #model = SparseBottleneckNet(input_dim=len(col_idx), threshold=0.01).to(DEVICE) #only for hard-threshold gating SIB model
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    bce = nn.BCELoss()

    loss_records = [] # to store loss history for this batch

    for epoch in range(1, epochs + 1):
        model.train()
        epoch_loss = 0.0  #loss recording
        train_correct = 0 #accuracy calculation
        train_total = 0   #accuracy calculation

        for xb, yb in loader:         # with train dataset
            xb = xb.to(DEVICE)
            yb = yb.to(DEVICE)

            optimizer.zero_grad()
            y_pred = model(xb)

            loss_bce = bce(y_pred, yb)
            #l1_penalty = l1_lambda * torch.sum(torch.abs(model.gate)) #for linear & deeper SIB model
            l1_penalty = l1_lambda * torch.sum(model.get_gate()*2) #for sigmoid gating SIB model
            #l1_penalty = l1_lambda * torch.sum(torch.abs(model.get_gate())) #for hard-threshold gating SIB model
            loss = loss_bce + l1_penalty

            pred = (y_pred >= 0.5).float()
            train_correct += (pred == yb).sum().item()
            train_total += yb.numel() #accuracy calculation

            loss.backward()
            optimizer.step()

            epoch_loss += loss.item() * xb.size(0)

        #if verbose:
        #    print(f"[SIB] Epoch {epoch}/{epochs} - loss: {epoch_loss / len(dataset):.4f}")

        #validation
        if verbose:
            model.eval()
            val_loss = 0.0
            val_correct = 0 #accuracy calculation
            val_total = 0

            with torch.no_grad():
                for xb_val, yb_val in val_loader:
                    xb_val = xb_val.to(DEVICE)
                    yb_val = yb_val.to(DEVICE)

                    val_pred = model(xb_val)
                    #val_l1 = l1_lambda * torch.sum(torch.abs(model.gate))
                    val_l1 = l1_lambda * torch.sum(model.get_gate()) #for sigmoid gating SIB model
                    #val_l1 = l1_lambda * torch.sum(torch.abs(model.get_gate())) #for hard-threshold gating SIB model
                    val_batch_loss = bce(val_pred, yb_val) + val_l1

                    val_loss += val_batch_loss.item() * xb_val.size(0)

                    val_pred_label = (val_pred >= 0.5).float()
                    val_correct += (val_pred_label == yb_val).sum().item()
                    val_total += yb_val.numel()
                    
            val_acc_epoch = val_correct / val_total #accuracy calculation

            train_loss_epoch = epoch_loss / len(train_dataset)   # loss recording based on training set
            val_loss_epoch = val_loss / len(val_dataset)   # loss recording based on validation set
            train_acc_epoch = train_correct / train_total # accuracy calculation based on training set

            loss_records.append({
                "gene_batch": batch_id,
                "epoch": epoch,
                "train_loss": train_loss_epoch,
                "val_loss": val_loss_epoch,
                "train_acc": train_acc_epoch,
                "val_acc": val_acc_epoch,
                "test_loss": None,
                "test_acc": None,
            })

            print(
                f"[SIB] Epoch {epoch}/{epochs} "
                f"- train loss: {train_loss_epoch:.4f} "
                f"- val loss: {val_loss_epoch:.4f} "
                f"- train acc: {train_acc_epoch:.4f} "
                f"- val acc: {val_acc_epoch:.4f}"
            )

    #test loss
    model.eval()
    test_loss = 0.0
    test_correct = 0
    test_total = 0

    with torch.no_grad():
        for xb_test, yb_test in test_loader:
            xb_test = xb_test.to(DEVICE)
            yb_test = yb_test.to(DEVICE)

            test_pred = model(xb_test)
            #test_l1 = l1_lambda * torch.sum(torch.abs(model.gate))
            test_l1 = l1_lambda * torch.sum(model.get_gate()) #for sigmoid gating SIB model
            #test_l1 = l1_lambda * torch.sum(torch.abs(model.get_gate())) #for hard-threshold gating SIB model
            test_batch_loss = bce(test_pred, yb_test) + test_l1

            test_loss += test_batch_loss.item() * xb_test.size(0)

            test_pred_label = (test_pred >= 0.5).float()
            test_correct += (test_pred_label == yb_test).sum().item()
            test_total += yb_test.numel()

    test_loss_epoch = test_loss / len(test_dataset)
    test_acc_epoch = test_correct / test_total


    print(f"Final test loss: {test_loss_epoch:.4f}, test acc: {test_acc_epoch:.4f}")
    # add final test loss to last epoch record
    loss_records[-1]["test_loss"] = test_loss_epoch
    loss_records[-1]["test_acc"] = test_acc_epoch
    return model, loss_records


# ---------------------------------------------------------------------------
# 8. Multi-batch loop over ALL genes, storing gate values
# ---------------------------------------------------------------------------

epochs = 80           # adjust here
batch_gene_size = 5000  # adjust here
batch_size = 512        # adjust here
lr = 1e-3               # adjust here
l1_lambda = 1e-3        # adjust here

start_time = time.time() #timer


print(f"\nRunning multi-batch SIB over all {n_genes} genes "
      f"with batch size {batch_gene_size}...")

all_gene_idx = np.arange(n_genes)
np.random.shuffle(all_gene_idx)

gene_gate = np.zeros(n_genes, dtype=np.float32)
gene_gate_abs = np.zeros(n_genes, dtype=np.float32)

n_batches = int(np.ceil(n_genes / batch_gene_size))

all_loss_records = [] #loss records for all batches

for bi in range(n_batches):
    mem_gb(f"batch {bi+1}/{n_batches} start")
    start_idx = bi * batch_gene_size
    end_idx = min((bi + 1) * batch_gene_size, n_genes)
    cols = np.sort(all_gene_idx[start_idx:end_idx])

    print(f"\n=== Batch {bi+1}/{n_batches} "
          f"– genes {start_idx}:{end_idx} (count={len(cols)}) ===")
    print("Example genes:", list(gene_names[cols[:5]]))

    mean = global_mean[cols]
    std = global_std[cols]

    t0 = time.time()
    model, loss_records = train_sib_model_streaming(   # added loss recording part
        X_sparse=X_sparse_full,
        y=y_full,
        col_idx=cols,
        mean=mean,
        std=std,
        l1_lambda=l1_lambda,    # adjust as needed
        epochs=epochs,         # adjust as needed
        batch_size=batch_size,    # adjust as needed
        lr=lr,           # adjust as needed
        verbose=True,
        batch_id=bi + 1,  # for printing loss in each batch
    )

    print(f"SIB training for this batch took {time.time() - t0:.2f} s")
    all_loss_records.extend(loss_records)

    #gate_values = model.gate.detach().cpu().numpy().astype(np.float32) #for linear & deeper SIB model
    gate_values = model.get_gate().detach().cpu().numpy().astype(np.float32) #for sigmoid & hard-threshold gating SIB model
    gene_gate[cols] = gate_values
    gene_gate_abs[cols] = np.abs(gate_values)

    # Aggressive cleanup so the next batch starts from a clean baseline.
    del model, gate_values, mean, std, cols
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

print("\nAll batches processed.")

# save loss history for all batches to .csv file
loss_df = pd.DataFrame(all_loss_records)
loss_csv_path = (
    f"sigmoid_model_loss_history_"
    f"epochs{epochs}_"
    f"seed{SEED}_"
    f"lambda{l1_lambda}_"
    f"geneBatch{batch_gene_size}_"
    f"cellBatch{batch_size}_"
    f"lr{lr}.csv"
)
loss_df.to_csv(loss_csv_path, index=False)


print(f"\nSaved full loss history to '{loss_csv_path}'")
mem_gb("end of training loop")

end_time = time.time()
print(f"\nTotal runtime: {(end_time - start_time)/60:.2f} minutes")

# ---------------------------------------------------------------------------
# 9. Save gate values to CSV
# ---------------------------------------------------------------------------
df_scores = pd.DataFrame({
    "gene": gene_names,
    "sib_gate": gene_gate,
    "sib_gate_abs": gene_gate_abs,
})

csv_path = (
    f"sigmoid_model_sib_gate_scores_"
    f"epochs{epochs}_"
    f"seed{SEED}_"
    f"lambda{l1_lambda}_"
    f"geneBatch{batch_gene_size}_"
    f"cellBatch{batch_size}_"
    f"lr{lr}.csv"
)
df_scores.to_csv(csv_path, index=False)
print(f"\nSaved SIB gate scores for all {n_genes} genes to '{csv_path}'")
mem_gb("end")
