import pandas as pd
import matplotlib.pyplot as plt
import os

# =========================
# load loss history
# =========================

loss_csv_file = "sigmoid_model_loss_history_epochs50_seed42_lambda0.001_geneBatch5000_cellBatch512_lr0.001.csv"
loss_df = pd.read_csv(loss_csv_file)

# =========================
# get all gene batches
# =========================

gene_batches = sorted(
    loss_df["gene_batch"].unique()
)

# =========================
# plot each batch
# =========================

for batch_id in gene_batches:

    batch_df = loss_df[
        loss_df["gene_batch"] == batch_id
    ]

    plt.figure(figsize=(8, 5))

    # train loss
    plt.plot(
        batch_df["epoch"],
        batch_df["train_loss"],
        label="Train Loss",
    )

    # validation loss
    plt.plot(
        batch_df["epoch"],
        batch_df["val_loss"],
        label="Validation Loss",
    )

    plt.xlabel("Epoch")
    plt.ylabel("Loss")

    plt.title(
        f"SIB Loss Curve - Gene Batch {batch_id}"
    )

    plt.legend()

    plt.tight_layout()

# =========================
# create subfolder 
# =========================

    input_filename = os.path.splitext(os.path.basename(loss_csv_file))[0]

    output_dir = f"Loss curve/{input_filename}"

    os.makedirs(output_dir, exist_ok=True)

# =========================
# save figure
# =========================

    plt.savefig(
        f"{output_dir}/loss_curve_batch_{batch_id}.png",
        dpi=300,
    )


print("\nFinished plotting loss curves.")