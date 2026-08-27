import pytorch_lightning as pl
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import ExponentialLR
import wandb
import yaml
import pandas as pd
from pathlib import Path
import random
import argparse
from lightning.pytorch import seed_everything

from train_lightning import ANNEEDataModule
from train_contrastive import ANNEELightningContrast 
# =========================
# MAIN
# =========================
if __name__ == "__main__":
    
    seed_everything(42,workers=True)

    parser = argparse.ArgumentParser()
    parser.add_argument("--data_path",
                        type=Path,
                        help="Path to the data folder with val_data and train_data inside.",
                        default=Path("/projects/u6ec/ellis/annee/annee/data/Matrices_sharded"))
    parser.add_argument("--model_path",
                        type=Path,
                        help="Location of model folder",
                        default="")
    parser.add_argument("--values_path",
                        type=Path,
                        help="Location of the values that are to be predicted by the model. The values should be provided using the same indexing as the val_inds and train_inds",
                        default=Path("/projects/u6ec/ellis/annee/annee/data/qm9_vals.csv"))
    parser.add_argument("--config_path",
                        type=Path,
                        help="Config for model parameters",
                        default=Path("/projects/u6ec/ellis/annee/annee/Experiments/AblationStudies/NoChange/config.yaml"))
    parser.add_argument("--out_string",
                        type=str,
                        help="Name of output file to save predictions to",
                        default="predictions.pt")

    args: argparse.Namespace = parser.parse_args()
    data_path = args.data_path
    model_path = args.model_path
    values_path = args.values_path
    config_path = args.config_path
    out_string = args.out_string

    val_path = data_path / "val_data"
    train_path = data_path / "train_data"

    config = yaml.safe_load(open(config_path))

    num_preds = config['model']['num_of_downstream_heads']

    downstream_heads = config["model"]["downstream_heads"]

    kernel_size = config["model"]["kernel_size"]

    # ---- prediction values ----
    df = pd.read_csv(values_path)

    cols = df.columns.tolist()
    cols_to_use = [col for i, col in enumerate(cols) if i in downstream_heads]
    maxes = []
    mins = []
    for col in cols_to_use:
        minimum = min(df[col])
        mins.append(minimum)
        maxes.append(max(df[col]-minimum))

    torch.set_float32_matmul_precision('high')

    qm9_vals = []
    for row in df.iterrows():
        append_val = []
        for i, col in enumerate(cols_to_use):
            append_val.append((row[1][col]-mins[i])/maxes[i])
        qm9_vals.append(append_val)
    prediction_values = torch.FloatTensor(qm9_vals)

    # ---- DataModule ----
    dm = ANNEEDataModule(
        train_path=train_path,
        val_path=val_path,
        batch_size=6,
        kernel_size=kernel_size,
    )

    # ---- Model ----
    model = ANNEELightningContrast.load_from_checkpoint(
            model_path,
            strict=False,
            weights_only=False,
        )

    # ---- Trainer ----
    trainer = pl.Trainer(
        accelerator="gpu",
        devices=1,                  # 4 H200s
        strategy="ddp",
        precision="bf16-mixed",    # ideal for H200
        log_every_n_steps=200,
        enable_checkpointing=True
    )


    print("STARTING",flush=True)
    preds = trainer.predict(model,dm)
    torch.save(preds,out_string)