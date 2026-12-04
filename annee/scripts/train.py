from argparse import ArgumentParser
import os
from pathlib import Path

import pytorch_lightning as pl
import torch
import yaml
from pytorch_lightning.callbacks import ModelCheckpoint

if __package__:
    from .dataset import ANNEEDataModule, load_prediction_values
    from .model import ANNEELightning
else:
    from dataset import ANNEEDataModule, load_prediction_values
    from model import ANNEELightning


def main():
    parser = ArgumentParser(description="Train ANNEE on Zarr electron densities.")
    parser.add_argument(
        "--data_path",
        type=Path,
        help="Directory containing train_data and val_data.",
    )
    parser.add_argument(
        "--values_path",
        type=Path,
        help="Target CSV whose row positions match the Zarr molecule indices.",
    )
    parser.add_argument("--model_dir", type=Path, default=Path("."), help="Directory containing config.yaml")
    parser.add_argument("--checkpoint_path", type=Path, help="Optional Lightning checkpoint.")
    parser.add_argument("--name", default=None, help="W&B run name.")
    args = parser.parse_args()

    with (args.config_path / "config.yaml").open(encoding="utf-8") as stream:
        config = yaml.safe_load(stream)

    torch.set_float32_matmul_precision("high")
    train_config = config["train"]
    model_config = config["model"]
    data = ANNEEDataModule(
        train_path=args.data_path / "train_data",
        val_path=args.data_path / "val_data",
        batch_size=train_config["batch_size"],
        kernel_size=model_config["kernel_size"],
    )
    targets = load_prediction_values(args.values_path, model_config["downstream_heads"])
    model = ANNEELightning(config, targets)

    checkpoint_path = args.checkpoint_path
    if checkpoint_path is not None and train_config["new_params"]:
        model.load_compatible_weights(checkpoint_path)
        checkpoint_path = None

    job_id = os.environ.get("SLURM_JOB_ID", "local")
    trainer = pl.Trainer(
        accelerator="gpu",
        devices=torch.cuda.device_count(),
        strategy="ddp_find_unused_parameters_true",
        precision="bf16-mixed",
        max_epochs=train_config["epochs"],
        logger=pl.loggers.WandbLogger(project="ANNEE Training", name=args.name),
        log_every_n_steps=200,
        callbacks=[
            ModelCheckpoint(
                dirpath=args.config_path / "checkpoints",
                filename=f"job_{job_id}-{{epoch:02d}}-{{step}}",
                save_top_k=10,
                monitor="val_loss_pred",
                mode="min",
                save_last=True,
            )
        ],
    )
    if checkpoint_path is None:
        trainer.fit(model, data)
    else:
        trainer.fit(model, data, ckpt_path=checkpoint_path, weights_only=False)


if __name__ == "__main__":
    main()

'''
python /spinning2/shared/eb883/annee_github/annee/annee/scripts/train.py \
    --data_path /spinning2/shared/eb883/MiniDataset \
    --values_path /home/eb883/molecular_representation/paper_stuff/pred_vals_qm9.csv \
    --config_path /home/eb883/molecular_representation/paper_stuff/annee_preds \
    --checkpoint_path /home/eb883/molecular_representation/paper_stuff/annee_preds/annee_best.ckpt \
    --name test
'''