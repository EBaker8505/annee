"""Run one clean prediction pass on an ANNEE Zarr split."""

from argparse import ArgumentParser
from pathlib import Path

import pytorch_lightning as pl
import torch
import yaml

if __package__:
    from .dataset import ANNEEDataModule, load_prediction_values
    from .model import ANNEELightning
else:
    from dataset import ANNEEDataModule, load_prediction_values
    from model import ANNEELightning


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data_path",
        type=Path,
        default=Path("/projects/u6ec/ellis/annee/annee/data/Matrices_sharded"),
        help="Directory containing the Zarr splits.",
    )
    parser.add_argument("--split", choices=("train", "val", "test"), default="val")
    parser.add_argument("--model_path", type=Path, required=True, help="ANNEE Lightning checkpoint.")
    parser.add_argument("--config_path", type=Path, help="Optional YAML override for the saved model config.")
    parser.add_argument("--values_path", type=Path, help="Optional original target CSV, indexed by molecule ID.")
    parser.add_argument("--batch_size", type=int, default=6)
    parser.add_argument("--out_string", type=Path, default=Path("predictions.pt"), help="Output prediction file.")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch_size must be positive")

    model_kwargs = {"prediction_values": None}
    if args.config_path is not None:
        with args.config_path.open(encoding="utf-8") as stream:
            model_kwargs["config"] = yaml.safe_load(stream)

    torch.set_float32_matmul_precision("high")
    model = ANNEELightning.load_from_checkpoint(
        args.model_path,
        map_location="cpu",
        strict=True,
        weights_only=False,
        **model_kwargs,
    )
    model_config = model.hparams.config["model"]
    if args.values_path is not None:
        model.prediction_values = load_prediction_values(args.values_path, model_config["downstream_heads"])

    data = ANNEEDataModule(
        train_path=args.data_path / "train_data",
        val_path=args.data_path / "val_data",
        predict_path=args.data_path / f"{args.split}_data",
        batch_size=args.batch_size,
        kernel_size=model_config["kernel_size"],
    )
    use_cuda = torch.cuda.is_available()
    trainer = pl.Trainer(
        accelerator="gpu" if use_cuda else "cpu",
        devices=1,
        precision="bf16-mixed" if use_cuda else "32-true",
        logger=False,
        enable_checkpointing=False,
    )
    predictions = trainer.predict(model, datamodule=data)
    torch.save(predictions, args.out_string)


if __name__ == "__main__":
    main()
