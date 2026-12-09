# ANNEE density pipeline

This pipeline converts the public QM9 VASP electron densities into Zarr datasets, trains ANNEE, and runs predictions from a Lightning checkpoint.

## Get the data

Download the QM9 charge density archives from the [DTU dataset page](https://data.dtu.dk/articles/dataset/QM9_Charge_Densities_and_Energies_Calculated_with_VASP/16794500). Save the .tar files together in one directory. The archive members are LZ4-compressed CHGCAR files.

If a data.dtu.dk/ndownloader link returns an empty file, try the Figshare downloader host with the same file ID:

```bash
wget -c https://ndownloader.figshare.com/files/31062047
```

Download the split JSON from the dataset page as well. It must contain zero-based molecule indices for train, validation (or val), and test.

## Preprocess

Install the dependencies used by the scripts, including PyTorch, PyTorch Lightning, NumPy, pandas, PyYAML, Zarr, and lz4. Training also logs to Weights & Biases, so configure its login before training.

Run preprocessing with the archive directory, split JSON, and output directory:

```bash
python scripts/preprocess.py \
  --tar_dir /path/to/dtu_tar_files \
  --splits_path /path/to/splits.json \
  --out_path /path/to/annee_data
```

This creates train_data, val_data, and test_data in the output directory. Each split is a bucketed Zarr dataset with the original molecule indices. Grid dimensions are centre-padded to multiples of 12 by default. Use --pad_multiple to change this. The script checks that all requested split indices were found. --allow_missing permits missing indices when each split still contains data.

## Train

Place the model configuration in config.yaml inside a configuration directory. Set the target column positions in model.downstream_heads to match the columns in the QM9 target CSV. The CSV row positions must match the molecule indices stored in Zarr.

```bash
python scripts/train.py \
  --data_path /path/to/annee_data \
  --values_path /path/to/qm9_values.csv \
  --config_path /path/to/config_directory \
  --name qm9-annee
```

Checkpoints are written to /path/to/config_directory/checkpoints. To initialize from a checkpoint with compatible weights, add --checkpoint_path /path/to/model.ckpt and set train.new_params appropriately in the config.

## Using existing checkpoints

Best performing checkpoints are available at https://huggingface.co/EBaker883/ANNEE/tree/main/checkpoints. ANNEE and GRANNEE models are provided, GRANNEE code will be released here shortly.

## Inference

Choose a saved checkpoint and a Zarr split. Inference saves predictions and embeddings to a PyTorch file:

```bash
python scripts/inference.py \
  --data_path /path/to/annee_data \
  --model_path /path/to/model.ckpt \
  --split test \
  --out_string /path/to/test_predictions.pt
```

--split accepts train, val, or test and defaults to val. Add --values_path /path/to/qm9_values.csv to include normalized reference targets in the output.
