# ANNEE
Autoencoding Neural Network for Encoding on Electron density (ANNEE)

Here we present a transformer encoder/decoder model with architecture shown below:

![ANNEE-Form Architecture](ANNEEArchitecture.png)

The model is trained on the QM9 dataset. Electron densities used in this study are available here: https://data.dtu.dk/articles/dataset/QM9_Charge_Densities_and_Energies_Calculated_with_VASP/16794500. 

Once unpacked, the densities should be converted to a zarr bucket dataset using the preprocess.py file

inference.py is intended both to produce predictions of molecular properties, as well as generate latent embeddings for molecules and returns both. The usage is: 

python inference.py \
--data_path PATH_TO_ZARR_DATASET \
--model_path PATH_TO_MODEL_CHECKPOINT \
--values_path PATH_TO_TRUE_PREDICTION_VALUES \
--config_path PATH_TO_CONFIG.YAML \
--out_string STRING_TO_NAME_OUTPUT.PT_FILE 

inference.py will evaluate the VALIDATION split only of a dataset provided in the zarr bucket format