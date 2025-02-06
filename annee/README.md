# annee
Autoencoding Neural Network for Encoding on Electron density (ANNEE)

Currently using 2 separate models, two for 128x128x128 matrix inputs, 1 for 64x64x64. Log_model is the 64x64x64 as its intent is to train of the logarithm of the electron density not the raw data. 1024 is the 128x128x128 model as it was yielded from a screen of different latent space sizes (its is 1024) and came out as the best performer.

