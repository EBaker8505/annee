import torch
import json
from torch.utils.data import Subset
from torch.utils.data import DataLoader
import wandb
from datetime import datetime
from dataset import EDDataset
import argparse
from pathlib import Path
import matplotlib
from matplotlib import pyplot as plt
from model import VanillaVAE
import scipy
from scipy.ndimage import rotate
import random
import yaml
parser = argparse.ArgumentParser()
parser.add_argument("--data_path",
                    type=Path,
                    help="Path to the data folder.",)
parser.add_argument("--checkpoint_path",
                    type=Path,
                    help="Location of checkpoint to load from, if does not exist will create a new file.",)
parser.add_argument("--splits_path",
                    type=Path,
                    help="Path to datasplits json file.",)
parser.add_argument("--config",
                    type=Path,
                    help="Location of config.yaml file containing hyperparameters.")
args: argparse.Namespace = parser.parse_args()
data_path = args.data_path
check_path = args.checkpoint_path
splits_path = args.splits_path
config_path = args.config

def CreateDataLoader(data_path,mat_dim,splits_path,split_type,batch_size):
    mat_list = []
    for path in data_path.iterdir():
        mat_list.append(path)
    dataset = EDDataset(mat_list,mat_dim)
    with open(splits_path, "r") as ds:
        splits = json.load(ds)
    split_dataset = Subset(dataset, splits[split_type])
    loader = DataLoader(split_dataset,batch_size=batch_size,shuffle=True,num_workers=2)
    return loader

def rotate_input(tensor):
    input_mat = tensor.detach().numpy()
    theta = random.randint(0,360)
    psi = random.randint(0,360)
    phi = random.randint(0,360)
    input_mat = rotate(input_mat, theta, (1,0), reshape=False)
    input_mat = rotate(input_mat, phi, (2,0), reshape=False)
    input_mat = rotate(input_mat, psi, (2,1), reshape=False)
    tensor = torch.tensor(input_mat)
    return tensor
def train_one_epoch(epoch_index):
    running_loss = 0.
    last_loss = 0.
    # Here, we use enumerate(training_loader) instead of
    # iter(training_loader) so that we can track the batch
    # index and do some intra-epoch reporting
    for i, data in enumerate(training_loader):
        # Zero your gradients for every batch!
        optimizer.zero_grad()
        # Make predictions for this batch
        #Rotates data at arbitrary angle#
        for tensor in data:
            rotate_input(tensor)
        data = data.to(device)
        output, input, mu, log_var = model(data)
        # Compute the loss and its gradients
        loss_out = model.loss_function(output, input, mu, log_var)
        if model.anneal < 1 and loss_out['KLD']>0:
            model.anneal+=0.1/loss_out['KLD']
        loss = loss_out['loss']
        loss.backward()
        wandb.log({"KLD Loss":loss_out['KLD'],"Reconstruction Loss":loss_out['Reconstruction_Loss'],"Loss":loss_out['loss']})
        # Adjust learning weights
        optimizer.step()
        # Gather data and report
        running_loss += loss.item()
        if i % 1000 == 999:
            last_loss = running_loss / 1000 # loss per batch
            print('  batch {} loss: {}'.format(i + 1, last_loss))
            running_loss = 0.
    return last_loss

if __name__ == "__main__":
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    config = yaml.safe_load(open(config_path))
    lr = config['train']['learning_rate']
    EPOCHS = config['train']['epochs']
    h_dims = config['model']['hidden_dims']
    latent_dim = config['model']['latent_dim']
    mat_dim = config['model']['mat_dim']
    batch_size = config['model']['batch_size']
    model = VanillaVAE(in_channels=1,latent_dim=latent_dim,mat_dim=mat_dim,hidden_dims=h_dims).to(device)
    if check_path.exists():
        model.load_state_dict(torch.load(check_path, weights_only=True))
        print("Loaded model from checkpoint")
    else:

        print("No existing checkpoint found, loaded new model")
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    training_loader = CreateDataLoader(data_path,mat_dim,splits_path,"train",batch_size)
    validation_loader = CreateDataLoader(data_path,mat_dim,splits_path,"validation",batch_size)
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    epoch_number = 0
    best_vloss = 1_000_000.

    wandb.login()
    wandb.init(project="First Training Attempt", config={"learning_rate":lr,"epochs":EPOCHS}, name="FirstTrial")

    for epoch in range(EPOCHS):
        print('EPOCH {}:'.format(epoch_number + 1))

        # Make sure gradient tracking is on, and do a pass over the data
        model.train(True)
        avg_loss = train_one_epoch(epoch_number)

        running_vloss = 0.0
        # Set the model to evaluation mode, disabling dropout and using population
        # statistics for batch normalization.
        model.eval()

        # Disable gradient computation and reduce memory consumption.
        with torch.no_grad():
            for i, vdata in enumerate(validation_loader):
                vdata = vdata.to(device)
                voutput, vinput, vmu, vlog_var = model(vdata)

            # Compute the loss and its gradients
                vloss = model.loss_function(voutput, vinput, vmu, vlog_var)['loss']
                running_vloss += vloss

        avg_vloss = running_vloss / (i + 1)
        print('LOSS train {} valid {}'.format(avg_loss, avg_vloss))

        # Log the running loss averaged per batch
        # for both training and validation


        # Track best performance, and save the model's state
        if avg_vloss < best_vloss:
            best_vloss = avg_vloss
            torch.save(model.state_dict(), check_path)

        epoch_number += 1
    wandb.finish()