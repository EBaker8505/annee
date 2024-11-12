import torch
# import torchvision
# import torchvision.transforms as transforms
import json
from torch.utils.data import Subset
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from datetime import datetime
from dataset import EDDataset
import argparse
from pathlib import Path
import matplotlib
from matplotlib import pyplot as plt
from model_rewrite import VanillaVAE
import scipy
from scipy.ndimage import rotate
import random
parser = argparse.ArgumentParser()
parser.add_argument("--data_path",
                    type=Path,
                    help="Path to the data folder.",)
parser.add_argument("--mat_dim",
                    type=int,
                    help="Size of matrices.",)
parser.add_argument("--splits_path",
                    type=Path,
                    help="Path to datasplits json file.",)
parser.add_argument("--model_save",
                    type=Path,
                    help="Loacation of file to save model to.")
args: argparse.Namespace = parser.parse_args()
data_path = args.data_path
mat_dim = args.mat_dim
splits_path = args.splits_path
model_save = args.model_save

def CreateDataLoader(data_path,mat_dim,splits_path,split_type):
    mat_list = []
    for path in data_path.iterdir():
        mat_list.append(path)
    dataset = EDDataset(mat_list,mat_dim)
    with open(splits_path, "r") as ds:
        splits = json.load(ds)
    split_dataset = Subset(dataset, splits[split_type])
    loader = DataLoader(split_dataset,batch_size=10,shuffle=True,num_workers=2)
    return loader


def train_one_epoch(epoch_index, tb_writer):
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
            input_mat = tensor.detach().numpy()
            theta = random.randint(0,360)
            psi = random.randint(0,360)
            phi = random.randint(0,360)
            input_mat = rotate(input_mat, theta, (1,0), reshape=False)
            input_mat = rotate(input_mat, phi, (2,0), reshape=False)
            input_mat = rotate(input_mat, psi, (2,1), reshape=False)
            tensor = torch.tensor(input_mat)
        output, input, mu, log_var = model(data)
        # Compute the loss and its gradients
        loss_out = model.loss_function(output, input, mu, log_var)
        loss = loss_out['loss']
        loss.backward()
        print("Recon Loss: ", loss_out['Reconstruction_Loss'], "KLD Loss: ", loss_out['KLD'])
        # Adjust learning weights
        optimizer.step()
        # Gather data and report
        running_loss += loss.item()
        if i % 1000 == 999:
            last_loss = running_loss / 1000 # loss per batch
            print('  batch {} loss: {}'.format(i + 1, last_loss))
            tb_x = epoch_index * len(training_loader) + i + 1
            tb_writer.add_scalar('Loss/train', last_loss, tb_x)
            running_loss = 0.
    return last_loss

if __name__ == "__main__":
    model = VanillaVAE(in_channels=1,latent_dim=64,mat_dim=mat_dim)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.001)
    training_loader = CreateDataLoader(data_path,mat_dim,splits_path,"train")
    validation_loader = CreateDataLoader(data_path,mat_dim,splits_path,"validation")
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    writer = SummaryWriter('runs/fashion_trainer_{}'.format(timestamp))
    epoch_number = 0

    EPOCHS = 5

    best_vloss = 1_000_000.

    for epoch in range(EPOCHS):
        print('EPOCH {}:'.format(epoch_number + 1))

        # Make sure gradient tracking is on, and do a pass over the data
        model.train(True)
        avg_loss = train_one_epoch(epoch_number, writer)

        running_vloss = 0.0
        # Set the model to evaluation mode, disabling dropout and using population
        # statistics for batch normalization.
        model.eval()

        # Disable gradient computation and reduce memory consumption.
        with torch.no_grad():
            for i, vdata in enumerate(validation_loader):
                voutput, vinput, vmu, vlog_var = model(vdata)

            # Compute the loss and its gradients
                vloss = model.loss_function(voutput, vinput, vmu, vlog_var)['loss']
                running_vloss += vloss

        avg_vloss = running_vloss / (i + 1)
        print('LOSS train {} valid {}'.format(avg_loss, avg_vloss))

        # Log the running loss averaged per batch
        # for both training and validation
        writer.add_scalars('Training vs. Validation Loss',
                        { 'Training' : avg_loss, 'Validation' : avg_vloss },
                        epoch_number + 1)
        fig = plt.figure(figsize=(12,48))
        ax = fig.add_subplot()
        ax.plot([1,2,3,4,5,6,7,8],[1,4,5,3,6,7,8,9])
        writer.add_figure('training loss', fig)
        writer.flush()

        # Track best performance, and save the model's state
        if avg_vloss < best_vloss:
            best_vloss = avg_vloss
            torch.save(model.state_dict(), model_save)

        epoch_number += 1