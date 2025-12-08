import json
import wandb
import csv
from datetime import datetime
from dataset import IndexedDataset
import argparse
from pathlib import Path
import matplotlib
from matplotlib import pyplot as plt
from model import PurePredictor
import scipy
from scipy.ndimage import rotate
import random
import yaml
from torch.optim.lr_scheduler import ExponentialLR
from torch.nn import functional as f
import torch
from torch.utils.data import Subset
from torch.utils.data import DataLoader
from utils import get_padding_mask

def pad_collate_fn(batch):
    """
    Pads a list of 3D tensors (C, H, W) or (T, H, W)
    to the maximum shape along each dimension in the batch.
    """
    # Determine max shape across batch
    indices = [data[1] for data in batch]
    tensors = [data[0] for data in batch]
    padded_batch = []
    for tensor in tensors:
        pad_amount = (880-tensor.shape[0])*2048
        padded = f.pad(tensor.view(-1), (0, pad_amount))
        padded_batch.append(padded)

    return torch.stack(padded_batch), indices

def CreateDataLoader(dataset,batch_size):
    loader = DataLoader(dataset,batch_size=batch_size,shuffle=False,num_workers=4,prefetch_factor=6,collate_fn=pad_collate_fn)
    return loader

def train_one_epoch(epoch,step_total):
    running_loss = 0.
    last_loss = 0.
        # Here, we use enumerate(training_loader) instead of
        # iter(training_loader) so that we can track the batch
        # index and do some intra-epoch reporting
    predicted_vals = []
    true_vals = []
    for i, indexed_data in enumerate(training_loader):
        step_total+=1
        data = indexed_data[0].to(device)
        indices = indexed_data[1]
        pred_vals = prediction_values[indices].to(device)

        optimizer.zero_grad()
            # Make predictions for this batch
        #Modifying the data to assist with learning#
        with torch.autocast(device_type="cuda",dtype=torch.bfloat16):
            predictions = model(data)
            # Compute the loss and its gradients - Here we compute loss based on unrotated sample as 
            # this will ideally yield a rotationally invariant latent space
            loss_out = model.loss_function(pred_vals, predictions)
            # if step_total % 20 == 0:
            #     print(predictions[0:10])
            #     print(pred_vals[0:10])
            predicted_vals.append(predictions.detach())
            true_vals.append(pred_vals.detach())
        loss = loss_out['loss']
        loss.backward()
        wandb.log({"Loss":loss})
        # Adjust learning weights
        optimizer.step()
        # Gather data and report
        running_loss += loss.item()
        if i % 100 == 0:
            last_loss = running_loss / 100 # loss per batch
            running_loss = 0.
            torch.save(predicted_vals,model_path / "inference/predicted_vals_train.pt")
            torch.save(true_vals,model_path / "inference/true_vals_train.pt")
    scheduler.step()
    return last_loss, step_total

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_path",
                        type=Path,
                        help="Path to the data folder with val_data, val_inds, train_data and train_inds inside.",
                        default=Path("/home/eb883/rds/rds-mphil-rkVIP0ZCj0k/ellis/annee/annee/runs/TransformerModels/ANNEE-FormKernel12/latent_vectors"))
    parser.add_argument("--model_path",
                        type=Path,
                        help="Location of the folder containing config.yaml and model.pt from the new downstream model (if the first run then model.pt will be created in the folder)",
                        default=Path("/home/eb883/rds/rds-mphil-rkVIP0ZCj0k/ellis/annee/annee/runs/OnlyOnLatents"))
    parser.add_argument("--values_path",
                        type=Path,
                        help="Location of the values that are to be predicted by the model. The values should be provided using the same indexing as the val_inds and train_inds",
                        default=Path("/home/eb883/rds/rds-mphil-rkVIP0ZCj0k/ellis/annee/annee/data/qm9_molnet/gdb9.sdf.csv"))
    parser.add_argument("--name",
                        type=str,
                        help="Name of WANDB run",
                        default="Trial run")       
    args: argparse.Namespace = parser.parse_args()
    data_path = args.data_path
    model_path = args.model_path
    values_path = args.values_path
    name = args.name

    config_path = model_path / "config.yaml"
    train_path = data_path / "train_data"
    val_path = data_path / "val_data"
    train_inds = data_path / "train_inds"
    val_inds = data_path / "val_inds"

    check_path = model_path / "model.pt"

    #LOAD HYPERPARAMS#
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    config = yaml.safe_load(open(config_path))
    lr = config['train']['learning_rate']
    EPOCHS = config['train']['epochs']
    gamma = config['train']['gamma']
    batch_size = config['train']['batch_size']

    latent_dim = config['model']['latent_dim']
    hidden_dims = config['model']['hidden_dims']
    num_of_downstream_heads = config['model']['num_of_downstream_heads']
    print("Model params", config['model'])

    #LOAD DATASETS#
    training_data = IndexedDataset(train_path,train_inds)
    validation_data = IndexedDataset(val_path,val_inds)
    training_loader = CreateDataLoader(training_data,batch_size)
    validation_loader = CreateDataLoader(validation_data,batch_size)

    model = PurePredictor(input_dim=latent_dim,hidden_dims=hidden_dims,activation=torch.nn.ReLU(),dropout=0.1,output_dim=num_of_downstream_heads).to(device)

    if check_path.exists():
        model.load_state_dict(torch.load(check_path, weights_only=True))
        print("Loaded model from checkpoint")
    else:
        print("No existing checkpoint found, loaded new model")

    dataset_values = torch.zeros(0,num_of_downstream_heads)

    with open(values_path, "r") as file:
        reader = csv.reader(file)
        for i,line in enumerate(reader):
            if i == 0:
                continue
            line = torch.tensor([float(value) for j, value in enumerate(line) if j > 3 and j <= 3+num_of_downstream_heads]).unsqueeze(0)
            dataset_values = torch.cat((dataset_values,torch.tensor(line)))
    values = []
    for i in range(num_of_downstream_heads):
        val_set = torch.tensor([value[i] for value in dataset_values])
        val_set = val_set-torch.min(val_set)
        values.append(val_set/torch.max(val_set))
    
    prediction_values = []
    for i in range(values[0].shape[0]):
        prediction_values.append(torch.tensor([value[i] for value in values]))

    prediction_values = torch.cat(prediction_values,dim=0).to(device)
    prediction_values = prediction_values.view(-1,num_of_downstream_heads)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    scheduler = ExponentialLR(optimizer,gamma=gamma)
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    epoch_number = 0
    best_vloss = 1_000_000.

    mat_sizes = torch.stack(torch.load("/home/eb883/rds/rds-mphil-rkVIP0ZCj0k/ellis/annee/annee/data/Matrices_64/matrix_sizes.pt"))

    wandb.login()
    wandb.init(project="ANNEE-Form", config={"learning_rate":lr,"epochs":EPOCHS}, name=name)

    step_total = 0

    for epoch in range(EPOCHS):
        print('EPOCH {}:'.format(epoch_number + 1), flush=True)

        # Make sure gradient tracking is on, and do a pass over the data
        model.train(True)
        avg_loss, step_total = train_one_epoch(epoch_number+1,step_total)

        running_vloss = 0.0
        # Set the model to evaluation mode, disabling dropout and umath.sing population
        # statistics for batch normalization.
        model.eval()
        predicted_vals = []
        true_vals = []
        # Disable gradient computation and reduce memory consumption.
        with torch.no_grad():
            for i, vindexed_data in enumerate(validation_loader):
                vdata = vindexed_data[0].to(device)
                vindices = vindexed_data[1]
                vpred_vals = prediction_values[vindices].to(device)

                optimizer.zero_grad()
                    # Make predictions for this batch
                #Modifying the data to assist with learning#
                with torch.autocast(device_type="cuda",dtype=torch.bfloat16):
                    vpredictions = model(vdata)
                    # Compute the loss and its gradients - Here we compute loss based on unrotated sample as 
                    # this will ideally yield a rotationally invariant latent space
                    predicted_vals.append(vpredictions.detach())
                    true_vals.append(vpred_vals.detach())
                    vloss = model.loss_function(vpred_vals, vpredictions)

                    running_vloss += vloss['loss']
                # if i == 0:
                #     rinput = vinput[0]
                #     routput = voutput[0]
                #     accuracy = model.find_reconstruction_accuracy(rinput,routput)
                    #wandb.log({"Reconstruction Accuracy":accuracy})
        avg_vloss = running_vloss / (i + 1)
        # Log the running loss averaged per batch
        # for both training and validation
        wandb.log({"AVG Loss":avg_loss,"AVG Validation Loss":avg_vloss})

        # Track best performance, and save the model's state
        if avg_vloss < best_vloss and epoch_number != 0:
            best_vloss = avg_vloss
            torch.save(model.state_dict(), check_path)
            print(epoch_number, flush=True)
            print("SAVED", flush=True)
            torch.save(predicted_vals,model_path / "inference/predicted_vals.pt")
            torch.save(true_vals,model_path / "inference/true_vals.pt")
        epoch_number += 1
    wandb.finish()
