import torch
import json
from torch.utils.data import Subset
from torch.utils.data import DataLoader
import wandb
from datetime import datetime
from dipole_dataset import DipoleDataset
import argparse
from pathlib import Path
import matplotlib
from matplotlib import pyplot as plt
from dipole_model_log import LogVAE
from dipole_model_log import DipoleNN
import scipy
from scipy.ndimage import rotate
import random
import yaml
from torch.optim.lr_scheduler import ExponentialLR
from torch.nn import functional as f
from skimage import measure
from torch import nn


def CreateDataLoader(dataset,batch_size):
    loader = DataLoader(dataset,batch_size=batch_size,shuffle=False,num_workers=4,prefetch_factor=4)
    return loader

def get_rot_mat(theta,phi,psi,batch_size):
    tens1 = torch.tensor(1)
    tens0 = torch.tensor(0)
    RX = torch.stack([
                    torch.stack([tens1, tens0, tens0]),
                    torch.stack([tens0, torch.cos(theta), -torch.sin(theta)]),
                    torch.stack([tens0, torch.sin(theta), torch.cos(theta)])]).reshape(3,3).to(device)

    RY = torch.stack([
                    torch.stack([torch.cos(phi), tens0, torch.sin(phi)]),
                    torch.stack([tens0, tens1, tens0]),
                    torch.stack([-torch.sin(phi), tens0, torch.cos(phi)])]).reshape(3,3).to(device)

    RZ = torch.stack([
                    torch.stack([torch.cos(psi), -torch.sin(psi), tens0]),
                    torch.stack([torch.sin(psi), torch.cos(psi), tens0]),
                    torch.stack([tens0, tens0, tens1])]).reshape(3,3).to(device)
    rot_mat = torch.mm(RX,RY)
    rot_mat = torch.mm(rot_mat,RZ)
    return f.pad(rot_mat,(0,1,0,0)).unsqueeze(0).repeat(batch_size,1,1)

def rotate_batch(batch,theta,phi,psi,batch_size):
    rot_mat = get_rot_mat(torch.tensor(theta),torch.tensor(phi),torch.tensor(psi),batch_size)
    norm_grid = f.affine_grid(rot_mat,batch.unsqueeze(1).size(),align_corners=False)
    rotated_mat = f.grid_sample(batch.unsqueeze(1),norm_grid,mode='bilinear',align_corners=False)
    return rotated_mat.squeeze(1)

def train_one_epoch(training_list):
    running_loss = 0.
    last_loss = 0.
        # Here, we use enumerate(training_loader) instead of
        # iter(training_loader) so that we can track the batch
        # index and do some intra-epoch reporting
    for i, data in enumerate(training_list):
            # Zero your gradients for every batch!
        optimizer.zero_grad()
        #Load and separate data into dipoles and tensors
        tensors = data[0].to(device)
        dipoles = data[1].to(device).float()
        pred_dipoles = dipole_model(tensors)
        loss = dipole_model.loss_function(pred_dipoles,dipoles)
        loss.backward()
        wandb.log({"Loss":loss})
        # Adjust learning weights
        optimizer.step()
        # Gather data and report
        running_loss += loss.item()
        if i % 1000 == 999:
            last_loss = running_loss / 1000 # loss per batch
            print('  batch {} loss: {}'.format(i + 1, last_loss))
            running_loss = 0.
    scheduler.step()
    return last_loss

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_path",
                        type=Path,
                        help="Path to the train data folder.",
                        default=Path("/home/eb883/rds/rds-mphil-rkVIP0ZCj0k/ellis/Matrices_64"))
    parser.add_argument("--model_path",
                        type=Path,
                        help="Location of model folder, config.yaml, model.pt (VAE) and two latent vectors folders must be present in this folder.",
                        default=Path("/home/eb883/rds/rds-mphil-rkVIP0ZCj0k/ellis/annee/annee/runs/Log_Model_Div"))
    parser.add_argument("--name",
                        type=str,
                        help="Name of the wandb run.",
                        default="Dipoletraining")
    args: argparse.Namespace = parser.parse_args()
    train_path = args.data_path / "train_data"
    val_path = args.data_path / "val_data"
    val_dipoles_path = args.data_path / "val_numel"
    train_dipoles_path = args.data_path / "train_numel"
    val_matsize_path = args.data_path / "val_matsizes"
    train_matsize_path = args.data_path / "train_matsizes"
    check_path = args.model_path / "dipole_model.pt"
    config_path = args.model_path / "config.yaml"
    model_path = args.model_path / "model.pt"
    dipoles_save_path = args.model_path / "dipoles.pt"
    lat_vec_train_path = args.model_path / "latent_vectors_train/latent_vectors.pt"
    lat_vec_val_path = args.model_path / "latent_vectors_val/latent_vectors.pt"
    name = args.name
    #LOAD HYPERPARAMS#
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    config = yaml.safe_load(open(config_path))
    lr = config['train']['learning_rate']
    EPOCHS = config['train']['epochs']
    gamma = config['train']['gamma']
    h_dims = config['model']['hidden_dims']
    latent_dim = config['model']['latent_dim']
    mat_dim = config['model']['mat_dim']
    batch_size = config['model']['batch_size']
    kld_weight = config['model']['kld_weight']
    input_shift = config['model']['input_shift']
    loss_type = config['train']['loss_type']
    diff_weight = config['train']['diff_weight']
    warmup_time = config['model']['warmup_time']
    divide = config['model']['divide']
    dipole_dims = config['model']['dipole_dims']
    print("Train params: ", config['train'])
    print("model params", config['model'])
    #LOAD DATASETS#
    training_data = DipoleDataset(train_path, train_dipoles_path, train_matsize_path)
    validation_data = DipoleDataset(val_path, val_dipoles_path, val_matsize_path)
    training_loader = CreateDataLoader(training_data,batch_size)
    validation_loader = CreateDataLoader(validation_data,batch_size)
    #LOAD model#
    VAEModel = LogVAE(in_channels=1,latent_dim=latent_dim,mat_dim=mat_dim,kld_weight=kld_weight,hidden_dims=h_dims,loss_type="",
                      diff_weight=diff_weight,activation_function=nn.LeakyReLU(),pool_kernel_dims=[7,7]).to(device)
    VAEModel.load_state_dict(torch.load(model_path, weights_only = True))

    #First we encode all our densities into 1 large latent vector file, also containing indices to link them to the ground truth dipole#
    #This is to ensure we only have to do it once per training rather than once per epoch#
    VAEModel.train(False)
    latent_vectors_val = []
    latent_vectors_train = []
    rots = [[0,0,0],[1,0,0],[2,0,0],[3,0,0],[0,1,0],[0,3,0]]
    if lat_vec_train_path.exists():
        latent_vectors_train = torch.load(lat_vec_train_path)
        print("LOADED TRAINING VECTORS",flush=True)
    else:
        #NORMAL METHOD#
        for i, data in enumerate(training_loader):
            if data[0].shape[0] != batch_size:
                continue
            tensors = data[0].to(device)
            latent_vectors = torch.zeros(batch_size,latent_dim*2+3).cpu()
            tensors = torch.log(tensors)
            tensors = tensors+input_shift
            tensors = tensors/torch.max(tensors).item()
            dipoles = data[1].to(device).float()/56
            matsizes = data[2].to(device).float()
            if loss_type == "SQRT":
                dipoles = torch.pow(dipoles,0.5)
            mu, logvar = VAEModel.encode(tensors)
            cat_tensor  = torch.cat((mu,logvar,matsizes),1).detach().to("cpu")
            latent_vectors += cat_tensor
            latent_vectors_train.append([latent_vectors.detach().cpu(),dipoles.detach().cpu()])
        #ROT METHOD#
        """
        for i, data in enumerate(training_loader):
            if data[0].shape[0] != 64:
                continue
            tensors_prerot = data[0].to(device)
            latent_vectors = torch.zeros(batch_size,2048).cpu()
            for rot in rots:
                tensors = torch.rot90(tensors_prerot,k=rot[0],dims=(1,2))
                tensors = torch.rot90(tensors,k=rot[1],dims=(1,3))
                for i in range(0,4):
                    tensors = torch.rot90(tensors,k=i,dims=(2,3))
                    tensors = torch.log10(tensors)
                    tensors = tensors+input_shift
                    tensors = tensors/torch.max(tensors).item()
                    dipoles = data[1].to(device).float()/29.5564
                    if loss_type == "SQRT":
                        dipoles = torch.pow(dipoles,0.5)
                    mu, logvar, _ = VAEModel.encode(tensors)
                    cat_tensor  = torch.cat((mu,logvar),1).detach().to("cpu")
                    latent_vectors += cat_tensor
            latent_vectors = latent_vectors/24
            latent_vectors_train.append([latent_vectors.detach().cpu(),dipoles.detach().cpu()])"
        """
        torch.save(latent_vectors_train,lat_vec_train_path)
    if lat_vec_val_path.exists():
        latent_vectors_val = torch.load(lat_vec_val_path)
        print("LOADED VALIDATION VECTORS",flush=True)
    else:
        #NORMAL METHOD
        for i, data in enumerate(validation_loader):
            if data[0].shape[0] != batch_size:
                continue
            tensors = data[0].to(device)
            latent_vectors = torch.zeros(batch_size,latent_dim*2+3).cpu()
            tensors = torch.log(tensors)
            tensors = tensors+input_shift
            tensors = tensors/torch.max(tensors).item()
            dipoles = data[1].to(device).float()/56
            matsizes = data[2].to(device).float()
            if loss_type == "SQRT":
                dipoles = torch.pow(dipoles,0.5)
            mu, logvar = VAEModel.encode(tensors)
            cat_tensor  = torch.cat((mu,logvar,matsizes),1).detach().to("cpu")
            latent_vectors += cat_tensor
            latent_vectors_val.append([latent_vectors.detach().cpu(),dipoles.detach().cpu()])
        #ROT METHOD#
        """
        for i, data in enumerate(validation_loader):
            if data[0].shape[0] != 64:
                continue
            tensors_prerot = data[0].to(device)
            latent_vectors = torch.zeros(batch_size,2048).cpu()
            for rot in rots:
                tensors = torch.rot90(tensors_prerot,k=rot[0],dims=(1,2))
                tensors = torch.rot90(tensors,k=rot[1],dims=(1,3))
                for i in range(0,4):
                    tensors = torch.rot90(tensors,k=i,dims=(2,3))
                    tensors = torch.log10(tensors)
                    tensors = tensors+input_shift
                    tensors = tensors/torch.max(tensors).item()
                    dipoles = data[1].to(device).float()/29.5564
                    if loss_type == "SQRT":
                        dipoles = torch.pow(dipoles,0.5)
                    mu, logvar, _ = VAEModel.encode(tensors)
                    cat_tensor  = torch.cat((mu,logvar),1).detach().to("cpu")
                    latent_vectors += cat_tensor
            latent_vectors = latent_vectors/24
            latent_vectors_val.append([latent_vectors.detach().cpu(),dipoles.detach().cpu()])"
        """
        torch.save(latent_vectors_val,lat_vec_val_path)
    #DEFINE DIPOLE MODEL#
    #Latent dim is x2 because we have means and standard deviations to input into the downstream task, both with dimension = latent dim
    dipole_model = DipoleNN(in_channels=latent_dim*2+3,hidden_dims=dipole_dims).to(device)
    if check_path.exists():
        dipole_model.load_state_dict(torch.load(check_path, weights_only=True))
        print("Loaded model from checkpoint")
    else:
        print("No existing checkpoint found, loaded new model")
    optimizer = torch.optim.Adam(dipole_model.parameters(), lr=lr)
    scheduler = ExponentialLR(optimizer, gamma=gamma)
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    epoch_number = 0
    best_vloss = 1_000_000.
    wandb.login()
    wandb.init(project="First Training Attempt", config={"learning_rate":lr,"epochs":EPOCHS}, name=name)
    
    
    for epoch in range(EPOCHS):
        print('EPOCH {}:'.format(epoch_number + 1), flush=True)

        # Make sure gradient tracking is on, and do a pass over the data
        dipole_model.train(True)
        VAEModel.train(False)
        avg_loss = train_one_epoch(latent_vectors_train)
        running_vloss = 0.0
        # Set the model to evaluation mode, disabling dropout and umath.sing population
        # statistics for batch normalization.
        VAEModel.eval()
        dipole_model.eval()
        predicted_dipoles = []
        # Disable gradient computation and reduce memory consumption.
        with torch.no_grad():
            for i, vdata in enumerate(latent_vectors_val):
                vtensors = vdata[0].to(device)
                vdipoles = vdata[1].to(device).float()
                vpred_dipoles = dipole_model(vtensors)
                for j, vpred_dipole in enumerate(vpred_dipoles):
                    predicted_dipoles.append([vpred_dipole,vdipoles[j]])
                #Calculate loss
                vloss = dipole_model.loss_function(vpred_dipoles,vdipoles)
            # Compute the loss and its gradients
                running_vloss += vloss
        avg_vloss = running_vloss / (i + 1)
        wandb.log({"AVG Loss":avg_loss,"Validation Loss":avg_vloss})

        # Log the running loss averaged per batch
        # for both training and validation


        # Track best performance, and save the Model's state
        if avg_vloss < best_vloss:
            best_vloss = avg_vloss
            torch.save(dipole_model.state_dict(), check_path)
            torch.save(predicted_dipoles,dipoles_save_path)
            print(epoch_number, flush=True)
            print("SAVED", flush=True)
        epoch_number += 1
    wandb.finish()