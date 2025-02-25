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

def train_one_epoch():
    running_loss = 0.
    last_loss = 0.
        # Here, we use enumerate(training_loader) instead of
        # iter(training_loader) so that we can track the batch
        # index and do some intra-epoch reporting
    for i, data in enumerate(training_loader):
            # Zero your gradients for every batch!
        optimizer.zero_grad()
        #Load and separate data into dipoles and tensors
        tensors = data[0].to(device)
        tensors = torch.log10(tensors)
        tensors = tensors+input_shift
        tensors = tensors/torch.max(tensors).item()
        # torch.autograd.grad_mode.set_grad_enabled(False)
        dipoles = torch.tensor(data[1].to(device).float()/29.5564)
        if loss_type == "SQRT":
            dipoles = torch.pow(dipoles,0.5)
        # Make predictions for this batch
        # tensors = rotate_batch(tensors,random.randint(0,360),random.randint(0,360),random.randint(0,360),tensors.shape[0])
        #Encode the data, we don't want to learn encoding while training the dipole moment so we detach here#
        mu, logvar, _ = VAEModel.encode(tensors)
        dipole_input = torch.cat((mu,logvar),1)
        #Calculate dipole moments from data
        # torch.autograd.grad_mode.set_grad_enabled(True)
        moment = dipole_model(dipole_input)
        #Calculate dipoles ab initio
        # data_dipoles = []
        # for index in indices:
        #     lmdbddata = dataset[index]
        #     dipole_calc = dipole(lmdbddata.coords.detach().numpy(), lmdbddata.atom_types.detach().numpy(), 
        #                                 lmdbddata.chg_labels.detach().numpy(), lmdbddata.grid_size[0].detach().numpy(), 
        #                                 lmdbddata.cell[0].detach().numpy(), lmdbddata.probe_coords.detach().numpy())
        #     data_dipoles.append(dipole_calc)
        # data_dipoles = torch.tensor(data_dipoles,dtype=torch.float32).to(device)
                    # Calculate los
        loss = dipole_model.loss_function(moment,dipoles)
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
        print(moment[0])
    scheduler.step()
    return last_loss

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_path",
                        type=Path,
                        help="Path to the train data folder.",
                        default=Path("/home/eb883/rds/rds-mphil-rkVIP0ZCj0k/ellis/Matrices_64/train_data"))
    parser.add_argument("--checkpoint_path",
                        type=Path,
                        help="Location of checkpoint to load from, if does not exist will create a new file.",
                        default=Path("/home/eb883/rds/rds-mphil-rkVIP0ZCj0k/ellis/annee/annee/runs/dipole/Log_Model/dipole_model.pt"))
    parser.add_argument("--validation_path",
                        type=Path,
                        help="Path to the validation data folder.",
                        default=Path("/home/eb883/rds/rds-mphil-rkVIP0ZCj0k/ellis/Matrices_64/val_data"))
    parser.add_argument("--train_dipole_path",
                        type=Path,
                        help="Path to the validation data folder.",
                        default=Path("/home/eb883/rds/rds-mphil-rkVIP0ZCj0k/ellis/Matrices_64/train_dipoles"))
    parser.add_argument("--val_dipole_path",
                        type=Path,
                        help="Path to the validation data folder.",
                        default=Path("/home/eb883/rds/rds-mphil-rkVIP0ZCj0k/ellis/Matrices_64/val_dipoles"))
    parser.add_argument("--config",
                        type=Path,
                        help="Location of config.yaml file containing hyperparameters.",
                        default=Path("/home/eb883/rds/rds-mphil-rkVIP0ZCj0k/ellis/annee/annee/runs/dipole/Log_Model/config.yaml"))
    parser.add_argument("--dipole_list_path",
                        type=Path,
                        help="Location of a list containing true dipole moment values.",
                        default=Path("/home/eb883/rds/rds-mphil-rkVIP0ZCj0k/ellis/annee/annee/scripts/dipole/dipole_moments.pt"))
    parser.add_argument("--model_path",
                        type=Path,
                        help="Location of the VAE to be used in training.",
                        default=Path("/home/eb883/rds/rds-mphil-rkVIP0ZCj0k/ellis/annee/annee/runs/dipole/Log_Model/model.pt"))
    parser.add_argument("--dipoles_save_path",
                        type=Path,
                        help="Location of where to save the dipoles calculated during validation.",
                        default=Path("/home/eb883/rds/rds-mphil-rkVIP0ZCj0k/ellis/annee/annee/runs/dipole/Log_Model/dipoles.pt"))
    args: argparse.Namespace = parser.parse_args()
    train_path = args.train_path
    check_path = args.checkpoint_path
    val_path = args.validation_path
    config_path = args.config
    dipole_list_path = args.dipole_list_path
    train_dipoles_path = args.train_dipole_path
    val_dipoles_path = args.val_dipole_path
    model_path = args.model_path
    dipoles_save_path = args.dipoles_save_path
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
    kld_anneal = config['model']['kld_anneal']
    divide = config['model']['divide']
    dipole_dims = config['model']['dipole_dims']
    print("Train params: ", config['train'])
    print("model params", config['model'])
    #LOAD DATASETS#
    training_data = DipoleDataset(train_path, train_dipoles_path)
    validation_data = DipoleDataset(val_path, val_dipoles_path)
    training_loader = CreateDataLoader(training_data,batch_size)
    validation_loader = CreateDataLoader(validation_data,batch_size)
    dipoles = torch.tensor(torch.load(dipole_list_path))
    dipoles = dipoles/torch.max(dipoles)
    dipoles = dipoles.tolist()
    #LOAD model#
    VAEModel = LogVAE(in_channels=1,latent_dim=latent_dim,mat_dim=mat_dim,kld_weight=kld_weight,hidden_dims=h_dims,loss_type="",diff_weight=diff_weight).to(device)
    VAEModel.load_state_dict(torch.load(model_path, weights_only = True))
    #DEFINE DIPOLE MODEL#
    #Latent dim is x2 because we have means and standard deviations to input into the downstream task, both with dimension = latent dim
    dipole_model = DipoleNN(in_channels=latent_dim*2,hidden_dims=dipole_dims).to(device)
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
    wandb.init(project="First Training Attempt", config={"learning_rate":lr,"epochs":EPOCHS}, name="DipoleTraining2Long:lr="+str(lr))

    for epoch in range(EPOCHS):
        print('EPOCH {}:'.format(epoch_number + 1), flush=True)

        # Make sure gradient tracking is on, and do a pass over the data
        dipole_model.train(True)
        VAEModel.train(False)
        avg_loss = train_one_epoch()
        running_vloss = 0.0
        # Set the model to evaluation mode, disabling dropout and umath.sing population
        # statistics for batch normalization.
        VAEModel.eval()
        dipole_model.eval()
        predicted_dipoles = []
        # Disable gradient computation and reduce memory consumption.
        with torch.no_grad():
            for i, vdata in enumerate(validation_loader):
                vtensors = vdata[0].to(device)
                vdipoles = torch.tensor(vdata[1].to(device).float()/29.5564)
                if loss_type == "SQRT":
                    vdipoles = torch.pow(vdipoles,0.5)
                vtensors = torch.log10(vtensors)
                vtensors = vtensors+input_shift
                vtensors = vtensors/torch.max(vtensors).item()
                vmu, vlog_var, _ = VAEModel.encode(vtensors)
                vdipole_input = torch.cat((vmu,vlog_var),1)
                #Calculate dipole moments from data
                vmoment = dipole_model(vdipole_input)
                for pred_dipole in vmoment:
                    predicted_dipoles.append(pred_dipole)
                #Calculate loss
                vloss = dipole_model.loss_function(vmoment,vdipoles)
            # Compute the loss and its gradients
                running_vloss += vloss
        torch.save(predicted_dipoles,dipoles_save_path)
        avg_vloss = running_vloss / (i + 1)
        wandb.log({"AVG Loss":avg_loss,"Validation Loss":avg_vloss})

        # Log the running loss averaged per batch
        # for both training and validation


        # Track best performance, and save the Model's state
        if avg_vloss < best_vloss:
            best_vloss = avg_vloss
            torch.save(dipole_model.state_dict(), check_path)
            print(epoch_number, flush=True)
            print("SAVED", flush=True)
        epoch_number += 1
    wandb.finish()