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
from model import LogVAE
import scipy
from scipy.ndimage import rotate
import random
import yaml
from torch.optim.lr_scheduler import ExponentialLR
from torch.nn import functional as f

def CreateDataLoader(dataset,batch_size):
    loader = DataLoader(dataset,batch_size=batch_size,shuffle=False,num_workers=4,prefetch_factor=4)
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

def get_rot_mat(theta,phi,psi,batch_size,device):
    tens1 = torch.tensor(1).to(device)
    tens0 = torch.tensor(0).to(device)
    theta = theta.to(device)
    psi = psi.to(device)
    phi = phi.to(device)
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

def rotate_batch(batch,theta,phi,psi,batch_size,device):
    rot_mat = get_rot_mat(theta,phi,psi,batch_size,device)
    norm_grid = f.affine_grid(rot_mat,batch.unsqueeze(1).size(),align_corners=False)
    rotated_mat = f.grid_sample(batch.unsqueeze(1).half(),norm_grid.half(),mode='bilinear',align_corners=False,padding_mode="border")
    return rotated_mat.squeeze(1)

def train_one_epoch(epoch):
    running_loss = 0.
    last_loss = 0.
        # Here, we use enumerate(training_loader) instead of
        # iter(training_loader) so that we can track the batch
        # index and do some intra-epoch reporting
    for i, data in enumerate(training_loader):
        if epoch == 1:
            if i < warmup_time:
                model.kld_weight = 0
            else:
                model.kld_weight = kld_weight*(((i-warmup_time)/100)**2)/(1+((i-warmup_time)/100)**2)
        else:
            model.kld_weight = kld_weight
            # Zero your gradients for every batch!
        optimizer.zero_grad()
            # Make predictions for this batch
        data = data.to(device)
        #Modifying the data to assist with learning#
        data = torch.log(data)
        data = data+torch.abs(torch.min(data))
        if divide:
            data = data/(torch.max(torch.abs(data)))
        # input_data = rotate_batch(data,torch.tensor(3-random.random()*6),torch.tensor(3-random.random()*6),torch.tensor(3-random.random()*6),data.shape[0],device)
        output, input, mu, log_var = model(data)
        # Compute the loss and its gradients - Here we compute loss based on unrotated sample as 
        # this will ideally yield a rotationally invariant latent space
        loss_out = model.loss_function(output, input, mu, log_var)
        loss = loss_out['loss']
        loss.backward()
        wandb.log({"KLD Loss":loss_out['KLD'],"Reconstruction Loss":loss_out['Reconstruction_Loss'],"Loss":loss_out['loss']})
        # Adjust learning weights
        optimizer.step()
        # Gather data and report
        running_loss += loss.item()
        if i % 1000 == 0:
            last_loss = running_loss / 1000 # loss per batch
            print('  batch {} loss: {}'.format(i + 1, last_loss))
            running_loss = 0.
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
                        default=Path("/home/eb883/rds/rds-mphil-rkVIP0ZCj0k/ellis/annee/annee/runs/FasterModel/model.pt"))
    parser.add_argument("--validation_path",
                        type=Path,
                        help="Path to the validation data folder.",
                        default=Path("/home/eb883/rds/rds-mphil-rkVIP0ZCj0k/ellis/Matrices_64/val_data"))
    parser.add_argument("--config",
                        type=Path,
                        help="Location of config.yaml file containing hyperparameters.",
                        default=Path("/home/eb883/rds/rds-mphil-rkVIP0ZCj0k/ellis/annee/annee/runs/FasterModel/config.yaml"))
    parser.add_argument("--name",
                        type=str,
                        help="Name of WANDB run",
                        default="Trial run")
    args: argparse.Namespace = parser.parse_args()
    train_path = args.train_path
    check_path = args.checkpoint_path
    val_path = args.validation_path
    config_path = args.config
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
    kld_weight = float(config['model']['kld_weight'])
    input_shift = config['model']['input_shift']
    loss_type = config['train']['loss_type']
    diff_weight = config['train']['diff_weight']
    warmup_time = float(config['model']['warmup_time'])
    divide = config['model']['divide']
    print("Train params: ", config['train'])
    print("Model params", config['model'])
    #LOAD DATASETS#
    training_data = EDDataset(train_path)
    validation_data = EDDataset(val_path)
    training_loader = CreateDataLoader(training_data,batch_size)
    validation_loader = CreateDataLoader(validation_data,batch_size)
    #LOAD MODEL#
    model = LogVAE(in_channels=1,latent_dim=latent_dim,mat_dim=mat_dim,kld_weight=kld_weight,
                   hidden_dims=h_dims,loss_type=loss_type,diff_weight=diff_weight).to(device)
    if check_path.exists():
        model.load_state_dict(torch.load(check_path, weights_only=True))
        print("Loaded model from checkpoint")
    else:
        print("No existing checkpoint found, loaded new model")
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = ExponentialLR(optimizer,gamma=gamma)
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    epoch_number = 0
    best_vloss = 1_000_000.

    wandb.login()
    wandb.init(project="First Training Attempt", config={"learning_rate":lr,"epochs":EPOCHS}, name=name)

    for epoch in range(EPOCHS):
        print('EPOCH {}:'.format(epoch_number + 1), flush=True)

        # Make sure gradient tracking is on, and do a pass over the data
        model.train(True)
        avg_loss = train_one_epoch(epoch_number+1)

        running_vloss = 0.0
        # Set the model to evaluation mode, disabling dropout and umath.sing population
        # statistics for batch normalization.
        model.eval()
        # Disable gradient computation and reduce memory consumption.
        with torch.no_grad():
            for i, vdata in enumerate(validation_loader):
                vdata = vdata.to(device)
                vdata = torch.log(vdata)
                vdata = vdata+input_shift
                if divide:
                    vdata = vdata/(torch.max(torch.abs(vdata)))
                voutput, vinput, vmu, vlog_var = model(vdata)

            # Compute the loss and its gradients
                vloss = model.loss_function(voutput, vinput, vmu, vlog_var)['loss']
                running_vloss += vloss
                if i == 0:
                    rinput = vinput[0]
                    routput = voutput[0]
                    accuracy = model.find_reconstruction_accuracy(rinput,routput)
                    #wandb.log({"Reconstruction Accuracy":accuracy})
        avg_vloss = running_vloss / (i + 1)
        # Log the running loss averaged per batch
        # for both training and validation
        wandb.log({"AVG Loss":avg_loss,"AVG Validation Loss":avg_vloss})

        # Track best performance, and save the model's state
        if avg_vloss < best_vloss:
            best_vloss = avg_vloss
            torch.save(model.state_dict(), check_path)
            print(epoch_number, flush=True)
            print("SAVED", flush=True)
        epoch_number += 1
    wandb.finish()