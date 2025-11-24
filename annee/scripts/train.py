import json
import wandb
import csv
from datetime import datetime
from dataset import IndexedDataset
import argparse
from pathlib import Path
import matplotlib
from matplotlib import pyplot as plt
from model import LogVAE
from model import PatchVAE
from model import ANNEEForm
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

def CreateDataLoader(dataset,batch_size):
    loader = DataLoader(dataset,batch_size=batch_size,shuffle=False,num_workers=4,prefetch_factor=6,collate_fn=pad_collate_fn_3d)
    return loader

def train_one_epoch(epoch,step_total):
    running_loss = 0.
    last_loss = 0.
        # Here, we use enumerate(training_loader) instead of
        # iter(training_loader) so that we can track the batch
        # index and do some intra-epoch reporting

    for i, indexed_data in enumerate(training_loader):
        step_total+=1
        model.kld_weight = kld_weight*((step_total/warmup_time)**2)/(1+(step_total/warmup_time)**2)
        optimizer.zero_grad()
            # Zero your gradients for every batch!
        data = indexed_data[0].to(device)
        #Preventing tensors that are too large from passing through and causing OOM errors
        _, H, W, D = data.shape
        if H > 128 or W > 128 or D > 128:
            continue
        data_sizes = mat_sizes[indexed_data[1]].to(device)
        key_padding_mask, padding_mask = get_padding_mask(data.shape,data_sizes,kernel_size)
        key_padding_mask = key_padding_mask.to(device)
        padding_mask = padding_mask.to(device)
            # Make predictions for this batch
        #Modifying the data to assist with learning#
        with torch.autocast(device_type="cuda",dtype=torch.bfloat16):
            data = torch.log(torch.abs(data))
            data = data+torch.abs(torch.min(data))
            data = data/(torch.max(torch.abs(data))) 
            output, input, mu, log_var, latent_vector = model(data,key_padding_mask,False,True)
            # Compute the loss and its gradients - Here we compute loss based on unrotated sample as 
            # this will ideally yield a rotationally invariant latent space
            loss_out = model.loss_function(output, input, mu, log_var, padding_mask, key_padding_mask)
        loss = loss_out['loss']
        loss.backward()
        wandb.log({"KLD Loss":loss_out['KLD'],"Reconstruction Loss":loss_out['Reconstruction_Loss'],"Loss":loss_out['loss'],
                   "KLD_weight":kld_weight*((step_total/warmup_time)**2)/(1+(step_total/warmup_time)**2)})
        # Adjust learning weights
        optimizer.step()
        # Gather data and report
        running_loss += loss.item()
        if i % 1000 == 0:
            last_loss = running_loss / (1000) # loss per batch
            print('  batch {} loss: {}'.format(i + 1, last_loss))
            running_loss = 0.
        del data
        del padding_mask
        del output
        del input
        del mu
        del log_var
        del key_padding_mask
    scheduler.step()
    return last_loss, step_total

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_path",
                        type=Path,
                        help="Path to the data folder with val_data and train_data inside.",
                        default=Path("/home/eb883/rds/rds-mphil-rkVIP0ZCj0k/ellis/annee/annee/data/Matrices_raw"))
    parser.add_argument("--model_path",
                        type=Path,
                        help="Location of the folder containing config.yaml and model.pt (if first run then model.pt will be created)",
                        default=Path("/home/eb883/rds/rds-mphil-rkVIP0ZCj0k/ellis/annee/annee/runs/TransformerModels/ANNEE-FormKernel16"))
    parser.add_argument("--name",
                        type=str,
                        help="Name of WANDB run",
                        default="Trial run")       
    args: argparse.Namespace = parser.parse_args()
    data_path = args.data_path
    model_path = args.model_path
    name = args.name
    #LOAD HYPERPARAMS#
    check_path = model_path / "model.pt"
    config_path = model_path / "config.yaml"
    train_path = data_path / "train_data"
    val_path = data_path / "val_data"
    train_inds = data_path / "train_inds"
    val_inds = data_path / "val_inds"

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    config = yaml.safe_load(open(config_path))
    lr = config['train']['learning_rate']
    EPOCHS = config['train']['epochs']
    gamma = config['train']['gamma']
    kld_weight = float(config['train']['kld_weight'])
    warmup_time = float(config['train']['warmup_time'])
    batch_size = config['train']['batch_size']

    token_dimension = config['model']['token_dimension']
    num_transformer_blocks = config['model']['num_transformer_blocks']
    num_transformer_heads = config['model']['num_transformer_heads']
    feed_forward_ratio = config['model']['feed_forward_ratio']
    max_input_size = config['model']['max_input_size']
    kernel_size = config['model']['kernel_size']
    kernel_overlap = config['model']['kernel_overlap']
    latent_dim = config['model']['latent_dim']
    pool_method = config['model']['pool_method']
    print("Train params: ", config['train'])
    print("Model params", config['model'])


    #Define pad_collate_fn_3d based on the kernel size used by the model#
    def pad_collate_fn_3d(batch):
        """
        Pads a list of 3D tensors (C, H, W) or (T, H, W)
        to the maximum shape along each dimension in the batch.
        """
        # Determine max shape across batch
        indices = [data[1] for data in batch]
        tensors = [data[0] for data in batch]
        max_shape = [max(sizes) for sizes in zip(*[x[0].shape for x in batch])]

        pad_value = torch.min(tensors[0])
        Cmax, Hmax, Wmax = max_shape

        Cmax+= kernel_size-(Cmax % kernel_size)
        Hmax+= kernel_size-(Hmax % kernel_size)
        Wmax+= kernel_size-(Wmax % kernel_size)

        padded_batch = []
        for tensor in tensors:
            C, H, W = tensor.shape
            # pad format: (W_left, W_right, H_top, H_bottom, C_front, C_back)
            pad_sizes = (0, Wmax - W, 0, Hmax - H, 0, Cmax - C)
            padded = f.pad(tensor, pad_sizes, value=pad_value)
            padded_batch.append(padded)

        return torch.stack(padded_batch), indices

    #LOAD DATASETS#
    training_data = IndexedDataset(train_path,train_inds)
    validation_data = IndexedDataset(val_path,val_inds)
    training_loader = CreateDataLoader(training_data,batch_size)
    validation_loader = CreateDataLoader(validation_data,batch_size)
    #LOAD MODEL#
    model = ANNEEForm(latent_dim=latent_dim,kld_weight=kld_weight,num_transformer_blocks=num_transformer_blocks,
    num_transformer_heads=num_transformer_heads,feed_forward_ratio=feed_forward_ratio,kernel_size=kernel_size,token_dimension=token_dimension,
    kernel_overlap = kernel_overlap,device=device,pool_method=pool_method,raw=True).to(device)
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
        # Disable gradient computation and reduce memory consumption.
        with torch.no_grad():
            for i, vindexed_data in enumerate(validation_loader):
                optimizer.zero_grad()
                vdata = vindexed_data[0].to(device)
                _, H, W, D = vdata.shape
                if H > 128 or W > 128 or D > 128:
                    continue
                vindices = vindexed_data[1]
                vdata_sizes = mat_sizes[vindexed_data[1]].to(device)
                vkey_padding_mask, vpadding_mask = get_padding_mask(vdata.shape,vdata_sizes,kernel_size)
                vkey_padding_mask = vkey_padding_mask.to(device)
                vpadding_mask = vpadding_mask.to(device)
                with torch.autocast(device_type="cuda",dtype=torch.bfloat16):
                    vdata = torch.log(torch.abs(vdata))
                    vdata = vdata+torch.abs(torch.min(vdata))
                    vdata = vdata/(torch.max(torch.abs(vdata)))
                    voutput, vinput, vmu, vlog_var, latent_vector = model(vdata,vkey_padding_mask,False,True)

                # Compute the loss and its gradients
                    vloss = model.loss_function(voutput, vinput, vmu, vlog_var, vpadding_mask, vkey_padding_mask)
                    running_vloss += vloss['loss']
                    wandb.log({"VKLD Loss":vloss['KLD'],"V Reconstruction Loss":vloss['Reconstruction_Loss'],"V Loss":vloss['loss']})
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
        if avg_vloss < best_vloss:
            best_vloss = avg_vloss
            torch.save(model.state_dict(), check_path)
            print(epoch_number, flush=True)
            print("SAVED", flush=True)
        epoch_number += 1
    wandb.finish()

#EXECUTION COMMAND: python scripts/train.py --checkpoint_path /rds/project/rds-rkVIP0ZCj0k/ellis/annee/annee/runs/ANNEE-Form12/model-comp0.1.pt --train_path /home/eb883/rds/rds-mphil-rkVIP0ZCj0k/ellis/annee/annee/data/Matrices_64/train_data --config /rds/project/rds-rkVIP0ZCj0k/ellis/annee/annee/runs/ANNEE-Form12/config.yaml --validation_path /home/eb883/rds/rds-mphil-rkVIP0ZCj0k/ellis/annee/annee/data/Matrices_64/val_data --name "First Trial"