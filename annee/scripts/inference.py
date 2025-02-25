import torch
import argparse
from pathlib import Path
from dipole.dipole_model_log import LogVAE
from dipole.dipole_model_log import DipoleNN
from dataset import EDDataset
from dipole.dipole_dataset import DipoleDataset
from torch.utils.data import DataLoader
from train import get_rot_mat
from train import rotate_batch
import random

def check_VAE():
    dataset = EDDataset(data_path)
    dataloader = DataLoader(dataset,num_workers=1,batch_size=1)
    benchlist = []
    charges = []
    for i, data in enumerate(dataloader):
        data = data.to(device)
        data = torch.log10(data)
        data = data + 13
        data = data/(torch.max(data))
        charges.append(torch.sum(data).item())
        # data = rotate_batch(data,torch.tensor(random.randint(0,360)),torch.tensor(random.randint(0,360))
        #                     ,torch.tensor(random.randint(0,360)),data.shape[0],device)
        output, input, mu, log_var = [x.detach() for x in model(data)]
        loss = model.loss_function(output,input,mu,log_var)['Reconstruction_Loss']
        norm_output = torch.div(output,torch.sum(output))
        norm_input = torch.div(input,torch.sum(input))
        score = torch.sum(torch.abs(torch.subtract(norm_output,norm_input)))*100
        benchlist.append(score.item())
        if i%1000 == 0:
            print(i, "/", 20000)
            print(benchlist[-1])
            torch.save(benchlist,out_path)
        del data
        del norm_output
        del norm_input
        del score

def check_dipole_model():
    dataset = DipoleDataset(data_path,dipoles_path)
    dataloader = DataLoader(dataset,num_workers=1,batch_size=64)
    dipole_model = DipoleNN(in_channels=2048,hidden_dims=[2048,256,16]).to(device)
    dipole_model.load_state_dict(torch.load(dipole_model_path, weights_only=True,map_location=device))
    dipole_model.eval()
    benchlist = []
    for i, data in enumerate(dataloader):
            tensor = data[0].to(device)
            dipoles = data[1].to(device)
            tensor = torch.log10(tensor)
            tensor = tensor + 13
            tensor = tensor/(torch.max(tensor))
            # data = rotate_batch(data,torch.tensor(random.randint(0,360)),torch.tensor(random.randint(0,360))
            #                     ,torch.tensor(random.randint(0,360)),data.shape[0],device)
            mu, logvar, _ = model.encode(tensor)
            dipole_input = torch.cat((mu,logvar),1)
            moments = dipole_model(dipole_input)
            for j,moment in enumerate(moments):
                benchlist.append([moment.item(),dipoles[j].item()])
            del data
            del tensor
            del moments
    torch.save(benchlist,out_path)
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_path",
                        type=Path,
                        help="Path to input data (val/test).",
                        default=Path("/home/eb883/rds/rds-mphil-rkVIP0ZCj0k/ellis/Matrices_64/val_data"))
    parser.add_argument("--out_path",
                        type=Path,
                        help="Path to store the output loss",
                        default=Path("dipoles-witheval.pt"))
    parser.add_argument("--model_path",
                        type=Path,
                        help="Path to the VAE",
                        default=Path("model.pt"))
    parser.add_argument("--dipole_model_path",
                        type=Path,
                        help="Path to the dipole model",
                        default=Path("dipole_model.pt"))
    parser.add_argument("--dipoles_path",
                        type=Path,
                        help="Path to the data indices",
                        default=Path("/home/eb883/rds/rds-mphil-rkVIP0ZCj0k/ellis/Matrices_64/val_dipoles"))

    args: argparse.Namespace = parser.parse_args()
    data_path = args.data_path
    out_path = args.out_path
    model_path = args.model_path
    dipole_model_path = args.dipole_model_path
    dipoles_path = args.dipoles_path
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = LogVAE(in_channels=1,latent_dim=1024,kld_weight=0.005,mat_dim=128,hidden_dims=[16,32,64,128,256]).to(device)
    model.load_state_dict(torch.load(model_path,weights_only=True,map_location=device))
    model.eval()
    check_dipole_model()

    