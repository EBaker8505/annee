import torch
import argparse
from pathlib import Path
from model import VanillaVAE
from dataset import EDDataset
from torch.utils.data import DataLoader
from train import get_rot_mat
from train import rotate_batch
import random

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_path",
                        type=Path,
                        help="Path to input data (val/test).",
                        default=Path("/home/eb883/rds/rds-mphil-rkVIP0ZCj0k/ellis/Matrices/val_data"))
    parser.add_argument("--out_path",
                        type=Path,
                        help="Path to store the output loss",
                        default=Path("inference.pt"))
    parser.add_argument("--model_path",
                        type=Path,
                        help="Path to the VAE",
                        default=Path("model.pt"))

    args: argparse.Namespace = parser.parse_args()
    data_path = args.data_path
    out_path = args.out_path
    model_path = args.model_path
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = VanillaVAE(in_channels=1,latent_dim=3600,kld_weight=0.005,mat_dim=128,hidden_dims=[32, 64, 128, 256, 512]).to(device)
    model.load_state_dict(torch.load(model_path,weights_only=True,map_location=torch.device('cpu')))
    model.eval()
    dataset = EDDataset(data_path)
    dataloader = DataLoader(dataset,num_workers=1,batch_size=1)

    benchlist = []
    charges = []
    for i, data in enumerate(dataloader):
        data = data.to(device)
        charges.append(torch.sum(data).item())
        # data = rotate_batch(data,torch.tensor(random.randint(0,360)),torch.tensor(random.randint(0,360))
        #                     ,torch.tensor(random.randint(0,360)),data.shape[0],device)
        output, input, mu, log_var = [x.detach() for x in model(data)]
        # loss = model.loss_function(output,input,mu,log_var)['Reconstruction_Loss']
        norm_output = torch.div(output,torch.sum(output))
        norm_input = torch.div(input,torch.sum(input))
        score = torch.sum(torch.abs(torch.subtract(norm_output,norm_input)))*100
        benchlist.append(score.item())
        if i%1000 == 0:
            print(i, "/", 20000)
            torch.save(benchlist,out_path)
        del data
        del norm_output
        del norm_input
        del score
    