import torch

from ignite.engine import *
from ignite.metrics import *
import torch
import argparse
from pathlib import Path
from model import LogVAE
from dataset import EDDataset
from torch.utils.data import DataLoader
from torch import nn


def check_VAE():
    with torch.no_grad():
        dataset = EDDataset(data_path)
        dataloader = DataLoader(dataset,num_workers=1,batch_size=64)
        benchlist = []
        for i, data in enumerate(dataloader):
            scores = []
            input = data.float().unsqueeze(1).to(device)
            data = torch.log(input).squeeze(1)
            data = data+13
            max = torch.max(torch.abs(data))
            data = data/max
            output, _, _, _ = [x.detach() for x in model(data)]
            output = output*max
            output = output-13
            output = torch.pow(2.718282,output)
            scores = default_evaluator.run([[output, input]]).metrics
            scores = scores.copy()

            benchlist.append(scores)
            print(i, "/", 314)
            print(benchlist[-1])
            del data
            del output
            del input
            del scores
    torch.save(benchlist,out_path)
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_path",
                        type=Path,
                        help="Path to input data (val/test).",
                        default=Path("/home/eb883/rds/rds-mphil-rkVIP0ZCj0k/ellis/Matrices_64/test_data"))
    parser.add_argument("--out_path",
                        type=Path,
                        help="Path to store the output loss",
                        default=Path("inference_metrics.pt"))
    parser.add_argument("--model_path",
                        type=Path,
                        help="Path to the VAE",
                        default=Path("model.pt"))

    args: argparse.Namespace = parser.parse_args()
    data_path = args.data_path
    out_path = args.out_path
    model_path = args.model_path

    # create default evaluator for doctests

    def eval_step(engine, batch):
        return batch

    #Setting up metrics#
    default_evaluator = Engine(eval_step)
    ssim_metric = SSIM(data_range=1.0,ndims=3)
    psnr_metric = PSNR(data_range=1.0)
    ssim_metric.attach(default_evaluator, 'ssim')
    psnr_metric.attach(default_evaluator, 'psnr')

    #Setting up model#
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = LogVAE(in_channels=1,latent_dim=32,kld_weight=0.005,mat_dim=128,hidden_dims=[32,64,128,256,512,256],activation_function=nn.LeakyReLU(),pool_kernel_dims=[]).to(device)
    model.load_state_dict(torch.load(model_path,weights_only=True,map_location=device))
    model.eval()
    check_VAE()