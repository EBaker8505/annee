import torch
from torch import nn
from torch.nn import functional as f
import math

class DipoleNN(nn.Module):


    def __init__(self,
                 in_channels: int,
                 hidden_dims: list = None,
                 **kwargs) -> None:
        super(DipoleNN, self).__init__()
        self.in_channels = in_channels
        # BUILDING FORWARD PASS #
        layers = []
        if len(hidden_dims) != 0:
            layers.append(nn.Sequential(nn.Linear(self.in_channels,hidden_dims[0]),
                # nn.BatchNorm1d(hidden_dims[0]),
                nn.ReLU()))
            for i in range(len(hidden_dims)-1):
                layers.append(nn.Sequential(nn.Linear(hidden_dims[i],hidden_dims[i+1]),
                    # nn.BatchNorm1d(hidden_dims[i+1]),
                    nn.ReLU()))
            layers.append(nn.Linear(hidden_dims[-1],1))
        else:
            layers.append(nn.Linear(self.in_channels,1))
        self.forward_network = nn.Sequential(*layers)
        print(self.forward_network)

    def forward(self, input: torch.Tensor, **kwargs):
        output = self.forward_network(input)
        return output

    def loss_function(self,
                      *args,
                      **kwargs) -> dict:
        moments = args[0].squeeze(1)
        dipoles = args[1]
        loss_function = torch.nn.MSELoss()
        loss = loss_function(moments, dipoles)
        return loss

class VanillaVAE(nn.Module):


    def __init__(self,
                 in_channels: int,
                 latent_dim: int,
                 mat_dim: int,
                 kld_weight: float,
                 hidden_dims: list = None,
                 **kwargs) -> None:
        super(VanillaVAE, self).__init__()
        self.anneal = 0
        self.latent_dim = latent_dim
        self.mat_dim = mat_dim
        self.kld_weight = kld_weight
        modules = []
        # Build Encoder, THIS ENCODER IS INTENDED TO WORK FOR AN INPUT SIZE OF 128!! ##
        modules.append(nn.Sequential(
            nn.Conv3d(in_channels, out_channels=hidden_dims[0],kernel_size= 3, stride= 1),
            nn.BatchNorm3d(hidden_dims[0]),
            nn.LeakyReLU()))
        #^ OUTPUT Bxh[0]x126x126x126
        modules.append(nn.Sequential(
            nn.Conv3d(hidden_dims[0],out_channels=hidden_dims[1],kernel_size = 3, stride=1),
            nn.BatchNorm3d(hidden_dims[1]),
            nn.LeakyReLU()))
        #^ OUTPUT Bxh[1]x124x124x124
        self.enc1 = nn.Sequential(*modules)
        modules = []
        self.pool1 = nn.MaxPool3d(kernel_size=4,stride=4,padding=0,dilation=1,return_indices=True)
        #^ OUTPUT Bxh[1]x31x31x31
        modules.append(nn.Sequential(
            nn.Conv3d(hidden_dims[1], out_channels=hidden_dims[2],kernel_size= 4, stride= 1),
            nn.BatchNorm3d(hidden_dims[2]),
            nn.LeakyReLU()))
        #^ OUTPUT Bxh[2]x28x28x28
        modules.append(nn.Sequential(
            nn.Conv3d(hidden_dims[2],out_channels=hidden_dims[3],kernel_size = 3, stride=1),
            nn.BatchNorm3d(hidden_dims[3]),
            nn.LeakyReLU()))    
        #^ OUTPUT Bxh[3]x26x26x26
        self.enc2 = nn.Sequential(*modules)
        modules = []
        self.pool2 = nn.MaxPool3d(kernel_size=4,stride=2,padding=0,dilation=1,return_indices=True)
        #^ OUTPUT Bxh[3]x12x12x12
        modules.append(nn.Sequential(
            nn.Conv3d(hidden_dims[3], out_channels=hidden_dims[4],kernel_size= 3, stride= 1),
            nn.BatchNorm3d(hidden_dims[4]),
            nn.LeakyReLU()))
        #^ OUTPUT Bxh[4]x10x10x10
        modules.append(nn.Sequential(
            nn.Conv3d(hidden_dims[4],out_channels=hidden_dims[4],kernel_size = 2, stride=2),
            nn.BatchNorm3d(hidden_dims[4]),
            nn.LeakyReLU()))
        #^ OUTPUT Bxh[4]x5x5x5
        self.enc3 = nn.Sequential(*modules)
        self.fc_mu = nn.Linear(hidden_dims[-1]*5**3, latent_dim)
        self.fc_var = nn.Linear(hidden_dims[-1]*5**3, latent_dim)
        #^ OUTPUT Bxlatent_dim #
        # Build Decoder
        modules = []

        self.decoder_input = nn.Linear(latent_dim, hidden_dims[-1] * 5**3)

        hidden_dims.reverse()

        modules.append(nn.Sequential(
            nn.ConvTranspose3d(hidden_dims[0], out_channels=hidden_dims[0],kernel_size= 2, stride= 2),
            nn.BatchNorm3d(hidden_dims[0]),
            nn.LeakyReLU()))
        #^ OUTPUT Bxh[0]x10x10x10
        modules.append(nn.Sequential(
            nn.ConvTranspose3d(hidden_dims[0],out_channels=hidden_dims[1],kernel_size = 3, stride=1),
            nn.BatchNorm3d(hidden_dims[1]),
            nn.LeakyReLU()))
        #^ OUTPUT Bxh[1]x12x12x12
        self.dec1 = nn.Sequential(*modules)
        self.unpool1 = nn.MaxUnpool3d(kernel_size=4,stride=2,padding=0)
        #^ OUTPUT Bxh[1]x26x26x26
        modules = []
        modules.append(nn.Sequential(
            nn.ConvTranspose3d(hidden_dims[1], out_channels=hidden_dims[2],kernel_size= 3, stride= 1),
            nn.BatchNorm3d(hidden_dims[2]),
            nn.LeakyReLU()))
        #^ OUTPUT Bxh[2]x28x28x28
        modules.append(nn.Sequential(
            nn.ConvTranspose3d(hidden_dims[2],out_channels=hidden_dims[3],kernel_size = 4, stride=1),
            nn.BatchNorm3d(hidden_dims[3]),
            nn.LeakyReLU()))
        #^ OUTPUT Bxh[3]x31x31x31
        self.dec2 = nn.Sequential(*modules)
        self.unpool2 = nn.MaxUnpool3d(kernel_size=4,stride=4,padding=0)
        #^ OUTPUT Bxh[3]x124x124
        modules = []
        modules.append(nn.Sequential(
            nn.ConvTranspose3d(hidden_dims[3], out_channels=hidden_dims[4],kernel_size= 3, stride= 1),
            nn.BatchNorm3d(hidden_dims[4]),
            nn.LeakyReLU()))
        #^ OUTPUT Bxh[4]x126x126x126
        modules.append(nn.Sequential(
            nn.ConvTranspose3d(hidden_dims[4],out_channels=1,kernel_size = 3, stride=1),
            nn.BatchNorm3d(1),
            nn.LeakyReLU(),
            nn.Tanh()))
        #^ OUTPUT Bx1x128x128x128
        self.dec3 = nn.Sequential(*modules)
    def encode(self, input: torch.Tensor) -> list[torch.Tensor]:
        """
        Encodes the input by passing through the encoder network
        and returns the latent codes.
        :param input: (Tensor) Input tensor to encoder [N x C x H x W]
        :return: (Tensor) List of latent codes
        """
        input = input.unsqueeze(1)
        encode1 = self.enc1(input)
        encode2, ind1 = self.pool1(encode1)
        encode3 = self.enc2(encode2)
        encode4, ind2 = self.pool2(encode3)
        result = self.enc3(encode4)
        result = torch.flatten(result, start_dim=1)

        # Split the result into mu and var components
        # of the latent Gaussian distribution
        mu = self.fc_mu(result)
        log_var = self.fc_var(result)
        log_var = torch.clamp(log_var, max = 10)
        return [mu, log_var, ind1, ind2]
    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        """
        Reparameterization trick to sample from N(mu, var) from
        N(0,1).
        :param mu: (Tensor) Mean of the latent Gaussian [B x D]
        :param logvar: (Tensor) Standard deviation of the latent Gaussian [B x D]
        :return: (Tensor) [B x D]
        """
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return eps * std + mu
