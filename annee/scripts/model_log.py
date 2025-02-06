import torch
from torch import nn
from torch.nn import functional as F
import math

class LogVAE(nn.Module):


    def __init__(self,
                 in_channels: int,
                 latent_dim: int,
                 mat_dim: int,
                 kld_weight: float,
                 loss_type: str = "Normal",
                 hidden_dims: list = None,
                 diff_weight: float = 0.,
                 input_shift: float = 0.,
                 **kwargs) -> None:
        super(LogVAE, self).__init__()
        self.anneal = 0
        self.latent_dim = latent_dim
        self.mat_dim = mat_dim
        self.kld_weight = kld_weight
        self.loss_type = loss_type
        self.diff_weight = diff_weight
        self.hidden_dims = hidden_dims
        self.shift = input_shift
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

    def decode(self, z: torch.Tensor, ind1, ind2) -> torch.Tensor:
        """
        Maps the given latent codes
        onto the image space.
        :param z: (Tensor) [B x D]
        :return: (Tensor) [B x C x H x W]
        """
        result = self.decoder_input(z)
        result = result.view(-1, self.hidden_dims[0], 5, 5, 5)
        decode1 = self.dec1(result)
        decode2 = self.unpool1(decode1, ind2)
        decode3 = self.dec2(decode2)
        decode4 = self.unpool2(decode3, ind1)
        result = self.dec3(decode4)
        return result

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

    def forward(self, input: torch.Tensor, **kwargs) -> list[torch.Tensor]:
        input = input.unsqueeze(1)
        mu, log_var, ind1, ind2 = self.encode(input)
        z = self.reparameterize(mu, log_var)
        return  [self.decode(z, ind1, ind2), input, mu, log_var]

    def create_diff_matrix(self, input: torch.Tensor) -> list[torch.Tensor]:
        z_diff = torch.zeros(input.shape)
        y_diff = torch.zeros(input.shape)
        x_diff = torch.zeros(input.shape)
        size = input[0][0].shape[0]-1
        for n, tensor in enumerate(input):
            tensor = tensor.squeeze(0)
            for i, a in enumerate(tensor):
                if i ==size:
                    continue
                for j, b in enumerate(a):
                    if j == size:
                        continue
                    for k, c in enumerate(b):
                        if k == size:
                            continue
                        z_diff[n][0][i][j][k] = tensor[i+1][j][k]-c
                        y_diff[n][0][i][j][k] = tensor[i][j+1][k]-c
                        x_diff[n][0][i][j][k] = tensor[i][j][k+1]-c
        return [z_diff,y_diff,x_diff]
    
    def loss_function(self,
                      *args,
                      **kwargs) -> dict:
        """
        Computes the VAE loss function.
        KL(N(\mu, \sigma), N(0, 1)) = \log \frac{1}{\sigma} + \frac{\sigma^2 + \mu^2}{2} - \frac{1}{2}
        :param args:
        :param kwargs:
        :return:
        """
        recons = args[0]
        input = args[1]
        mu = args[2]
        log_var = args[3]

        #Logs input and then shifts it upwards in order to regularise the data and to maintain the centre at higher
        #magnitude#
        log_input = torch.log10(input) + self.shift
        recons_loss =F.mse_loss(recons, log_input)

        #TRYING TO SMOOTH THE RECONSTRUCTED SURFACE BY LEARNING THE DERIVATIVE#
        if self.diff_weight > 0:
            diff_loss = 0
            diff_input = torch.diff(input,n=1,dim=2)
            diff_input = torch.diff(diff_input,n=1,dim=3)
            diff_input = torch.diff(diff_input,n=1,dim=4)

            diff_recons = torch.diff(recons,n=1,dim=2)
            diff_recons= torch.diff(diff_recons,n=1,dim=3)
            diff_recons = torch.diff(diff_recons,n=1,dim=4)
            diff_loss = F.mse_loss(diff_recons,diff_input)
        else:
            diff_loss = 0
        kld_loss = torch.mean(-0.5 * torch.sum(1 + log_var - mu ** 2 - log_var.exp(), dim = 1), dim = 0)

        loss = recons_loss + self.kld_weight * kld_loss + self.diff_weight * diff_loss
        return {'loss': loss, 'Reconstruction_Loss':recons_loss.detach(), 'KLD': kld_loss.detach()}

    def sample(self,
               num_samples:int,
               current_device: int, **kwargs) -> torch.Tensor:
        """
        Samples from the latent space and return the corresponding
        image space map.
        :param num_samples: (Int) Number of samples
        :param current_device: (Int) Device to run the model
        :return: (Tensor)
        """
        z = torch.randn(num_samples,
                        self.latent_dim)

        z = z.to(current_device)

        samples = self.decode(z)
        return samples

    def reconstruct_density(self,input : torch.Tensor) -> torch.Tensor:
        """
        Reconstructs Density as usual, however also takes correct shift
        and exponent to yield a Physically meaningful representation
        """
        input = input.unsqueeze(1)
        mu, log_var, ind1, ind2 = self.encode(input)
        z = self.reparameterize(mu, log_var)
        output = self.decode(z, ind1, ind2)-self.shift
        exp_output = torch.pow(10,output)
        return exp_output
    
    def find_recontsruction_accuracy(self, input : torch.Tensor, output : torch.Tensor) -> float:
        reconstruction = self.reconstruct_density(output)
        divisor = torch.sum(input)
        error = torch.sum(torch.abs(torch.subtract(input,reconstruction)))/divisor.item()
        accuracy = 100-error
        return accuracy