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
                 activation_function = nn.LeakyReLU(),
                 pool_kernel_dims: list = None,
                 **kwargs) -> None:
        """
        The initialisation for the VAE.
        in_channels : Number of input channels to model (typically 1)

        latent_dim : Dimensionality of latent space vectors mu and log_var. 1024 has been found to be  good fit

        mat_dim : The dimensions of the input tensor, here 64 is one of the only usable dimensions to allow proper recontsruction

        loss_type : Defines what operations to use before loss. (Normal is nothing). SQRT is square rooting

        hidden_dims : List of length 5 defining the dimensions of the hidden layers for the convolution and deconvolution layers, e.g. [a,b,c,d,e]
        
        diff_weight : The weighting to put on the differential loss term in the loss funciton - if 0 then none, if v. large then model would learn 
        to reconstruct differential rather than raw value
        
        activation_function : What activation function to use on each layer. Final layer does have one as output is between 0 and 1

        pool_kernel_dims : Size of kernel cubes to use in the final smoothing step - bigger = larger box to average over. MUST BE ODD NUMBERS!!
        """
        super(LogVAE, self).__init__()
        self.anneal = 0
        self.latent_dim = latent_dim
        self.mat_dim = mat_dim
        self.kld_weight = kld_weight
        self.loss_type = loss_type
        self.diff_weight = diff_weight
        self.hidden_dims = hidden_dims
        self.activation_function = activation_function
        self.pool_kernel_dims = pool_kernel_dims
        modules = []
        # Build Encoder, THIS ENCODER IS INTENDED TO WORK FOR AN INPUT SIZE OF 64!! ##
        modules.append(nn.Sequential(
            nn.Conv3d(in_channels, out_channels=hidden_dims[0],kernel_size= 6, stride= 1),
            nn.BatchNorm3d(hidden_dims[0]),
            self.activation_function))
        #^ OUTPUT Bxh[0]x59x59x59
        modules.append(nn.Sequential(
            nn.Conv3d(hidden_dims[0], out_channels=hidden_dims[1],kernel_size= 5, stride= 1),
            nn.BatchNorm3d(hidden_dims[1]),
            self.activation_function))
        #^ OUTPUT Bxh[1]x55x55x55
        self.enc1 = nn.Sequential(*modules)
        modules = []
        self.pool1 = nn.Sequential(
            nn.Conv3d(hidden_dims[1],out_channels=hidden_dims[2],kernel_size = 4, stride=3),
            nn.BatchNorm3d(hidden_dims[2]),
            self.activation_function)
        #^ OUTPUT Bxh[1]x18x18x18
        modules.append(nn.Sequential(
            nn.Conv3d(hidden_dims[2], out_channels=hidden_dims[3],kernel_size= 5, stride= 1),
            nn.BatchNorm3d(hidden_dims[3]),
            self.activation_function))
        #^ OUTPUT Bxh[2]x14x14x14
        modules.append(nn.Sequential(
            nn.Conv3d(hidden_dims[3], out_channels=hidden_dims[4],kernel_size= 5, stride= 1),
            nn.BatchNorm3d(hidden_dims[4]),
            self.activation_function))
        #^ OUTPUT Bxh[4]x10x10x10
        modules.append(nn.Sequential(
            nn.Conv3d(hidden_dims[4],out_channels=hidden_dims[5],kernel_size = 2, stride=2),
            nn.BatchNorm3d(hidden_dims[5]),
            self.activation_function))
        #^ OUTPUT Bxh[4]x5x5x5
        self.enc2 = nn.Sequential(*modules)
        self.fc_mu = nn.Linear(hidden_dims[-1]*5**3, latent_dim)
        self.fc_var = nn.Linear(hidden_dims[-1]*5**3, latent_dim)

        # Build Decoder
        modules = []

        self.decoder_input = nn.Linear(latent_dim, hidden_dims[-1] * 5**3)

        hidden_dims.reverse()

        modules.append(nn.Sequential(
            nn.ConvTranspose3d(hidden_dims[0], out_channels=hidden_dims[1],kernel_size= 2, stride= 2),
            nn.BatchNorm3d(hidden_dims[1]),
            self.activation_function))
        #^ OUTPUT Bxh[0]x10x10x10
        modules.append(nn.Sequential(
            nn.ConvTranspose3d(hidden_dims[1],out_channels=hidden_dims[2],kernel_size = 5, stride=1),
            nn.BatchNorm3d(hidden_dims[2]),
            self.activation_function))
        #^ OUTPUT Bxh[1]x14x14x14
        modules.append(nn.Sequential(
            nn.ConvTranspose3d(hidden_dims[2],out_channels=hidden_dims[3],kernel_size = 5, stride=1),
            nn.BatchNorm3d(hidden_dims[3]),
            self.activation_function))
        #^ OUTPUT Bxh[3]x18x18x18
        self.dec1 = nn.Sequential(*modules)
        self.unpool1 = nn.Sequential(
            nn.ConvTranspose3d(hidden_dims[3], out_channels=hidden_dims[4],kernel_size= 4, stride= 3),
            nn.BatchNorm3d(hidden_dims[4]),
            self.activation_function)
        #^ OUTPUT Bxh[3]x55x55x55
        modules = []
        modules.append(nn.Sequential(
            nn.ConvTranspose3d(hidden_dims[4], out_channels=hidden_dims[5],kernel_size= 5, stride= 1),
            nn.BatchNorm3d(hidden_dims[5]),
            self.activation_function))
        #^ OUTPUT Bxh[4]x59x59x59
        modules.append(nn.Sequential(
            nn.ConvTranspose3d(hidden_dims[5],out_channels=1,kernel_size = 6, stride=1),
            nn.BatchNorm3d(1),
            self.activation_function))
        #^ OUTPUT Bx1x6x64x64
        self.dec2 = nn.Sequential(*modules)
    def encode(self, input: torch.Tensor) -> list[torch.Tensor]:
        """
        Encodes the input by passing through the encoder network
        and returns the latent codes.
        :param input: (Tensor) Input tensor to encoder [N x C x H x W]
        :return: (Tensor) List of latent codes
        """
        encode1 = self.enc1(input)
        encode2 = self.pool1(encode1)
        result = self.enc2(encode2)
        result = torch.flatten(result, start_dim=1)
        # Split the result into mu and var components
        # of the latent Gaussian distribution
        mu = self.fc_mu(result)
        log_var = self.fc_var(result)
        log_var = torch.clamp(log_var, max = 10)
        return [mu, log_var]

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """
        Maps the given latent codes
        onto the image space.
        :param z: (Tensor) [B x D]
        :return: (Tensor) [B x C x H x W]
        """
        result = self.decoder_input(z)
        result = result.view(-1, self.hidden_dims[0], 5, 5, 5)
        decode1 = self.dec1(result)
        decode2 = self.unpool1(decode1)
        result = self.dec2(decode2)
        return result

    def avg_pool(self,input_mat,kernel_size):
        """
        input_mat : matrix to transform
        kernel_size : size of one side of cubic "box" within which the averages are calculated (must be odd number)
        This function is to ensure a smooth density is outputted to aid with learning, we have found without it
        an oscillatory function is produced that slightly hinders visualisation and learning.
        """
        pool_layer = nn.AvgPool3d(kernel_size,1,0)
        pad_amount = int((kernel_size-1)/2)
        mat_trans = F.pad(input_mat,(pad_amount,pad_amount,pad_amount,pad_amount,pad_amount,pad_amount),mode="replicate")
        mat_trans=pool_layer(mat_trans)
        return mat_trans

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

    def smooth(self, input: torch.Tensor) -> torch.Tensor:
        if self.pool_kernel_dims is not None:
            for kernel in self.pool_kernel_dims:
                input = self.avg_pool(input,kernel)
        return input
    
    def forward(self, input: torch.Tensor, **kwargs) -> list[torch.Tensor]:
        input = input.unsqueeze(1) #Match 5D input requirements for 3 spacial dimensions
        mu, log_var = self.encode(input) #Encode data into mu and log_var
        z = self.reparameterize(mu, log_var) #Reparameterization trick to allow backprop through decoder
        output = self.decode(z) #Decode z into densities
        smooth_output = self.smooth(output) #Smooth outputted density
        return  [smooth_output, input, mu, log_var]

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
        recons_loss =F.mse_loss(recons, input)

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

    def reconstruct_density(self,output : torch.Tensor) -> torch.Tensor:
        """
        Reconstructs Density as usual, however also takes correct shift
        and exponent to yield a Physically meaningful representation
        """
        output = output
        exp_output = torch.pow(10,output)
        return exp_output
    
    def find_reconstruction_accuracy(self, input : torch.Tensor, output : torch.Tensor) -> float:
        reconstruction = self.reconstruct_density(output)
        divisor = torch.sum(input)
        error = torch.sum(torch.abs(torch.subtract(input,reconstruction)))/divisor.item()
        accuracy = 100-error
        return accuracy

class PatchVAE(nn.Module):
    

    def __init__(self,
                 in_channels: int,
                 mat_dim: int,
                 latent_dim: int,
                 kld_weight: float,
                 hidden_dims: list = None,
                 activation_function = nn.LeakyReLU(),
                 **kwargs) -> None:
        """
        The initialisation for the VAE.
        in_channels : Number of input channels to model (typically 1)

        latent_dim : Dimensionality of latent space vectors mu and log_var. 1024 has been found to be  good fit

        mat_dim : The dimensions of the input tensor, here 64 is one of the only usable dimensions to allow proper recontsruction

        loss_type : Defines what operations to use before loss. (Normal is nothing). SQRT is square rooting

        hidden_dims : List of length 5 defining the dimensions of the hidden layers for the convolution and deconvolution layers, e.g. [a,b,c,d,e]
    
        """
        super(LogVAE, self).__init__()
        self.anneal = 0
        self.latent_dim = latent_dim
        self.mat_dim = mat_dim
        self.kld_weight = kld_weight
        self.loss_type = loss_type
        self.diff_weight = diff_weight
        self.hidden_dims = hidden_dims
        self.activation_function = activation_function
        self.pool_kernel_dims = pool_kernel_dims
        modules = []
        # Build Encoder, THIS ENCODER IS INTENDED TO WORK FOR AN INPUT SIZE OF 16!! ##
        modules.append(nn.Sequential(
            nn.Conv3d(in_channels, out_channels=hidden_dims[0],kernel_size= 4, stride= 1),
            nn.BatchNorm3d(hidden_dims[1]),
            self.activation_function))
        #^OUTPUT 13x13x13
        modules.append(nn.Sequential(
            nn.Conv3d(in_channels, out_channels=hidden_dims[1],kernel_size= 4, stride= 1),
            nn.BatchNorm3d(hidden_dims[2]),
            self.activation_function))
        #^OUTPUT 10x10x10
        modules.append(nn.Sequential(
            nn.Conv3d(in_channels, out_channels=hidden_dims[2],kernel_size= 4, stride= 1),
            nn.BatchNorm3d(hidden_dims[3]),
            self.activation_function))
        #^OUTPUT 7x7x7
        modules.append(nn.Sequential(
            nn.Conv3d(in_channels, out_channels=hidden_dims[3],kernel_size= 4, stride= 1),
            nn.BatchNorm3d(hidden_dims[4]),
            self.activation_function))
        #^OUTPUT 4x4x4
        self.fc_mu = nn.Linear(hidden_dims[-1]*4**3, latent_dim)
        self.fc_var = nn.Linear(hidden_dims[-1]*4**3, latent_dim)

        # Build Decoder
        modules = []

        self.decoder_input = nn.Linear(latent_dim, hidden_dims[-1] *4**3)

        hidden_dims.reverse()

        # Build Encoder, THIS ENCODER IS INTENDED TO WORK FOR AN INPUT SIZE OF 16!! ##
        modules.append(nn.Sequential(
            nn.ConvTranspose3d(in_channels, out_channels=hidden_dims[0],kernel_size= 4, stride= 1),
            nn.BatchNorm3d(hidden_dims[1]),
            self.activation_function))
        #^OUTPUT 13x13x13
        modules.append(nn.Sequential(
            nn.ConvTranspose3d(in_channels, out_channels=hidden_dims[1],kernel_size= 4, stride= 1),
            nn.BatchNorm3d(hidden_dims[2]),
            self.activation_function))
        #^OUTPUT 10x10x10
        modules.append(nn.Sequential(
            nn.ConvTranspose3d(in_channels, out_channels=hidden_dims[2],kernel_size= 4, stride= 1),
            nn.BatchNorm3d(hidden_dims[3]),
            self.activation_function))
        #^OUTPUT 7x7x7
        modules.append(nn.Sequential(
            nn.ConvTranspose3d(in_channels, out_channels=hidden_dims[3],kernel_size= 4, stride= 1),
            nn.BatchNorm3d(hidden_dims[4]),
            self.activation_function))
        #^OUTPUT 4x4x4
        self.dec1 = nn.Sequential(*modules)
    def encode(self, input: torch.Tensor) -> list[torch.Tensor]:
        """
        Encodes the input by passing through the encoder network
        and returns the latent codes.
        :param input: (Tensor) Input tensor to encoder [N x C x H x W]
        :return: (Tensor) List of latent codes
        """
        encode = self.enc1(input)
        result = torch.flatten(encode, start_dim=1)
        # Split the result into mu and var components
        # of the latent Gaussian distribution
        mu = self.fc_mu(result)
        log_var = self.fc_var(result)
        log_var = torch.clamp(log_var, max = 10)
        return [mu, log_var]

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """
        Maps the given latent codes
        onto the image space.
        :param z: (Tensor) [B x D]
        :return: (Tensor) [B x C x H x W]
        """
        result = self.decoder_input(z)
        result = result.view(-1, self.hidden_dims[0], 4, 4, 4)
        decode = self.dec1(result)
        return decode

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

    def smooth(self, input: torch.Tensor) -> torch.Tensor:
        if self.pool_kernel_dims is not None:
            for kernel in self.pool_kernel_dims:
                input = self.avg_pool(input,kernel)
        return input
    
    def forward(self, input: torch.Tensor, **kwargs) -> list[torch.Tensor]:
        input = input.unsqueeze(1) #Match 5D input requirements for 3 spacial dimensions
        mu, log_var = self.encode(input) #Encode data into mu and log_var
        z = self.reparameterize(mu, log_var) #Reparameterization trick to allow backprop through decoder
        output = self.decode(z) #Decode z into densities
        smooth_output = self.smooth(output) #Smooth outputted density
        return  [smooth_output, input, mu, log_var]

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
        recons_loss =F.mse_loss(recons, input)
        kld_loss = torch.mean(-0.5 * torch.sum(1 + log_var - mu ** 2 - log_var.exp(), dim = 1), dim = 0)

        loss = recons_loss + self.kld_weight * kld_loss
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

    def reconstruct_density(self,output : torch.Tensor) -> torch.Tensor:
        """
        Reconstructs Density as usual, however also takes correct shift
        and exponent to yield a Physically meaningful representation
        """
        output = output
        exp_output = torch.pow(10,output)
        return exp_output