import torch
from torch import nn
from torch.nn import functional as f
import math
from positional_encodings.torch_encodings import PositionalEncodingPermute3D, Summer
import random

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
        mat_trans = f.pad(input_mat,(pad_amount,pad_amount,pad_amount,pad_amount,pad_amount,pad_amount),mode="replicate")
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
        recons_loss =f.mse_loss(recons, input)

        #TRYING TO SMOOTH THE RECONSTRUCTED SURFACE BY LEARNING THE DERIVATIVE#
        if self.diff_weight > 0:
            diff_loss = 0
            diff_input = torch.diff(input,n=1,dim=2)
            diff_input = torch.diff(diff_input,n=1,dim=3)
            diff_input = torch.diff(diff_input,n=1,dim=4)

            diff_recons = torch.diff(recons,n=1,dim=2)
            diff_recons= torch.diff(diff_recons,n=1,dim=3)
            diff_recons = torch.diff(diff_recons,n=1,dim=4)
            diff_loss = f.mse_loss(diff_recons,diff_input)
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
        super(PatchVAE, self).__init__()
        self.anneal = 0
        self.latent_dim = latent_dim
        self.mat_dim = mat_dim
        self.kld_weight = kld_weight
        self.hidden_dims = hidden_dims
        self.activation_function = activation_function
        modules = []
        # Build Encoder, THIS ENCODER IS INTENDED TO WORK FOR AN INPUT SIZE OF 16!! ##
        modules.append(nn.Sequential(
            nn.Conv3d(in_channels=1, out_channels=hidden_dims[0],kernel_size= 4, stride= 1),
            nn.BatchNorm3d(hidden_dims[0]),
            self.activation_function))
        #^OUTPUT 13x13x13
        modules.append(nn.Sequential(
            nn.Conv3d(hidden_dims[0], out_channels=hidden_dims[1],kernel_size= 4, stride= 1),
            nn.BatchNorm3d(hidden_dims[1]),
            self.activation_function))
        #^OUTPUT 10x10x10
        modules.append(nn.Sequential(
            nn.Conv3d(hidden_dims[1], out_channels=hidden_dims[2],kernel_size= 4, stride= 1),
            nn.BatchNorm3d(hidden_dims[2]),
            self.activation_function))
        #^OUTPUT 7x7x7
        modules.append(nn.Sequential(
            nn.Conv3d(hidden_dims[2], out_channels=hidden_dims[3],kernel_size= 4, stride= 1),
            nn.BatchNorm3d(hidden_dims[3]),
            self.activation_function))
        #^OUTPUT 4x4x4

        self.enc1 = nn.Sequential(*modules)

        self.fc_mu = nn.Linear(hidden_dims[-1]*4**3, latent_dim)
        self.fc_var = nn.Linear(hidden_dims[-1]*4**3, latent_dim)

        # Build Decoder
        modules = []

        self.decoder_input = nn.Linear(latent_dim, hidden_dims[-1] *4**3)

        hidden_dims.reverse()

        # Build Encoder, THIS ENCODER IS INTENDED TO WORK FOR AN INPUT SIZE OF 16!! ##
        modules.append(nn.Sequential(
            nn.ConvTranspose3d(hidden_dims[0], out_channels=hidden_dims[1],kernel_size= 4, stride= 1),
            nn.BatchNorm3d(hidden_dims[1]),
            self.activation_function))
        #^OUTPUT 13x13x13
        modules.append(nn.Sequential(
            nn.ConvTranspose3d(hidden_dims[1], out_channels=hidden_dims[2],kernel_size= 4, stride= 1),
            nn.BatchNorm3d(hidden_dims[2]),
            self.activation_function))
        #^OUTPUT 10x10x10
        modules.append(nn.Sequential(
            nn.ConvTranspose3d(hidden_dims[2], out_channels=hidden_dims[3],kernel_size= 4, stride= 1),
            nn.BatchNorm3d(hidden_dims[3]),
            self.activation_function))
        #^OUTPUT 7x7x7
        modules.append(nn.Sequential(
            nn.ConvTranspose3d(hidden_dims[3], out_channels=1,kernel_size= 4, stride= 1),
            nn.BatchNorm3d(1),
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
        #smooth_output = self.smooth(output) #Smooth outputted density
        return  [output, input, mu, log_var]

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
        recons_loss =f.mse_loss(recons, input)
        kld_loss = torch.mean(-0.5 * torch.sum(1 + log_var - mu ** 2 - log_var.exp(), dim = 1), dim = 0)

        loss = recons_loss + self.kld_weight * kld_loss
        return {'loss': loss, 'Reconstruction_Loss':recons_loss.detach(), 'KLD': kld_loss.detach()}

    def avg_pool(self,input_mat,kernel_size):
        """
        input_mat : matrix to transform
        kernel_size : size of one side of cubic "box" within which the averages are calculated (must be odd number)
        This function is to ensure a smooth density is outputted to aid with learning, we have found without it
        an oscillatory function is produced that slightly hinders visualisation and learning.
        """
        pool_layer = nn.AvgPool3d(kernel_size,1,0)
        pad_amount = int((kernel_size-1)/2)
        mat_trans = f.pad(input_mat,(pad_amount,pad_amount,pad_amount,pad_amount,pad_amount,pad_amount),mode="replicate")
        mat_trans=pool_layer(mat_trans)
        return mat_trans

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

class SequentialWithArgs(nn.Sequential):
    def forward(self, x, *args, **kwargs):
        for module in self:
            x = module(x, *args, **kwargs)
        return x

class MultiHeadAttentionWithRelPos(nn.Module):
    """
    Multi-head self-attention with dynamic 3D relative positional bias.
    Supports any input spatial grid <= max_shape³ tokens.
    """

    def __init__(self, dim: int, num_heads: int = 4):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5

        self.mha = nn.MultiheadAttention(dim, num_heads,batch_first=True)

    def forward(self, x: torch.Tensor, key_padding_mask) -> torch.Tensor:
        """
        x: [B, N, C]
        returns: [B, N, C]
        """

        out, _ = self.mha(x, x, x, key_padding_mask=key_padding_mask)

        return out

class TransformerBlock3D(nn.Module):
    """
    Transformer block with BatchNorm, MHA, FeedForward, and residual connections.
    """
    def __init__(self, dim, num_heads=4, mlp_ratio=4.0):
        super().__init__()

        self.attn = MultiHeadAttentionWithRelPos(dim, num_heads)

        self.ln1 = nn.LayerNorm(dim)

        hidden_dim = int(dim * mlp_ratio)
        self.ffn = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, dim)
        )

        self.ln2 = nn.LayerNorm(dim)

    def forward(self, x, key_padding_mask):
        B, N, C = x.shape

        x = x + self.attn(x,key_padding_mask)
        x = self.ln1(x)

        x = x + self.ffn(x)
        x = self.ln2(x)

        return x

class ANNEEForm(nn.Module):

    def __init__(self,
        kernel_size: int = 8,
        token_dimension: int = 256,
        kld_weight: float = 1e-3,
        compression_weight: float = 1e-3,
        latent_dim: int = 128,
        activation_function = nn.LeakyReLU(),
        num_transformer_blocks: int = 2,
        num_transformer_heads: int = 4,
        kernel_overlap: int = 0,
        feed_forward_ratio: int = 2,
        device = "cpu",
        pool_method = "CLS",
        hidden_dims = [256],
        raw = False):

        super(ANNEEForm, self).__init__()

        self.kernel_size = kernel_size
        assert kernel_size % 2 == 0, "Kernel size must be even!"
        self.kernel_overlap = kernel_overlap
        self.token_dimension = token_dimension
        self.kld_weight = kld_weight
        self.compression_weight = compression_weight
        self.activation_function = activation_function
        self.latent_dim = latent_dim
        self.feed_forward_ratio = feed_forward_ratio
        self.num_transformer_blocks = num_transformer_blocks
        self.num_transformer_heads = num_transformer_heads
        self.device = device
        self.pool_method = pool_method
        self.hidden_dims = hidden_dims

        self.sequential = SequentialWithArgs()

        self.conv1 = nn.Sequential(nn.Conv3d(1, out_channels=int(token_dimension/2),kernel_size = int(kernel_size/2)+kernel_overlap, stride= int(kernel_size/2), padding = int(kernel_overlap/2)),
            nn.BatchNorm3d(int(token_dimension/2)),
            activation_function)

        self.conv2 = nn.Sequential(nn.Conv3d(int(token_dimension/2), out_channels=token_dimension,kernel_size = 2+kernel_overlap, stride= 2, padding = int(kernel_overlap/2)),
            nn.BatchNorm3d(token_dimension),
            activation_function)

        self.transformer_blocks_in = self.sequential(
            *[TransformerBlock3D(token_dimension, num_heads=num_transformer_heads, mlp_ratio=feed_forward_ratio)
            for _ in range(num_transformer_blocks)])

        self.transformer_blocks_out = self.sequential(
            *[TransformerBlock3D(token_dimension, num_heads=num_transformer_heads, mlp_ratio=feed_forward_ratio)
            for _ in range(num_transformer_blocks)])

        self.mu = nn.Sequential(nn.Linear(token_dimension, latent_dim),
            activation_function)
        
        self.var = nn.Sequential(nn.Linear(token_dimension, latent_dim),
            activation_function)

        self.decoder_input = nn.Sequential(nn.Linear(latent_dim, token_dimension),
            activation_function)

        self.deconv1 = nn.Sequential(nn.ConvTranspose3d(token_dimension, out_channels=int(token_dimension/2),kernel_size = 2+kernel_overlap, stride= 2, padding = int(kernel_overlap/2)),
            nn.BatchNorm3d(int(int(token_dimension/2))),
            activation_function)

        self.deconv2 = nn.Sequential(nn.ConvTranspose3d(int(token_dimension/2), out_channels=1,kernel_size = int(kernel_size/2)+kernel_overlap, stride= int(kernel_size/2), padding = int(kernel_overlap/2)),
            nn.BatchNorm3d(1),
            activation_function)

        self.positional_enc = Summer(PositionalEncodingPermute3D(token_dimension))
        
        """
        Prediction heads for multiple quantum properties. These linear layers are applied after the CLS pooling stage to give the model direction on how to pool the latent vector.
        """
    """
    Multiple dataset modifications. pre pass we have random rotations and stretches, for which the model will be asked to reconstruct the density after the modification.
    This yields a network equivariant to these operations. post pass we add gaussian noise and mask the density, asking the model to reconstruct the density without the modifications.
    This forces the network to learn implications about electron density from small snapshots of data.
    """

    def pre_pass_augmentation(self, input):
        # data = f.interpolate(input.unsqueeze(1),size=(random.randrange(16,72),random.randrange(16,72),random.randrange(16,72))).squeeze(1)
        theta = torch.tensor(random.random()*6.28)
        psi = torch.tensor(random.random()*6.28)
        phi = torch.tensor(random.random()*6.28)

        data = self.rotate_batch(input,theta,psi,phi,input.shape[0],self.device)
        return data
    
    def post_pass_augmentation(self, input):
        input = self.add_gaussian_noise(input,0.05)
        input = self.mask_density(input)
        return input
    
    def get_rot_mat(self, theta,phi,psi,batch_size,device):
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

    def rotate_batch(self, batch,theta,phi,psi,batch_size,device):
        rot_mat = self.get_rot_mat(theta,phi,psi,batch_size,device)
        norm_grid = f.affine_grid(rot_mat,batch.unsqueeze(1).size(),align_corners=False)
        rotated_mat = f.grid_sample(batch.unsqueeze(1),norm_grid,mode='bilinear',align_corners=False,padding_mode="border")
        return rotated_mat.squeeze(1)

    def add_gaussian_noise(self, input, scale):
        return torch.abs(input + (0.1**0.5)*torch.randn(input.shape).to(self.device)*scale)
    
    def mask_density(self,input):
        _, _, H,W,D = input.shape
        mask_width_x = random.randrange(0,H)-1
        mask_width_y = random.randrange(0,W)-1
        mask_width_z = random.randrange(0,D)-1

        mask_x = random.randrange(0,H-mask_width_x)
        mask_y = random.randrange(0,W-mask_width_y)
        mask_z = random.randrange(0,D-mask_width_z)
        input[:,:,mask_x:mask_width_x+mask_x,mask_y:mask_width_y+mask_y,mask_z:mask_width_z+mask_z]=0
        return input
    """
    Forward pass functions.
    """

    def patch_encode(self, input: torch.Tensor, pre_augment: bool, post_augment: bool, save_post : bool = False)-> tuple[torch.Tensor, torch.Tensor, list[int]]:
        """
        input: Bx1xHxDxW -> output: BxNxtoken_dimension
        where N = (H/kernel_size)x(D/kernel_size)x(W/kernel_size)
        will pad tensor to be a multiple of kernel_size on all dimensions
        """

        if pre_augment:
            input = self.pre_pass_augmentation(input)

        input = input.unsqueeze(1)
        _,_,H,D,W = input.shape

        stride_size = self.kernel_size

        pad_x = -H % stride_size
        pad_y = -D % stride_size
        pad_z = -W % stride_size

        input = f.pad(input, (math.floor(pad_z/2),math.ceil(pad_z/2),math.floor(pad_y/2),
            math.ceil(pad_y/2),math.floor(pad_x/2),math.ceil(pad_x/2)))

        model_input = torch.clone(input)

        if post_augment:
            input = self.post_pass_augmentation(input)

        if save_post:
            model_input = torch.clone(input)

        input = self.conv1(input)

        input = self.conv2(input)

        _,_,X,Y,Z = input.shape

        input = self.positional_enc(input)
        output = input.flatten(2).permute(0,2,1)
        return output, model_input, [X,Y,Z]
    
    def regularise(self, input:torch.Tensor) -> torch.Tensor:
        """
        input B x N x D
        output 2 x B x N x latent_dim
        """
        mu = self.mu(input)
        var = self.var(input)
        return mu, var

    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        """
        Reparameterization trick to sample from N(mu, var) from
        N(0,1).
        :param mu: (Tensor) Mean of the latent Gaussian [B x N x latent_dim]
        :param logvar: (Tensor) Standard deviation of the latent Gaussian [B x N x latent_dim]
        :return: (Tensor) [B x D]
        """
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return eps * std + mu

    def patch_decode(self, input: torch.Tensor, output_dims: list) -> torch.Tensor:
        """
        input: BxNxtoken_dimension -> output: Bx1xHxDxW
        where N = (H/kernel_size)x(D/kernel_size)x(W/kernel_size)
        requires input dimensions pre flattening to maintain spacial awareness
        """
        input = input.permute(0,2,1).view(input.shape[0],-1,output_dims[0],output_dims[1],output_dims[2])
        input = self.deconv1(input)
        output = self.deconv2(input)
        return output

    def avg_pool(self,input_mat,kernel_size):
        """
        input_mat : matrix to transform
        kernel_size : size of one side of cubic "box" within which the averages are calculated (must be odd number)
        This function is to ensure a smooth density is outputted to aid with learning, we have found without it
        an oscillatory function is produced that slightly hinders visualisation and learning.
        """
        pad_amount_left = math.floor((kernel_size-1)/2)
        pad_amount_right = math.ceil((kernel_size-1)/2)
        pool_layer = nn.AvgPool3d(kernel_size,stride=1)
        input_mat = f.pad(input_mat,(pad_amount_left,pad_amount_right,pad_amount_left,pad_amount_right,pad_amount_left,pad_amount_right))
        mat_trans=pool_layer(input_mat)
        return mat_trans

    def forward(self, input: torch.Tensor, key_padding_mask: torch.Tensor, pre_aug: bool, post_aug: bool, save_post : bool = False) -> list[torch.Tensor]:
        #BxHxDxW
        transformer_input, model_input, [X,Y,Z] = self.patch_encode(input,pre_aug,post_aug,save_post)
        #BxNxC
        if self.pool_method == "CLS":
            extra_token = torch.zeros(transformer_input.shape[0],1,transformer_input.shape[2]).to(self.device)
            transformer_input = torch.cat((extra_token,transformer_input),dim=1)
            extra_key_pad = torch.zeros((transformer_input.shape[0],1),dtype=torch.bool).to(self.device)
            extra_key_pad[:,:] = False
            key_padding_mask = torch.cat((extra_key_pad,key_padding_mask),dim=1)

        transformer_output = self.transformer_blocks_in(transformer_input,key_padding_mask)
        #BxNxC
        mu, var = self.regularise(transformer_output)
        """
        Decoding latent_vector to give us reconstruction loss
        """
        #2xBxNxlatent_dim+1
        reparam = self.reparameterize(mu, var)
        if self.pool_method == "CLS":
            latent_vector = reparam[:,0,:]
            reparam = reparam[:,1:,:]
            key_padding_mask = key_padding_mask[:,1:]

        if self.pool_method == "SUM":
            latent_vector = torch.sum(reparam,dim=1)

        #BxNxlatent_dim
        transformer_input = self.decoder_input(reparam)

        #BxNxC
        transformer_output = self.transformer_blocks_out(transformer_input, key_padding_mask)
        #BxNxC
        output = self.patch_decode(transformer_output, [X,Y,Z])
        #BxHxDxW
        output = self.avg_pool(output,3)
        #BxHxDxW
        return [output, model_input, mu, var, latent_vector]

    def encode(self, input, pre_augment = False, post_augment = False):
        #BxHxDxW
        transformer_input, model_input, [X,Y,Z] = self.patch_encode(input,pre_augment,post_augment)
        if self.pool_method == "CLS":
            extra_token = torch.zeros(transformer_input.shape[0],1,transformer_input.shape[2]).to(self.device)
            transformer_input = torch.cat((extra_token,transformer_input),dim=1)
        #BxNxC
        transformer_output = self.transformer_blocks_in(transformer_input)
        #BxNxC
        mu, var = self.regularise(transformer_output)

        if self.pool_method == "CLS":
            latent_vector = torch.cat((mu,var),dim=2)[:,0,:]
        if self.pool_method == "SUM":
            latent_vector = torch.sum(torch.cat((mu,var),dim=2),dim=1)

        return [mu, var, latent_vector, model_input, [X,Y,Z]]

    def decode_tokens(self, mu, var, shape):
        #2xBxNxlatent_dim
        reparam = self.reparameterize(mu, var)
        if self.pool_method == "CLS":
            reparam = reparam[:,1:,:]
        #BxNxlatent_dim
        transformer_input = self.decoder_input(reparam)
        #BxNxC
        transformer_output = self.transformer_blocks_out(transformer_input)
        #BxNxC
        output = self.patch_decode(transformer_output, shape)
        #BxHxDxW
        output = self.avg_pool(output,3)
        #BxHxDxW
        return output

    def decode_latent_vector(self, latent_vector, shape):
        latent_vector = latent_vector.unsqueeze(1).repeat(1,shape[0]*shape[1]*shape[2],1)
        latent_vector = latent_vector / (shape[0]*shape[1]*shape[2])
        latent_vector = latent_vector.view(-1,shape[0],shape[1],shape[2],self.latent_dim*2)
        latent_vector = self.positional_enc(latent_vector)
        latent_vector = latent_vector.view(-1,shape[0]*shape[1]*shape[2],self.latent_dim*2)
        pred_tokens = self.transformer_blocks_decompression(latent_vector)
        mu, var = torch.split(pred_tokens, self.latent_dim, dim=2)
        return mu, var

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
        padding_mask = args[4]
        key_padding_mask = args[5]
        #Logs input and then shifts it upwards in order to regularise the data and to maintain the centre at higher
        #magnitude#
        recons_loss =f.mse_loss(recons[~padding_mask.unsqueeze(1)], input[~padding_mask.unsqueeze(1)])
        if self.pool_method == "CLS":
            extra_key_pad = torch.zeros((mu.shape[0],1),dtype=torch.bool).to(self.device)
            extra_key_pad[:,:] = False
            key_padding_mask = torch.cat((extra_key_pad,key_padding_mask),dim=1)
        kld_loss = torch.mean(-0.5 * torch.sum(1 + log_var[~key_padding_mask] - mu[~key_padding_mask] ** 2 - log_var[~key_padding_mask].exp(), dim = 1), dim = 0)
        kld_loss = torch.mean(kld_loss)
        loss = recons_loss + self.kld_weight * kld_loss
        return {'loss': loss, 'Reconstruction_Loss':recons_loss.detach(), 'KLD': kld_loss.detach()}

class DownstreamPredictor(nn.Module):
    def __init__(self, ANNEE_Form,
                 hidden_dims = [256],
                 num_of_downstream_heads = 1,
                 latent_dimension = 2048,
                 kld_weight = 1e-6,
                 downstream_weight = 1,
                 pool_method = "CLS",
                 device = "cpu",):
        super(DownstreamPredictor, self).__init__()

        self.kld_weight = kld_weight
        self.downstream_weight = downstream_weight

        self.pool_method = pool_method
        self.device = device
        self.latent_dimension = latent_dimension

        self.pretrained = ANNEE_Form

        layers = []
        for i, dim in enumerate(hidden_dims):
            if i == 0:
                layers.append(nn.Sequential(nn.Linear(latent_dimension,dim), nn.BatchNorm1d(dim), nn.Sigmoid(), nn.Dropout(p=0.1)))
                continue
            layers.append(nn.Sequential(nn.Linear(hidden_dims[i-1],dim), nn.BatchNorm1d(dim), nn.Sigmoid(), nn.Dropout(p=0.1)))
        layers.append(nn.Sequential(nn.Linear(hidden_dims[-1],num_of_downstream_heads),nn.ReLU()))
        self.prediction_heads = nn.Sequential(*layers)

    def forward(self, input, key_padding_mask):
        output, model_input, mu, var, latent_vector = self.pretrained(input,key_padding_mask,False,False)
        predictions = self.prediction_heads(latent_vector)
        return output, model_input, mu, var, predictions

    def encode(self, input):
        mu, var, latent_vector, input, shape = self.pretrained.encode(input)
        return latent_vector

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
        real_vals = args[4]
        predictions = args[5]
        padding_mask = args[6]
        key_padding_mask = args[7]
        #Logs input and then shifts it upwards in order to regularise the data and to maintain the centre at higher
        #magnitude#
        if self.pool_method == "CLS":
            extra_key_pad = torch.zeros((mu.shape[0],1),dtype=torch.bool).to(self.device)
            extra_key_pad[:,:] = False
            key_padding_mask = torch.cat((extra_key_pad,key_padding_mask),dim=1)
        recons_loss =f.l1_loss(recons[~padding_mask.unsqueeze(1)], input[~padding_mask.unsqueeze(1)])
        kld_loss = torch.mean(-0.5 * torch.sum(1 + log_var[~key_padding_mask] - mu[~key_padding_mask] ** 2 - log_var[~key_padding_mask].exp(), dim = 1), dim = 0)
        kld_loss = torch.mean(kld_loss)

        downstream_loss = f.l1_loss(real_vals,predictions)

        loss = recons_loss + self.kld_weight * kld_loss + self.downstream_weight * downstream_loss
        return {'loss': loss, 'Reconstruction_Loss':recons_loss.detach(), 'KLD': kld_loss.detach(), "Downstream_Loss" : downstream_loss.detach()}

class PurePredictor(nn.Module):
    """
    Flexible MLP for predicting 12 molecular properties from fixed embeddings.
    Allows variable number of layers, activation functions, dropout, and batch norm.
    """
    def __init__(
        self,
        input_dim: int,
        hidden_dims: list,
        activation = torch.nn.ReLU(),
        dropout: float = 0.1,
        batch_norm: bool = True,
        output_dim: int = 12,
    ):
        super().__init__()
        
        self.activation = activation
        self.dropout_p = dropout
        self.batch_norm = batch_norm

        # ----- Build layers -----
        layers = []
        prev_dim = input_dim

        for h_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, h_dim))

            if batch_norm:
                layers.append(nn.BatchNorm1d(h_dim))

            layers.append(self.activation)

            if dropout > 0:
                layers.append(nn.Dropout(dropout))

            prev_dim = h_dim

        # Output layer (no activation)
        layers.append(nn.Linear(prev_dim, output_dim))

        self.model = nn.Sequential(*layers)

    def forward(self, x):
        return self.model(x)
    
    def loss_function(self, pred, actual):
        stds = torch.sum(torch.std(pred,dim=0))
        return {"loss":f.l1_loss(pred,actual)-stds*0}
