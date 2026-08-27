import torch
from torch import nn
from torch.nn import functional as f
import math
import random

from torch.utils.checkpoint import checkpoint

from torchmetrics.image import MultiScaleStructuralSimilarityIndexMeasure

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
            LayerNormLast(hidden_dims[0]),
            self.activation_function))
        #^ OUTPUT Bxh[0]x59x59x59
        modules.append(nn.Sequential(
            nn.Conv3d(hidden_dims[0], out_channels=hidden_dims[1],kernel_size= 5, stride= 1),
            LayerNormLast(hidden_dims[1]),
            self.activation_function))
        #^ OUTPUT Bxh[1]x55x55x55
        self.enc1 = nn.Sequential(*modules)
        modules = []
        self.pool1 = nn.Sequential(
            nn.Conv3d(hidden_dims[1],out_channels=hidden_dims[2],kernel_size = 4, stride=3),
            LayerNormLast(hidden_dims[2]),
            self.activation_function)
        #^ OUTPUT Bxh[1]x18x18x18
        modules.append(nn.Sequential(
            nn.Conv3d(hidden_dims[2], out_channels=hidden_dims[3],kernel_size= 5, stride= 1),
            LayerNormLast(hidden_dims[3]),
            self.activation_function))
        #^ OUTPUT Bxh[2]x14x14x14
        modules.append(nn.Sequential(
            nn.Conv3d(hidden_dims[3], out_channels=hidden_dims[4],kernel_size= 5, stride= 1),
            LayerNormLast(hidden_dims[4]),
            self.activation_function))
        #^ OUTPUT Bxh[4]x10x10x10
        modules.append(nn.Sequential(
            nn.Conv3d(hidden_dims[4],out_channels=hidden_dims[5],kernel_size = 2, stride=2),
            LayerNormLast(hidden_dims[5]),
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
            LayerNormLast(hidden_dims[1]),
            self.activation_function))
        #^ OUTPUT Bxh[0]x10x10x10
        modules.append(nn.Sequential(
            nn.ConvTranspose3d(hidden_dims[1],out_channels=hidden_dims[2],kernel_size = 5, stride=1),
            LayerNormLast(hidden_dims[2]),
            self.activation_function))
        #^ OUTPUT Bxh[1]x14x14x14
        modules.append(nn.Sequential(
            nn.ConvTranspose3d(hidden_dims[2],out_channels=hidden_dims[3],kernel_size = 5, stride=1),
            LayerNormLast(hidden_dims[3]),
            self.activation_function))
        #^ OUTPUT Bxh[3]x18x18x18
        self.dec1 = nn.Sequential(*modules)
        self.unpool1 = nn.Sequential(
            nn.ConvTranspose3d(hidden_dims[3], out_channels=hidden_dims[4],kernel_size= 4, stride= 3),
            LayerNormLast(hidden_dims[4]),
            self.activation_function)
        #^ OUTPUT Bxh[3]x55x55x55
        modules = []
        modules.append(nn.Sequential(
            nn.ConvTranspose3d(hidden_dims[4], out_channels=hidden_dims[5],kernel_size= 5, stride= 1),
            LayerNormLast(hidden_dims[5]),
            self.activation_function))
        #^ OUTPUT Bxh[4]x59x59x59
        modules.append(nn.Sequential(
            nn.ConvTranspose3d(hidden_dims[5],out_channels=1,kernel_size = 6, stride=1),
            LayerNormLast(1),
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
            LayerNormLast(hidden_dims[0]),
            self.activation_function))
        #^OUTPUT 13x13x13
        modules.append(nn.Sequential(
            nn.Conv3d(hidden_dims[0], out_channels=hidden_dims[1],kernel_size= 4, stride= 1),
            LayerNormLast(hidden_dims[1]),
            self.activation_function))
        #^OUTPUT 10x10x10
        modules.append(nn.Sequential(
            nn.Conv3d(hidden_dims[1], out_channels=hidden_dims[2],kernel_size= 4, stride= 1),
            LayerNormLast(hidden_dims[2]),
            self.activation_function))
        #^OUTPUT 7x7x7
        modules.append(nn.Sequential(
            nn.Conv3d(hidden_dims[2], out_channels=hidden_dims[3],kernel_size= 4, stride= 1),
            LayerNormLast(hidden_dims[3]),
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
            LayerNormLast(hidden_dims[1]),
            self.activation_function))
        #^OUTPUT 13x13x13
        modules.append(nn.Sequential(
            nn.ConvTranspose3d(hidden_dims[1], out_channels=hidden_dims[2],kernel_size= 4, stride= 1),
            LayerNormLast(hidden_dims[2]),
            self.activation_function))
        #^OUTPUT 10x10x10
        modules.append(nn.Sequential(
            nn.ConvTranspose3d(hidden_dims[2], out_channels=hidden_dims[3],kernel_size= 4, stride= 1),
            LayerNormLast(hidden_dims[3]),
            self.activation_function))
        #^OUTPUT 7x7x7
        modules.append(nn.Sequential(
            nn.ConvTranspose3d(hidden_dims[3], out_channels=1,kernel_size= 4, stride= 1),
            LayerNormLast(1),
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

class LayerNormLast(nn.Module):
    def __init__(self, num_channels):
        super().__init__()
        self.ln = nn.LayerNorm(num_channels)

    def forward(self, x):
        # x: (N, C, D, H, W)
        x = x.permute(0, 2, 3, 4, 1)   # -> (N, D, H, W, C)
        x = self.ln(x)
        x = x.permute(0, 4, 1, 2, 3)   # -> (N, C, D, H, W)
        return x

class MultiHeadAttentionWithRelPos(nn.Module):
    """
    Multi-head self-attention with rotation-invariant (distance-based)
    relative positional bias. CLS-aware and key_padding_mask compatible.
    """

    def __init__(
        self,
        dim: int,
        num_heads: int = 4,
        hidden_dim: int = 32,
        num_pool_tokens = 1
    ):
        super().__init__()

        assert dim % num_heads == 0

        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5

        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)

        # Distance → bias MLP (shared across all pairs, outputs per-head bias)
        self.dist_mlp = nn.Sequential(
            nn.Linear(1, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, num_heads)
        )

        # Learned CLS interaction bias (per head)
        self.cls_bias = nn.Parameter(torch.zeros(num_heads))

        self.num_pool_tokens = num_pool_tokens

    def forward(
        self,
        x: torch.Tensor,
        key_padding_mask: torch.Tensor | None = None,
        coords: torch.Tensor | None = None,
        has_cls: bool = False,
    ) -> torch.Tensor:
        """
        x: [B, N, C]
        key_padding_mask: [B, N] (True = masked)
        coords: [N_no_cls, 3] spatial coordinates (no CLS)
        has_cls: whether token 0 is CLS
        """

        B, N, C = x.shape

        # ---- QKV ----
        qkv = self.qkv(x)
        qkv = qkv.reshape(B, N, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        q, k, v = qkv

        # ---- Attention logits ----
        attn_logits = torch.einsum("bhid,bhjd->bhij", q, k) * self.scale

        # ---- Relative positional bias ----
        if coords is not None:
            if has_cls:
                # Token 0 is CLS, coords correspond to tokens [1:]
                N_spatial = coords.shape[0]

                # Distances among spatial tokens
                diff = coords[:, None, :] - coords[None, :, :]
                dist = torch.norm(diff, dim=-1, keepdim=True)  # [N_spatial, N_spatial, 1]

                spatial_bias = self.dist_mlp(dist)  # [N_spatial, N_spatial, heads]
                spatial_bias = spatial_bias.permute(2, 0, 1)  # [heads, N_spatial, N_spatial]

                K = self.num_pool_tokens  # number of CLS tokens
                N_spatial = coords.shape[0]

                rel_bias = torch.zeros(
                    self.num_heads, N, N, device=x.device
                )

                # CLS ↔ spatial (all CLS tokens)
                rel_bias[:, :K, K:] = self.cls_bias[:, None, None]
                rel_bias[:, K:, :K] = self.cls_bias[:, None, None]

                # Spatial ↔ spatial
                rel_bias[:, K:, K:] = spatial_bias


            else:
                diff = coords[:, None, :] - coords[None, :, :]
                dist = torch.norm(diff, dim=-1, keepdim=True)
                rel_bias = self.dist_mlp(dist).permute(2, 0, 1)

            attn_logits = attn_logits + rel_bias.unsqueeze(0)

        # ---- Key padding mask ----
        if key_padding_mask is not None:
            mask = key_padding_mask[:, None, None, :]
            attn_logits = attn_logits.masked_fill(mask, float("-inf"))

        # ---- Softmax ----
        attn = torch.softmax(attn_logits, dim=-1)

        # ---- Output ----
        out = torch.einsum("bhij,bhjd->bhid", attn, v)
        out = out.transpose(1, 2).reshape(B, N, C)

        return self.proj(out)

class TransformerBlock3D(nn.Module):
    def __init__(self, dim, num_heads=4, mlp_ratio=4.0, num_pool_tokens = 1):
        super().__init__()

        self.attn = MultiHeadAttentionWithRelPos(dim, num_heads, num_pool_tokens=num_pool_tokens)
        self.ln1 = nn.LayerNorm(dim)

        hidden_dim = int(dim * mlp_ratio)
        self.ffn = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, dim)
        )

        self.ln2 = nn.LayerNorm(dim)

        self.num_pool_tokens = num_pool_tokens

    def forward(self, x, key_padding_mask, coords=None, has_cls=False):
        x = x + self.attn(
            self.ln1(x),
            key_padding_mask=key_padding_mask,
            coords=coords,
            has_cls=has_cls,
        )
        x = x + self.ffn(self.ln2(x))
        return x

class ANNEEForm(nn.Module):

    def __init__(self,
        kernel_size: int = 8,
        input_channels : int = 1,
        token_dimension: int = 256,
        kld_weight: float = 0,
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
        num_pool_tokens = 1,
        mode = "Finetuning"):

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
        self.pool_method = pool_method
        self.hidden_dims = hidden_dims
        self.num_pool_tokens = num_pool_tokens

        self.sequential = SequentialWithArgs()

        self.conv1 = nn.Sequential(nn.Conv3d(input_channels, out_channels=int(token_dimension/2),kernel_size = int(kernel_size/2)+kernel_overlap, stride= int(kernel_size/2), padding = int(kernel_overlap/2)),
            LayerNormLast(int(token_dimension/2)),
            activation_function)

        self.conv2 = nn.Sequential(nn.Conv3d(int(token_dimension/2), out_channels=token_dimension,kernel_size = 2+kernel_overlap, stride= 2, padding = int(kernel_overlap/2)),
            LayerNormLast(token_dimension),
            activation_function)

        self.transformer_blocks = SequentialWithArgs(*[TransformerBlock3D(token_dimension, num_heads=num_transformer_heads, 
        mlp_ratio=feed_forward_ratio, num_pool_tokens=num_pool_tokens) for _ in range(num_transformer_blocks)])

        self.latent_project = nn.Linear(token_dimension,latent_dim)

        self.deconv1 = nn.Sequential(nn.ConvTranspose3d(token_dimension, out_channels=int(token_dimension/2),kernel_size = 2+kernel_overlap, stride= 2, padding = int(kernel_overlap/2)),
            LayerNormLast(int(int(token_dimension/2))),
            activation_function)

        self.deconv2 = nn.Sequential(nn.ConvTranspose3d(int(token_dimension/2), out_channels=input_channels,kernel_size = int(kernel_size/2)+kernel_overlap, stride= int(kernel_size/2), padding = int(kernel_overlap/2)))

        self.multi_CLS = MultiCLS(token_dimension,num_pool_tokens)


        """
        Prediction heads for multiple quantum properties. These linear layers are applied after the CLS pooling stage to give the model direction on how to pool the latent vector.
        """
    """
    Multiple dataset modifications. pre pass we have random rotations and stretches, for which the model will be asked to reconstruct the density after the modification.
    This yields a network equivariant to these operations. post pass we add gaussian noise and mask the density, asking the model to reconstruct the density without the modifications.
    This forces the network to learn implications about electron density from small snapshots of data.
    """
    
    def post_pass_augmentation(self, input, augment):
        input = self.add_gaussian_noise(input, augment*torch.std(input).detach())
        # input = self.mask_density(input, augment)
        return input


    def add_gaussian_noise(self, input, scale):
        # Generate noise directly on same device/dtype
        # if torch.rand(1) < 0.5:
        #     return input
        
        noise = torch.randn_like(input) * scale
        return torch.clamp(input + noise, min=0)


    def mask_density(self, input, augment):
        """
        Randomly masks a cuboid region in each sample (GPU-only implementation).
        No Python random. No CPU-GPU transfers.
        """

        if augment == 0:
            return input

        B, C, H, W, D = input.shape
        device = input.device

        # --- Sample valid mask sizes (avoid zero or negative widths) ---
        mask_width_x = torch.round(torch.randint(10, H + 1, (B,), device=device)*augment).to(torch.int)
        mask_width_y = torch.round(torch.randint(10, W + 1, (B,), device=device)*augment).to(torch.int)
        mask_width_z = torch.round(torch.randint(10, D + 1, (B,), device=device)*augment).to(torch.int)

        # --- Sample valid start indices ---
        mask_x = torch.randint(0, H, (B,), device=device)
        mask_y = torch.randint(0, W, (B,), device=device)
        mask_z = torch.randint(0, D, (B,), device=device)

        # Clamp so region stays inside bounds
        mask_x = torch.minimum(mask_x, H - mask_width_x)
        mask_y = torch.minimum(mask_y, W - mask_width_y)
        mask_z = torch.minimum(mask_z, D - mask_width_z)

        # --- Build mask tensor ---
        mask = torch.ones((B, 1, H, W, D), device=device, dtype=input.dtype)

        for i in range(B):
            mask[
                i, :,
                mask_x[i]:mask_x[i] + mask_width_x[i],
                mask_y[i]:mask_y[i] + mask_width_y[i],
                mask_z[i]:mask_z[i] + mask_width_z[i]
            ] = 0

        # Apply mask (out-of-place, avoids autograd issues)
        return input * mask
    """
    Forward pass functions.

    """
    def patch_encode(self, input: torch.Tensor, augment, save_post : bool = False)-> tuple[torch.Tensor, torch.Tensor, list[int]]:
        """
        input: Bx1xHxDxW -> output: BxNxtoken_dimension
        where N = (H/kernel_size)x(D/kernel_size)x(W/kernel_size)
        will pad tensor to be a multiple of kernel_size on all dimensions
        """

        _,_,H,D,W = input.shape

        stride_size = self.kernel_size

        pad_x = -H % stride_size
        pad_y = -D % stride_size
        pad_z = -W % stride_size

        input = f.pad(input, (math.floor(pad_z/2),math.ceil(pad_z/2),math.floor(pad_y/2),
            math.ceil(pad_y/2),math.floor(pad_x/2),math.ceil(pad_x/2)))

        model_input = torch.clone(input)

        input = self.post_pass_augmentation(input, augment)

        if save_post:
            model_input = torch.clone(input)

        input = self.conv1(input)

        input = self.conv2(input)

        _,_,X,Y,Z = input.shape

        coords = torch.stack(
            torch.meshgrid(
                torch.arange(X, device=input.device),
                torch.arange(Y, device=input.device),
                torch.arange(Z, device=input.device),
                indexing="ij"
            ),
            dim=-1
        ).reshape(-1, 3).float()

        # input = self.positional_enc(input)
        output = input.flatten(2).permute(0,2,1)
        return output, model_input, [X,Y,Z], coords
    
   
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

    def rotate_batch(self, input: torch.Tensor):
        rots_x = torch.randint(4,(1,)).item()
        rots_y = torch.randint(4,(1,)).item()
        rots_z = torch.randint(4,(1,)).item()
        input = torch.rot90(input,k=rots_x,dims=(4,5))
        input = torch.rot90(input,k=rots_y,dims=(3,5))
        input = torch.rot90(input,k=rots_z,dims=(3,4))
        return input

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

    def forward(self, input: torch.Tensor, key_padding_mask: torch.Tensor, aug, save_post : bool = False) -> list[torch.Tensor]:
        #BxHxDxW
        transformer_input, model_input, [X,Y,Z], coords = self.patch_encode(input,aug,save_post)
        #BxNxC
        if self.pool_method == "CLS":
            B, _, C = transformer_input.shape

            extra_tokens = self.multi_CLS(B)

            transformer_input = torch.cat((extra_tokens, transformer_input), dim=1)
            extra_key_pad = torch.zeros((B, self.num_pool_tokens), dtype=torch.bool, device=input.device)
            key_padding_mask = torch.cat((extra_key_pad, key_padding_mask), dim=1)
            has_cls = True
        else:
            has_cls = False

        # transformer_output = self.transformer_blocks(transformer_input,key_padding_mask=key_padding_mask,coords=coords,has_cls=has_cls)

        #Utilising checkpointing to reduce memory load#

        x = transformer_input

        for block in self.transformer_blocks:
            x = checkpoint(
                block,
                x,
                key_padding_mask,
                coords,
                has_cls,
                use_reentrant=False
            )

        transformer_output = x

        """
        Decoding latent_vector to give us reconstruction loss
        """
        if self.pool_method == "CLS":
            latent_token = transformer_output[:, :self.num_pool_tokens, :]
            #CHANGE WHEN GOING BACK TO REGULAR POOLING TRANSFORMER#
            # latent_token = transformer_output.reshape(B, -1)
            latent_token = latent_token.reshape(B, -1)

            transformer_output = transformer_output[:, self.num_pool_tokens:, :]
            key_padding_mask = key_padding_mask[:, self.num_pool_tokens:]

        if self.pool_method == "NONE":
            B, _, C = transformer_input.shape
            latent_token = transformer_output.reshape(B, -1)

        if self.pool_method == "SUM":
            latent_token = torch.sum(transformer_output,dim=1)
        # mu, var = self.regularise(latent_token)
        mu = torch.zeros(1)
        var = torch.zeros(1)
        #CHANGE WHEN STARTING TO USE KLD LOSS#
        #CHANGE WHEN GOING BACK TO REGULAR POOLING TRANSFORMER#
        latent_vector = self.latent_project(latent_token)

        #BxNxC
        output = self.patch_decode(transformer_output, [X,Y,Z])

        return [output, model_input, mu, var, latent_vector, transformer_output]

    def encode(self, input, pre_augment = False, post_augment = False):
        #BxHxDxW
        transformer_input, model_input, [X,Y,Z] = self.patch_encode(input,pre_augment,post_augment)
        if self.pool_method == "CLS":
            extra_token = torch.zeros(transformer_input.shape[0],1,transformer_input.shape[2]).to(input.device)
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

class DownstreamPredictor(nn.Module):
    def __init__(self, ANNEE_Form,
                 hidden_dims = [256],
                 num_of_downstream_heads = 1,
                 latent_dimension = 2048,
                 kld_weight = 0,
                 downstream_weight = 1,
                 pool_method = "CLS",
                 device = "cpu",
                 mode = "Finetuning",
                 project = True):
        super(DownstreamPredictor, self).__init__()

        self.kld_weight = kld_weight
        self.downstream_weight = downstream_weight

        self.pool_method = pool_method
        self.latent_dimension = latent_dimension

        self.pretrained = ANNEE_Form
        
        if project:
            self.project = nn.Linear(latent_dimension,round(latent_dimension/2))

        layers = []
        for i, dim in enumerate(hidden_dims):
            if i == 0:
                layers.append(nn.Sequential(nn.Linear(latent_dimension,dim), nn.LayerNorm(dim), nn.SiLU(), nn.Dropout(p=0.1)))
                continue
            layers.append(nn.Sequential(nn.Linear(hidden_dims[i-1],dim), nn.LayerNorm(dim), nn.SiLU(), nn.Dropout(p=0.1)))
        layers.append(nn.Sequential(nn.Linear(hidden_dims[-1],64)))
        self.pre_prediction_heads = nn.Sequential(*layers)

        self.heads = nn.ModuleDict({f"head_{i}": nn.Linear(64, 1) for i in range(num_of_downstream_heads)})

        num = 0
        for param in self.parameters():
            num += param.numel()
        print("-----------NUM PARAMETERS"+str(num)+"------------------------IN INIT")

    def forward(self, input, key_padding_mask, aug=0):
        output, model_input, mu, var, latent_vector, transformer_output = self.pretrained(input,key_padding_mask,aug,False)

        # if aug != 0:
        #     scale = 0.5*torch.std(latent_vector).detach()
            
        #     noise = torch.randn_like(latent_vector) * scale

        #     latent_vector += noise

        pre_predictions = self.pre_prediction_heads(latent_vector)
        predictions = self.predict(pre_predictions)

        return output, model_input, mu, var, predictions, latent_vector, transformer_output

    def predict(self, input):
        outputs = [
        head(input)
        for head in self.heads.values()
        ]

        return torch.cat(outputs, dim=-1)

    def encode(self, input):
        mu, var, latent_vector, input, shape = self.pretrained.encode(input)
        return latent_vector

    def rotate_batch(self, input: torch.Tensor):
        rots_x = torch.randint(4,(1,)).item()
        rots_y = torch.randint(4,(1,)).item()
        rots_z = torch.randint(4,(1,)).item()
        input = torch.rot90(input,k=rots_x,dims=(3,4))
        input = torch.rot90(input,k=rots_y,dims=(2,4))
        input = torch.rot90(input,k=rots_z,dims=(2,3))
        return input

    def loss_function(self,
                      *args,
                      **kwargs) -> dict:
        """
        Computes the VAE loss function.
        :param args:
        :param kwargs:
        :return:
        """
        recons = args[0]
        orig = args[1]
        mu = args[2]
        log_var = args[3]
        real_vals = args[4].to(recons.device)
        predictions = args[5]
        padding_mask = args[6]
        key_padding_mask = args[7]
        latent_vectors = args[8]
        #Logs input and then shifts it upwards in order to regularise the data and to maintain the centre at higher
        #magnitude#

        ms_ssim = MultiScaleStructuralSimilarityIndexMeasure()

        if self.pool_method == "CLS":
            extra_key_pad = torch.zeros((recons.shape[0],1),dtype=torch.bool).to(recons.device)
            extra_key_pad[:,:] = False
            key_padding_mask = torch.cat((extra_key_pad,key_padding_mask),dim=1)
        if recons is None:
            recons_loss = torch.tensor(0)
        else:
            recons_loss = f.mse_loss(recons.masked_fill(padding_mask,0), orig.masked_fill(padding_mask,0))

        if self.kld_weight <= 0:
            kld_loss = torch.tensor(0)
        else:
            kld_loss = torch.mean(-0.5 * torch.sum(1 + log_var - mu ** 2 - log_var.exp(), dim = 1), dim = 0)

        if predictions is None:
            prediction_loss = torch.tensor(0)
        else:
            prediction_loss = f.l1_loss(predictions,real_vals)

        first_loss = f.l1_loss(predictions[:, 0],real_vals[:, 0]).detach()
        last_loss = f.l1_loss(predictions[:, -1],real_vals[:, -1]).detach()

        # X = f.normalize(latent_vectors, dim=1)
        # S = X at X.T
        # downstream_loss = prediction_loss + S.triu(diagonal=1).sum().pow(2)

        # VICReg-style variance regularization
        if latent_vectors.shape[0] == 1:
            downstream_loss = prediction_loss
        else:
            downstream_loss = prediction_loss
            # std = torch.sqrt(latent_vectors.var(dim=0) + 1e-4)
            # var_loss = torch.mean(f.relu(1.0 - std))
            # downstream_loss = 0.01 * var_loss + prediction_loss


        loss = torch.clamp(recons_loss + self.downstream_weight * downstream_loss,min=0,max=1000)
        return {'loss': loss, 'Reconstruction_Loss':recons_loss.detach(), 'KLD': kld_loss.detach(), "Downstream_Loss" : downstream_loss.detach(), "Prediction_Loss" : prediction_loss.detach(),
                "first_loss":first_loss,
                "last_loss":last_loss}

class MultiCLS(nn.Module):
    def __init__(self, d_model, num_cls):
        super().__init__()
        self.cls_tokens = nn.Parameter(torch.zeros(num_cls, d_model))
        self.cls_offsets = nn.Parameter(
            0.01 * torch.randn(num_cls, d_model)
        )

    def forward(self, batch_size):
        cls = self.cls_tokens + self.cls_offsets
        return cls.unsqueeze(0).expand(batch_size, -1, -1)