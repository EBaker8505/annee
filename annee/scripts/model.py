import torch
from torch import nn
from torch.nn import functional as f
import math
import random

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
        mode = "Pretraining"):

        super(ANNEEForm, self).__init__()

        self.kernel_size = kernel_size
        assert kernel_size % 2 == 0, "Kernel size must be even!"
        self.kernel_overlap = kernel_overlap
        self.token_dimension = token_dimension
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

        self.deconv2 = nn.Sequential(nn.ConvTranspose3d(int(token_dimension/2), out_channels=input_channels,kernel_size = int(kernel_size/2)+kernel_overlap, stride= int(kernel_size/2), padding = int(kernel_overlap/2)),
            activation_function)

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

        transformer_output = self.transformer_blocks(transformer_input,key_padding_mask=key_padding_mask,coords=coords,has_cls=has_cls)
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
        #CHANGE WHEN STARTING TO USE KLD LOSS#
        #CHANGE WHEN GOING BACK TO REGULAR POOLING TRANSFORMER#
        latent_vector = self.latent_project(latent_token)

        #BxNxC
        output = self.patch_decode(transformer_output, [X,Y,Z])

        return [output, model_input, latent_vector, transformer_output]


class DownstreamPredictor(nn.Module):
    def __init__(self, ANNEE_Form,
                 hidden_dims = [256],
                 num_of_downstream_heads = 1,
                 latent_dimension = 2048,
                 downstream_weight = 1,
                 pool_method = "CLS",
                 device = "cpu",
                 project = True):
        super(DownstreamPredictor, self).__init__()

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
        output, model_input, latent_vector, transformer_output = self.pretrained(input,key_padding_mask,aug,False)

        pre_predictions = self.pre_prediction_heads(latent_vector)
        predictions = self.predict(pre_predictions)

        return output, model_input, predictions, latent_vector, transformer_output

    def predict(self, input):
        outputs = [
        head(input)
        for head in self.heads.values()
        ]

        return torch.cat(outputs, dim=-1)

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
        real_vals = args[2].to(recons.device)
        predictions = args[3]
        padding_mask = args[4]
        key_padding_mask = args[5]
        latent_vectors = args[6]
        #Logs input and then shifts it upwards in order to regularise the data and to maintain the centre at higher
        #magnitude#
        if self.pool_method == "CLS":
            extra_key_pad = torch.zeros((recons.shape[0],1),dtype=torch.bool).to(recons.device)
            extra_key_pad[:,:] = False
            key_padding_mask = torch.cat((extra_key_pad,key_padding_mask),dim=1)
        if recons is None:
            recons_loss = torch.tensor(0)
        else:
            recons_loss =f.mse_loss(recons.masked_fill(padding_mask,0), orig.masked_fill(padding_mask,0))

        if predictions is None:
            prediction_loss = torch.tensor(0)
        else:
            prediction_loss = f.l1_loss(predictions,real_vals)

        first_loss = f.l1_loss(predictions[:, 0],real_vals[:, 0]).detach()
        last_loss = f.l1_loss(predictions[:, -1],real_vals[:, -1]).detach()

        downstream_loss = prediction_loss


        loss = torch.clamp(recons_loss + self.downstream_weight * downstream_loss,min=0,max=1000)
        return {'loss': loss, 'Reconstruction_Loss':recons_loss.detach(), "Downstream_Loss" : downstream_loss.detach(), "Prediction_Loss" : prediction_loss.detach(),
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