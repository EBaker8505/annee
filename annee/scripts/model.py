from __future__ import annotations

import math
import random

import pytorch_lightning as pl
import torch
from torch import nn
from torch.nn import functional as F
from torch.optim.lr_scheduler import ExponentialLR
from torch.utils.checkpoint import checkpoint


class LayerNormLast(nn.Module):
    def __init__(self, num_channels):
        super().__init__()
        self.ln = nn.LayerNorm(num_channels)

    def forward(self, x):
        return self.ln(x.movedim(1, -1)).movedim(-1, 1)


class MultiCLS(nn.Module):
    def __init__(self, d_model, num_cls):
        super().__init__()
        self.cls_tokens = nn.Parameter(torch.zeros(num_cls, d_model))
        self.cls_offsets = nn.Parameter(0.01 * torch.randn(num_cls, d_model))

    def forward(self, batch_size):
        return (self.cls_tokens + self.cls_offsets).unsqueeze(0).expand(batch_size, -1, -1)


class MultiHeadAttentionWithRelPos(nn.Module):
    """Self-attention with a distance-based bias between spatial tokens."""

    def __init__(self, dim, num_heads=4, hidden_dim=32, num_pool_tokens=1):
        super().__init__()
        assert dim % num_heads == 0
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.num_pool_tokens = num_pool_tokens

        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)
        self.dist_mlp = nn.Sequential(
            nn.Linear(1, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, num_heads),
        )
        self.cls_bias = nn.Parameter(torch.zeros(num_heads))

    def forward(self, x, key_padding_mask=None, coords=None, has_cls=False):
        batch_size, num_tokens, dim = x.shape
        qkv = self.qkv(x).reshape(batch_size, num_tokens, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.permute(2, 0, 3, 1, 4)
        logits = torch.einsum("bhid,bhjd->bhij", q, k) * self.scale

        if coords is not None:
            diff = coords[:, None, :] - coords[None, :, :]
            distance = torch.norm(diff, dim=-1, keepdim=True)
            bias = self.dist_mlp(distance).permute(2, 0, 1)
            if has_cls:
                num_cls = self.num_pool_tokens
                spatial_bias = bias
                bias = torch.zeros(self.num_heads, num_tokens, num_tokens, device=x.device)
                bias[:, :num_cls, num_cls:] = self.cls_bias[:, None, None]
                bias[:, num_cls:, :num_cls] = self.cls_bias[:, None, None]
                bias[:, num_cls:, num_cls:] = spatial_bias
            logits = logits + bias.unsqueeze(0)

        if key_padding_mask is not None:
            logits = logits.masked_fill(key_padding_mask[:, None, None, :], float("-inf"))

        attention = torch.softmax(logits, dim=-1)
        out = torch.einsum("bhij,bhjd->bhid", attention, v)
        return self.proj(out.transpose(1, 2).reshape(batch_size, num_tokens, dim))


class TransformerBlock3D(nn.Module):
    def __init__(self, dim, num_heads=4, mlp_ratio=4.0, num_pool_tokens=1):
        super().__init__()
        self.attn = MultiHeadAttentionWithRelPos(dim, num_heads, num_pool_tokens=num_pool_tokens)
        self.ln1 = nn.LayerNorm(dim)
        hidden_dim = int(dim * mlp_ratio)
        self.ffn = nn.Sequential(nn.Linear(dim, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, dim))
        self.ln2 = nn.LayerNorm(dim)

    def forward(self, x, key_padding_mask, coords=None, has_cls=False):
        x = x + self.attn(self.ln1(x), key_padding_mask, coords, has_cls)
        return x + self.ffn(self.ln2(x))


class ANNEEForm(nn.Module):
    """Encode a density into spatial tokens and reconstruct it from those tokens."""

    def __init__(
        self,
        kernel_size=8,
        input_channels=1,
        token_dimension=256,
        latent_dim=128,
        activation_function=None,
        num_transformer_blocks=2,
        num_transformer_heads=4,
        kernel_overlap=0,
        feed_forward_ratio=2,
        pool_method="CLS",
        num_pool_tokens=1,
    ):
        super().__init__()
        assert kernel_size % 2 == 0, "Kernel size must be even"
        self.kernel_size = kernel_size
        self.pool_method = pool_method
        self.num_pool_tokens = num_pool_tokens

        activation = nn.LeakyReLU() if activation_function is None else activation_function
        patch_stride = kernel_size // 2
        half_dim = token_dimension // 2
        padding = kernel_overlap // 2
        patch_conv = dict(kernel_size=patch_stride + kernel_overlap, stride=patch_stride, padding=padding)
        token_conv = dict(kernel_size=2 + kernel_overlap, stride=2, padding=padding)

        self.conv1 = nn.Sequential(
            nn.Conv3d(input_channels, half_dim, **patch_conv),
            LayerNormLast(half_dim),
            activation,
        )
        self.conv2 = nn.Sequential(
            nn.Conv3d(half_dim, token_dimension, **token_conv),
            LayerNormLast(token_dimension),
            activation,
        )
        self.transformer_blocks = nn.ModuleList(
            TransformerBlock3D(token_dimension, num_transformer_heads, feed_forward_ratio, num_pool_tokens)
            for _ in range(num_transformer_blocks)
        )
        self.latent_project = nn.Linear(token_dimension, latent_dim)
        self.deconv1 = nn.Sequential(
            nn.ConvTranspose3d(token_dimension, half_dim, **token_conv),
            LayerNormLast(half_dim),
            activation,
        )
        self.deconv2 = nn.Sequential(nn.ConvTranspose3d(half_dim, input_channels, **patch_conv))
        self.multi_CLS = MultiCLS(token_dimension, num_pool_tokens)

    def patch_encode(self, density, augment):
        padding = []
        for size in reversed(density.shape[-3:]):
            total = -size % self.kernel_size
            padding.extend((total // 2, (total + 1) // 2))

        model_input = F.pad(density, padding)
        scale = augment * model_input.std().detach()
        noisy_density = (model_input + torch.randn_like(model_input) * scale).clamp_min(0)
        features = self.conv2(self.conv1(noisy_density))
        shape = features.shape[-3:]
        axes = [torch.arange(size, device=features.device) for size in shape]
        coords = torch.stack(torch.meshgrid(*axes, indexing="ij"), dim=-1).reshape(-1, 3).float()
        return features.flatten(2).transpose(1, 2), model_input, shape, coords

    def patch_decode(self, tokens, shape):
        features = tokens.transpose(1, 2).reshape(tokens.size(0), -1, *shape)
        return self.deconv2(self.deconv1(features))

    def forward(self, density, key_padding_mask, aug):
        tokens, model_input, shape, coords = self.patch_encode(density, aug)
        has_cls = self.pool_method == "CLS"
        if has_cls:
            tokens = torch.cat((self.multi_CLS(tokens.size(0)), tokens), dim=1)
            if key_padding_mask is not None:
                key_padding_mask = F.pad(key_padding_mask, (self.num_pool_tokens, 0), value=False)

        for block in self.transformer_blocks:
            tokens = checkpoint(block, tokens, key_padding_mask, coords, has_cls, use_reentrant=False)

        if has_cls:
            pooled = tokens[:, :self.num_pool_tokens, :].flatten(1)
            tokens = tokens[:, self.num_pool_tokens:, :]
        elif self.pool_method == "SUM":
            pooled = tokens.sum(dim=1)
        elif self.pool_method == "NONE":
            pooled = tokens.flatten(1)
        else:
            raise ValueError(f"Unknown pooling method: {self.pool_method}")

        latent = self.latent_project(pooled)
        reconstruction = self.patch_decode(tokens, shape)
        # Keep the forward tuple used by analysis scripts and older checkpoints.
        return reconstruction, model_input, torch.zeros(1), torch.zeros(1), latent, tokens


class DownstreamPredictor(nn.Module):
    def __init__(
        self,
        ANNEE_Form,
        hidden_dims=(256,),
        num_of_downstream_heads=1,
        latent_dimension=2048,
        downstream_weight=1,
        project=True,
    ):
        super().__init__()
        self.pretrained = ANNEE_Form
        self.downstream_weight = downstream_weight
        if project:
            # Keep the projection parameters so existing checkpoint keys still match.
            self.project = nn.Linear(latent_dimension, round(latent_dimension / 2))

        layers = []
        for in_dim, out_dim in zip([latent_dimension, *hidden_dims], hidden_dims):
            layers.append(nn.Sequential(
                nn.Linear(in_dim, out_dim), nn.LayerNorm(out_dim), nn.SiLU(), nn.Dropout(p=0.1),
            ))
        layers.append(nn.Sequential(nn.Linear(hidden_dims[-1], 64)))
        self.pre_prediction_heads = nn.Sequential(*layers)
        self.heads = nn.ModuleDict({f"head_{i}": nn.Linear(64, 1) for i in range(num_of_downstream_heads)})

    def forward(self, density, key_padding_mask, aug=0):
        reconstruction, model_input, mu, var, latent, tokens = self.pretrained(
            density, key_padding_mask, aug,
        )
        predictions = self.predict(self.pre_prediction_heads(latent))
        return reconstruction, model_input, mu, var, predictions, latent, tokens

    def predict(self, features):
        return torch.cat([head(features) for head in self.heads.values()], dim=-1)

    def loss_function(self, reconstruction, model_input, targets, predictions, padding_mask):
        reconstruction_loss = F.mse_loss(
            reconstruction.masked_fill(padding_mask, 0), model_input.masked_fill(padding_mask, 0),
        )
        prediction_loss = F.l1_loss(predictions, targets)
        loss = (reconstruction_loss + self.downstream_weight * prediction_loss).clamp(0, 1000)
        return {
            "loss": loss,
            "Reconstruction_Loss": reconstruction_loss.detach(),
            "Prediction_Loss": prediction_loss.detach(),
            "first_loss": F.l1_loss(predictions[:, 0], targets[:, 0]).detach(),
            "last_loss": F.l1_loss(predictions[:, -1], targets[:, -1]).detach(),
        }


class ANNEELightning(pl.LightningModule):
    def __init__(self, config, prediction_values):
        super().__init__()
        self.save_hyperparameters()
        self.prediction_values = prediction_values
        self.missing_keys = set()

        model = config["model"]
        train = config["train"]
        self.kernel_size = model["kernel_size"]
        self.uniform_sample = train["sample_uniform"]
        self.augment = train["aug"]
        self.lr_downstream = float(train["learning_rate_downstream"])
        self.lr_compressor = float(train["learning_rate_compressor"])
        self.gamma = train["gamma"]

        # Keep both names for the encoder because existing checkpoints store both.
        self.trans_model = ANNEEForm(
            kernel_size=self.kernel_size,
            input_channels=model["input_channels"],
            token_dimension=model["token_dimension"],
            latent_dim=model["latent_dim"] * model["num_pool_tokens"],
            activation_function=nn.Tanh(),
            num_transformer_blocks=model["num_transformer_blocks"],
            num_transformer_heads=model["num_transformer_heads"],
            kernel_overlap=model["kernel_overlap"],
            feed_forward_ratio=model["feed_forward_ratio"],
            pool_method=model["pool_method"],
            num_pool_tokens=model["num_pool_tokens"],
        )
        self.model = DownstreamPredictor(
            self.trans_model,
            hidden_dims=model["hidden_dims"],
            num_of_downstream_heads=len(model["downstream_heads"]),
            latent_dimension=model["latent_dim"],
            downstream_weight=train["downstream_weight"],
            project=model["project"],
        )

    def forward(self, x, key_padding_mask, aug):
        return self.model(x, key_padding_mask, aug)

    def _batch_losses(self, batch, augment):
        density, indices = batch
        rotated, padding_mask, key_padding_mask = self.rotate_and_mask_data(density.abs(), self.kernel_size)
        reconstruction, model_input, _, _, predictions, _, _ = self(rotated, key_padding_mask, augment)
        targets = self.prediction_values[indices].to(predictions.device)
        return self.model.loss_function(reconstruction, model_input, targets, predictions, padding_mask)

    def training_step(self, batch, batch_idx):
        losses = self._batch_losses(batch, self.augment)
        self.log("Loss", losses["loss"].detach(), prog_bar=True, sync_dist=True)
        self.log("Prediction Loss", losses["Prediction_Loss"])
        self.log("Reconstruction Loss", losses["Reconstruction_Loss"])
        self.log("Pretrained Loss", losses["first_loss"])
        self.log("Finetune Loss", losses["last_loss"])
        return losses["loss"]

    def validation_step(self, batch, batch_idx):
        losses = self._batch_losses(batch, augment=0)
        self.log("val_loss", losses["loss"], sync_dist=True)
        self.log("val_loss_pred", losses["Prediction_Loss"], sync_dist=True)

    def load_compatible_weights(self, path):
        checkpoint_state = torch.load(path, map_location="cpu", weights_only=False)["state_dict"]
        model_state = self.state_dict()
        compatible = {
            name: value
            for name, value in checkpoint_state.items()
            if name in model_state and value.shape == model_state[name].shape
        }
        self.missing_keys = set(self.load_state_dict(compatible, strict=False).missing_keys)
        print("Skipped checkpoint keys", sorted(checkpoint_state.keys() - compatible.keys()))
        print("Model keys left at initialization", sorted(self.missing_keys))

    def on_save_checkpoint(self, checkpoint):
        checkpoint["missing_keys"] = sorted(self.missing_keys)

    def on_load_checkpoint(self, checkpoint):
        self.missing_keys = set(checkpoint.get("missing_keys", ()))

    def configure_optimizers(self):
        existing_params = []
        new_params = []
        for name, param in self.named_parameters():
            if param.requires_grad:
                (new_params if name in self.missing_keys else existing_params).append(param)

        # The original name-to-parameter comparison left this group empty.
        # Keep the group layout and effective learning rates for checkpoint resume.
        optimizer = torch.optim.AdamW([
            {"params": [], "lr": self.lr_compressor},
            {"params": existing_params, "lr": self.lr_downstream},
            {"params": new_params, "lr": self.lr_downstream * 100},
        ])
        return {"optimizer": optimizer, "lr_scheduler": ExponentialLR(optimizer, gamma=self.gamma)}

    @staticmethod
    def sample_uniform_euler(device):
        """Sample a uniform random quaternion and convert it to Euler angles."""
        u1, u2, u3 = (torch.rand((), device=device) for _ in range(3))
        qx = torch.sqrt(1 - u1) * torch.sin(2 * math.pi * u2)
        qy = torch.sqrt(1 - u1) * torch.cos(2 * math.pi * u2)
        qz = torch.sqrt(u1) * torch.sin(2 * math.pi * u3)
        qw = torch.sqrt(u1) * torch.cos(2 * math.pi * u3)

        theta = torch.atan2(2 * (qw * qx + qy * qz), 1 - 2 * (qx.square() + qy.square()))
        phi = torch.asin((2 * (qw * qy - qz * qx)).clamp(-1, 1))
        psi = torch.atan2(2 * (qw * qz + qx * qy), 1 - 2 * (qy.square() + qz.square()))
        return theta, phi, psi

    def rotate_and_mask_data(self, density, kernel_size):
        if self.uniform_sample:
            theta, phi, psi = self.sample_uniform_euler(density.device)
        else:
            theta, phi, psi = (
                torch.tensor(random.random() * 6.28, device=density.device) for _ in range(3)
            )
        zero, one = torch.zeros_like(theta), torch.ones_like(theta)
        cx, cy, cz = theta.cos(), phi.cos(), psi.cos()
        sx, sy, sz = theta.sin(), phi.sin(), psi.sin()
        rx = torch.stack((one, zero, zero, zero, cx, -sx, zero, sx, cx)).reshape(3, 3)
        ry = torch.stack((cy, zero, sy, zero, one, zero, -sy, zero, cy)).reshape(3, 3)
        rz = torch.stack((cz, -sz, zero, sz, cz, zero, zero, zero, one)).reshape(3, 3)
        batch_size, _, x, y, z = density.shape
        affine = F.pad(rx @ ry @ rz, (0, 1)).expand(batch_size, -1, -1)
        grid = F.affine_grid(affine, density.shape, align_corners=False)
        rotated = F.grid_sample(
            density.float(), grid, padding_mode="border", align_corners=False,
        ).to(torch.bfloat16)

        k = kernel_size
        blocks = rotated.reshape(batch_size, 1, x // k, k, y // k, k, z // k, k)
        empty_patches = blocks.sum(dim=(1, 3, 5, 7)).flatten(1) == 0
        return rotated, rotated == 0, empty_patches
