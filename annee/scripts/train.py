import pytorch_lightning as pl
import torch
import math
from torch.nn import functional as F
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import ExponentialLR
from lightning.pytorch.callbacks import ModelCheckpoint
import wandb
import yaml
import pandas as pd
from pathlib import Path
import random
import argparse
import os
from itertools import chain

from dataset import ZarrBucketDataset
from model import ANNEEForm, DownstreamPredictor


# =========================
# Lightning DataModule
# =========================
class ANNEEDataModule(pl.LightningDataModule):
    def __init__(self, train_path, val_path, batch_size, kernel_size):
        super().__init__()
        self.train_path = train_path
        self.val_path = val_path
        self.batch_size = batch_size
        self.kernel_size = kernel_size

    def setup(self, stage=None):
        self.train_dataset = ZarrBucketDataset(self.train_path)
        self.val_dataset = ZarrBucketDataset(self.val_path)

    def train_dataloader(self):
        return DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            num_workers=12,
            pin_memory=True,
            persistent_workers=False,
            prefetch_factor=8,
            collate_fn=self.pad_collate_fn_3d
        )

    def val_dataloader(self):
        return DataLoader(
            self.val_dataset,
            batch_size=self.batch_size,
            num_workers=12,
            pin_memory=True,
            persistent_workers=False,
            prefetch_factor=8,
            collate_fn=self.pad_collate_fn_3d
        )

    def pad_collate_fn_3d(self, batch):
        """
        batch: list of tensors with shape (X_i, Y_i, Z_i)

        returns:
            out: (B, 1, S, S, S) cubic tensor
            indices
        """

        # ----------------------------------------------------
        # 1) CoC-center first (no padding yet)
        # ----------------------------------------------------
        pad_x = round(random.random()*(self.kernel_size-1))
        pad_y = round(random.random()*(self.kernel_size-1))
        pad_z = round(random.random()*(self.kernel_size-1))
        centered = [F.pad(t[0],(pad_x,0,pad_y,0,pad_z,0)) for t in batch]
        
        # centered = [shift_to_center(t[0]) for t in batch]
        indices = [data[1] for data in batch]

        B = len(centered)
        device = centered[0].device
        dtype = centered[0].dtype
        K = self.kernel_size

        # ----------------------------------------------------
        # 2) Determine cubic size
        # ----------------------------------------------------
        max_x = max(t.shape[0] for t in centered)
        max_y = max(t.shape[1] for t in centered)
        max_z = max(t.shape[2] for t in centered)

        cube_size = max(max_x, max_y, max_z)

        def make_divisible(D):
            return D + (K - D % K) % K

        cube_size = make_divisible(cube_size)

        # ----------------------------------------------------
        # 3) Allocate cubic batch tensor
        # ----------------------------------------------------
        out = torch.zeros((B, 1, cube_size, cube_size, cube_size),
                        device=device, dtype=dtype)

        # ----------------------------------------------------
        # 4) Symmetric padding (centre-preserving)
        # ----------------------------------------------------
        for i, t in enumerate(centered):
            X, Y, Z = t.shape

            px = (cube_size - X) // 2
            py = (cube_size - Y) // 2
            pz = (cube_size - Z) // 2

            out[i, 0,
                px:px + X,
                py:py + Y,
                pz:pz + Z] = t

        return out, indices


# =========================
# Lightning Model
# =========================
class ANNEELightning(pl.LightningModule):
    def __init__(self, config, prediction_values, prev_path):
        super().__init__()
        self.save_hyperparameters()

        self.missing_keys = set()

        self.config = config
        self.prediction_values = prediction_values

        # --- model init ---

        kld_weight = float(config['train']['kld_weight'])
        downstream_weight = config['train']['downstream_weight']
        mode = config['train']['mode']

        hidden_dims = config['model']['hidden_dims']
        pool_method = config['model']['pool_method']
        token_dimension = config['model']['token_dimension']
        num_transformer_blocks = config['model']['num_transformer_blocks']
        num_transformer_heads = config['model']['num_transformer_heads']
        feed_forward_ratio = config['model']['feed_forward_ratio']
        kernel_size = config['model']['kernel_size']
        kernel_overlap = config['model']['kernel_overlap']
        latent_dim = config['model']['latent_dim']
        input_channels = config['model']['input_channels']
        num_pool_tokens = config['model']['num_pool_tokens']
        project = config['model']['project']
        num_of_downstream_heads=config['model']['num_of_downstream_heads']

        self.trans_model = ANNEEForm(activation_function=torch.nn.Tanh(),
        latent_dim=latent_dim*num_pool_tokens,
        num_transformer_blocks=num_transformer_blocks,
        num_transformer_heads=num_transformer_heads,
        num_pool_tokens=num_pool_tokens,
        feed_forward_ratio=feed_forward_ratio,
        kernel_size=kernel_size,
        token_dimension=token_dimension,
        kernel_overlap = kernel_overlap,
        pool_method=pool_method,
        input_channels=input_channels)

        self.model = DownstreamPredictor(self.trans_model,
            hidden_dims = hidden_dims,
            num_of_downstream_heads = num_of_downstream_heads,
            latent_dimension = latent_dim,
            downstream_weight = downstream_weight,
            pool_method = pool_method,
            project=project)

        if prev_path is not None:
            self.model.load_state_dict(torch.load(prev_path,weights_only=True))

        # --- hyperparams ---
        self.lr_downstream = float(config['train']['learning_rate_downstream'])
        self.lr_compressor = float(config['train']['learning_rate_compressor'])
        self.gamma = config['train']['gamma']
        self.kernel_size = config['model']['kernel_size']
        self.contrastive_temperature = config['train']['contrastive_temperature']
        self.project = config['model']['project']
        self.contrastive_loss = config['train']['contrastive_loss']

    # =========================
    # Forward
    # =========================
    def forward(self, x, key_padding_mask, aug):
        return self.model(x, key_padding_mask, aug)

    # =========================
    # InfoNCE (unchanged)
    # =========================
    def info_nce_loss(self, z, temperature=0.1):
        B = z.shape[1]
        z = z.reshape(2 * B, -1)
        z = F.normalize(z, dim=1)
        sim = torch.matmul(z, z.T)

        mask = torch.eye(2 * B, device=z.device).bool()
        sim.masked_fill_(mask, -1e9)

        pos = torch.arange(B, device=z.device)
        pos = torch.cat([pos + B, pos])

        logits = sim / temperature
        return F.cross_entropy(logits, pos)

    # =========================
    # BCE loss
    # =========================
    def bce_contrastive_loss(self, z):

        B = z.shape[1]

        z = z.reshape(2 * B, -1)
        z = F.normalize(z, dim=1)

        sim = torch.matmul(z, z.T)

        # Remove self-similarity
        mask = torch.eye(2 * B, device=z.device).bool()

        # Binary targets
        targets = torch.zeros_like(sim)

        idx = torch.arange(B, device=z.device)

        targets[idx, idx + B] = 1
        targets[idx + B, idx] = 1

        # Remove diagonal entries
        sim = sim[~mask]
        targets = targets[~mask]

        loss = F.binary_cross_entropy_with_logits(sim, targets)

        return loss

    # =========================
    # Training Step
    # =========================
    def training_step(self, batch, batch_idx):
        data, indices = batch
        indices = torch.tensor(indices)
        data = torch.abs(data)

        latent_projections = []
        total_loss = 0

        #Cycles twice to allow for contrastive learning#

        for _ in range(2):
            rot, padding_mask, key_padding_mask = self.rotate_and_mask_data(data, self.kernel_size)

            pred_vals = self.prediction_values[indices]

            output, input, predictions, latent_vector, _ = self.model(
                rot, key_padding_mask, self.config['train']['aug']
            )

            if self.project:
                latent_projections.append(self.model.project(latent_vector))
            else:
                latent_projections.append(latent_vector)

            output_max = output.amax(dim=(-3,-2,-1), keepdim=True)
            output = torch.abs(output) / output_max.clamp(min=1e-14)
            #NORMALIZATION VIA DIVISION BY MAXIMUM#
            input_max = input.amax(dim=(-3,-2,-1), keepdim=True)
            input = torch.abs(input) / input_max.clamp(min=1e-14)

            loss_dict = self.model.loss_function(
                output, input,
                pred_vals, predictions,
                padding_mask, key_padding_mask, latent_vector
            )

            total_loss += loss_dict['loss']

        latent_projections = torch.stack(latent_projections)
        if self.contrastive_loss == "InfoNCE":
            info_nce = self.info_nce_loss(latent_projections, temperature=self.contrastive_temperature)
            self.log("Info NCE Loss", info_nce.detach(), sync_dist=True)
            total_loss += info_nce
        if self.contrastive_loss == "BCE":
            bce = self.bce_contrastive_loss(latent_projections)
            self.log("BCE Loss", bce.detach(), sync_dist=True)
            total_loss += bce
        if self.contrastive_loss == "MyFunction":
            my_loss = F.mse_loss(latent_projections[0],latent_projections[1])
            self.log("My Function Loss", my_loss.detach(), sync_dist=True)
            total_loss += my_loss

        # logging
        self.log("Loss", total_loss.detach(), prog_bar=True, sync_dist=True)  
        self.log("Prediction Loss", loss_dict['Prediction_Loss'].detach())
        self.log("Reconstruction Loss", loss_dict['Reconstruction_Loss'].detach())
        self.log("Pretrained Loss", loss_dict["first_loss"].detach())
        self.log("Finetune Loss", loss_dict["last_loss"].detach())

        return total_loss

    # =========================
    # Validation Step
    # =========================
    def validation_step(self, batch, batch_idx):
        data, indices = batch
        indices = torch.tensor(indices)
        data = torch.abs(data)

        rot, padding_mask, key_padding_mask = self.rotate_and_mask_data(data, self.kernel_size)
        pred_vals = self.prediction_values[indices]

        output, input, predictions, latent_vector, _ = self.model(
            rot, key_padding_mask, aug=0
        )

        output_max = output.amax(dim=(-3,-2,-1), keepdim=True)
        output = torch.abs(output) / output_max.clamp(min=1e-14)
        #NORMALIZATION VIA DIVISION BY MAXIMUM#
        input_max = input.amax(dim=(-3,-2,-1), keepdim=True)
        input = torch.abs(input) / input_max.clamp(min=1e-14)

        loss_dict = self.model.loss_function(
            output, input,
            pred_vals, predictions,
            padding_mask, key_padding_mask, latent_vector
        )

        self.log("val_loss", loss_dict['loss'], sync_dist=True)
        self.log("val_loss_pred", loss_dict['Prediction_Loss'], sync_dist=True)


    # =========================
    # Optimizers
    # =========================
    def configure_optimizers(self):
        high_lr_downstream_params = []
        normal_lr_downstream_params = []
        compressor_params = []
        for name, param in self.named_parameters():
            if not param.requires_grad:
                continue
            
            if name in self.model.pretrained.parameters():
                compressor_params.append(param)
            elif name in self.missing_keys:
                high_lr_downstream_params.append(param)
            else:
                normal_lr_downstream_params.append(param)

        print(f"Normal LR params: {sum(p.numel() for p in normal_lr_downstream_params):,}")
        print(f"High LR params:   {sum(p.numel() for p in high_lr_downstream_params):,}")
        print(f"Compressor Params:   {sum(p.numel() for p in compressor_params):,}")
        optimizer = torch.optim.AdamW([
            {"params": compressor_params, "lr": self.lr_compressor},
            {"params": normal_lr_downstream_params, "lr": self.lr_downstream},
            {"params": high_lr_downstream_params, "lr": self.lr_downstream*100}
        ])

        scheduler = ExponentialLR(optimizer, gamma=self.gamma)

        return {
            "optimizer": optimizer,
            "lr_scheduler": scheduler
        }

    # =========================
    # rotate + mask (reuse yours)
    # =========================

    def sample_uniform_euler(self, device):
        """
        Uniformly sample 3D rotations on SO(3),
        returning Euler angles compatible with
        your downstream RX @ RY @ RZ implementation.
        """

        u1 = torch.rand(1, device=device)
        u2 = torch.rand(1, device=device)
        u3 = torch.rand(1, device=device)

        # Uniform quaternion sampling (Shoemake)
        qx = torch.sqrt(1 - u1) * torch.sin(2 * math.pi * u2)
        qy = torch.sqrt(1 - u1) * torch.cos(2 * math.pi * u2)
        qz = torch.sqrt(u1) * torch.sin(2 * math.pi * u3)
        qw = torch.sqrt(u1) * torch.cos(2 * math.pi * u3)

        # Quaternion -> Euler conversion
        # Compatible with RX @ RY @ RZ convention

        t0 = 2.0 * (qw * qx + qy * qz)
        t1 = 1.0 - 2.0 * (qx * qx + qy * qy)
        theta = torch.atan2(t0, t1)

        t2 = 2.0 * (qw * qy - qz * qx)
        t2 = torch.clamp(t2, -1.0, 1.0)
        phi = torch.asin(t2)

        t3 = 2.0 * (qw * qz + qx * qy)
        t4 = 1.0 - 2.0 * (qy * qy + qz * qz)
        psi = torch.atan2(t3, t4)

        return theta[0], phi[0], psi[0]

    def rotate_and_mask_data(self, data, kernel_size):
        """
        Flow:
            original → cubic pad
            rotated  → cubic pad (same size)
            model processes rotated
            loss computed vs original
        """

        # ----------------------------------------------------
        # 1) Original (non-rotated)
        # ----------------------------------------------------
        B, _, X, Y, Z = data.shape
        device = data.device

        # ----------------------------------------------------
        # 2) Rotated version
        # ----------------------------------------------------
        theta, phi, psi = self.sample_uniform_euler(device)
        rot = self.rotate_batch(data.float(),theta,phi,psi,B,device).to(torch.bfloat16)
        rot = data
        B,_,X,Y,Z = rot.shape
        K = kernel_size

        # ----------------------------------------------------
        # 6) padding_mask (voxel-level)
        #     Based ONLY on original tensor
        # ----------------------------------------------------
        #CHANGED
        padding_mask = (rot == 0)

        def block_empty(t):
            blocks = t.reshape(
                B, 1,
                X // K, K,
                Y // K, K,
                Z // K, K
            )
            block_charge = blocks.sum(dim=(1, 3, 5, 7))
            return (block_charge == 0)

        rot_empty = block_empty(rot)

        # True iff BOTH are empty
        #CHANGED
        key_padding_mask = rot_empty
        key_padding_mask = key_padding_mask.view(B, -1)

        return rot, padding_mask, key_padding_mask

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
        return F.pad(rot_mat,(0,1,0,0)).repeat(batch_size,1,1)

    def rotate_batch(self,batch,theta,phi,psi,batch_size,device):
        rot_mat = self.get_rot_mat(theta,phi,psi,batch_size,device)
        norm_grid = F.affine_grid(rot_mat,batch.size(),align_corners=False)
        rotated_mat = F.grid_sample(batch,norm_grid,mode='bilinear',align_corners=False,padding_mode="border")
        return rotated_mat


# =========================
# MAIN
# =========================
if __name__ == "__main__":
    
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_path",
                        type=Path,
                        help="Path to the data folder with val_data and train_data inside.",)
    parser.add_argument("--orig_model_path",
                        type=Path,
                        help="Location of original model if exists",)
    parser.add_argument("--checkpoint_path",
                        type=Path,
                        help="Location of lightning checkpoint if exists",)
    parser.add_argument("--config_path",
                        type=Path,
                        help="Location of model folder",)
    parser.add_argument("--values_path",
                        type=Path,
                        help="Location of the values that are to be predicted by the model. The values should be provided using the same indexing as the val_inds and train_inds",)
    parser.add_argument("--name",
                        type=str,
                        help="Name of the project when placed onto wandb",
                        default="Experiment")
    args: argparse.Namespace = parser.parse_args()
    data_path = args.data_path
    config_path = args.config_path
    orig_model_path = args.orig_model_path
    values_path = args.values_path
    checkpoint_path = args.checkpoint_path
    name = args.name

    if not checkpoint_path.exists():
        checkpoint_path = None
        print("No Checkpoint Found at checkpoint_path, loaded new model", flush=True)

    config = config_path / "config.yaml"
    train_path = data_path / "train_data"
    val_path = data_path / "val_data"

    lustre_ckpt_dir = config_path / "checkpoints"
    lustre_ckpt_dir.mkdir(parents=True,exist_ok=True)

    config = yaml.safe_load(open(config))

    local_root = Path(os.environ["TMPDIR"])
    log_dir = local_root / "logs"
    log_dir.mkdir(parents=True,exist_ok=True)

    num_of_downstream_heads = config['model']['num_of_downstream_heads']

    # ---- prediction values ----
    df = pd.read_csv(values_path)

    cols = df.columns.tolist()
    cols_to_use = cols[4:4+num_of_downstream_heads]
    maxes = []
    mins = []
    for col in cols_to_use:
        minimum = min(df[col])
        mins.append(minimum)
        maxes.append(max(df[col]-minimum))

    torch.set_float32_matmul_precision('high')

    qm9_vals = []
    for row in df.iterrows():
        append_val = []
        append_val_raw = []
        for i, col in enumerate(cols_to_use):
            append_val.append((row[1][col]-mins[i])/maxes[i])
        qm9_vals.append(append_val)
    prediction_values = torch.FloatTensor(qm9_vals)

    # ---- DataModule ----
    dm = ANNEEDataModule(
        train_path=train_path,
        val_path=val_path,
        batch_size=config['train']['batch_size'],
        kernel_size=config['model']['kernel_size']
    )

    model = ANNEELightning(config, prediction_values, prev_path = orig_model_path)

    #LOAD AS MUCH OF CHECKPOINT AS POSSIBLE, WILL LOG ANY MISMATCHES

    if checkpoint_path is not None:
        ckpt = torch.load(checkpoint_path)
        old_state = ckpt['state_dict']

        new_state = model.state_dict()
        skipped = []

        compatible = {}

        for k, v in old_state.items():

            if k not in new_state:
                skipped.append((k, "missing"))
                continue

            if v.shape != new_state[k].shape:
                skipped.append((k, (v.shape, new_state[k].shape)))
                continue

            compatible[k] = v

        print("Skipped keys:")
        for item in skipped:
            print(item)

        missing, unexpected = model.load_state_dict(compatible, strict=False)

        model.missing_keys = set(missing)

        print("Missing keys after load:")
        for k in missing:
            print(k)

        print("Unexpected keys after load:")
        for k in unexpected:
            print(k)

    # ---- WandB Logger ----
    wandb_logger = pl.loggers.WandbLogger(
        project="AblationStudies",
        name=name,
        save_dir=str(log_dir)
    )

    slurm_job_id = os.environ.get("SLURM_JOB_ID", "local")

    num_nodes = int(os.environ.get("SLURM_JOB_NUM_NODES"))

    checkpoint_callback = ModelCheckpoint(
        dirpath=str(lustre_ckpt_dir),
        filename=f"job_{slurm_job_id}" + "-{epoch:02d}-{step}",
        save_top_k=10,
        monitor="val_loss_pred",
        mode="min",
        save_last=True,
        enable_version_counter=True
    )

    print("RANK:", os.environ.get("SLURM_PROCID"))
    print("CUDA_VISIBLE_DEVICES:", os.environ.get("CUDA_VISIBLE_DEVICES"))
    print("CUDA AVAILABLE:", torch.cuda.is_available())
    print("CUDA COUNT:", torch.cuda.device_count())

    # ---- Trainer ----
    trainer = pl.Trainer(
        accelerator="gpu",
        devices=torch.cuda.device_count(),
        num_nodes=num_nodes,
        strategy="ddp",
        precision="bf16-mixed",
        max_epochs=config['train']['epochs'],
        logger=wandb_logger,
        log_every_n_steps=200,
        enable_checkpointing=False,
        callbacks=[checkpoint_callback]
    )

    if config['train']['new_params']:
        trainer.fit(model, dm)
    else:
        trainer.fit(model, dm, ckpt_path=checkpoint_path, weights_only=False)