import pytorch_lightning as pl
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import ExponentialLR
import wandb
import yaml
import pandas as pd
from pathlib import Path
import random
import argparse
from lightning.pytorch import seed_everything

from dataset import ZarrBucketDataset
from model import ANNEEForm, DownstreamPredictor


# =========================
# Lightning DataModule
# =========================
class ANNEEDataModule(pl.LightningDataModule):
    def __init__(self, predict_path, batch_size, kernel_size):
        super().__init__()
        self.val_path = predict_path
        self.batch_size = batch_size
        self.kernel_size = kernel_size

    def setup(self, stage=None):
        self.val_dataset = ZarrBucketDataset(self.val_path)

    def predict_dataloader(self):
        g = torch.Generator()
        g.manual_seed(42)
        return DataLoader(
            self.val_dataset,
            batch_size=self.batch_size,
            num_workers=12,
            pin_memory=True,
            persistent_workers=True,
            prefetch_factor=8,
            generator=g,
            collate_fn=self.pad_collate_fn_3d,
            shuffle=False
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
        centered = [t[0] for t in batch]
        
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

        self.config = config
        self.prediction_values = prediction_values

        # --- model init ---

        downstream_weight = config['train']['downstream_weight']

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
    def predict_step(self, batch):
        data, indices = batch
        total_predictions = []
        total_latents = []
        indices = torch.tensor(indices)

        #20 random rotations so we get an idea of rotational error
        for i in range(20):
            input, padding_mask, key_padding_mask = self.rotate_and_mask_data(data, self.kernel_size)
            pred_vals = self.prediction_values[indices]
            output, input, mu, log_var, predictions, latent_vector, _ = self.model(
                input, key_padding_mask, 0
            )
            total_predictions.append(predictions)
            total_latents.append(latent_vector.detach())
        total_predictions = torch.stack(total_predictions)
        total_latents = torch.stack(total_latents)
        means = torch.mean(total_predictions,dim=0)
        stds = torch.std(total_predictions,dim=0)
        return {
        "y_true": pred_vals.detach().cpu(),
        "y_pred_mean": means.detach().cpu(),
        "y_pred_std" : stds.detach().cpu(),
        "latent_vars": total_latents.detach().cpu(),
        "y_sample" : predictions.detach().cpu(),
        "indices" : indices.detach().cpu()
    }
    # =========================
    # rotate + mask (reuse yours)
    # =========================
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
    
    seed_everything(42,workers=True)

    parser = argparse.ArgumentParser()
    parser.add_argument("--data_path",
                        type=Path,
                        help="Path to the data folder with val_data and train_data inside.",)
    parser.add_argument("--model_path",
                        type=Path,
                        help="Location of model folder",)
    parser.add_argument("--values_path",
                        type=Path,
                        help="Location of the values that are to be predicted by the model. The values should be provided using the same indexing as the val_inds and train_inds",)
    parser.add_argument("--config_path",
                        type=Path,
                        help="Config for model parameters",)
    parser.add_argument("--out_string",
                        type=str,
                        help="Name of output file to save predictions to",)

    args: argparse.Namespace = parser.parse_args()
    data_path = args.data_path
    model_path = args.model_path
    values_path = args.values_path
    config_path = args.config_path
    out_string = args.out_string

    val_path = args.data_path

    config = yaml.safe_load(open(config_path))

    num_preds = config['model']['num_of_downstream_heads']

    # ---- prediction values ----
    df = pd.read_csv(values_path)

    cols = df.columns.tolist()
    cols_to_use = cols[4:4+num_preds]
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
        for i, col in enumerate(cols_to_use):
            append_val.append((row[1][col]-mins[i])/maxes[i])
        qm9_vals.append(append_val)
    prediction_values = torch.FloatTensor(qm9_vals)

    # ---- DataModule ----
    dm = ANNEEDataModule(
        predict_path=val_path,
        batch_size=24,
        kernel_size=24,
    )

    # ---- Model ----
    model = ANNEELightning(config, prediction_values, prev_path = None)
    # ---- WandB Logger ----
    wandb_logger = pl.loggers.WandbLogger(
        project="ANNEEFullTraining",
        name="lightning-trial"
    )

    # ---- Trainer ----
    trainer = pl.Trainer(
        accelerator="gpu",
        devices=1,           
        strategy="ddp",
        precision="bf16-mixed",    
        logger=wandb_logger,
        log_every_n_steps=200,
        enable_checkpointing=True
    )


    print("STARTING",flush=True)
    preds = trainer.predict(model,dm,ckpt_path=model_path)
    torch.save(preds,out_string)