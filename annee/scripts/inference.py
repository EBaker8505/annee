import wandb
import csv
from datetime import datetime
from dataset import IndexedDataset, ShuffleBufferDataset
import argparse
from pathlib import Path
from model import ANNEEForm, DownstreamPredictor
import random
import yaml
from torch.optim.lr_scheduler import ExponentialLR
from torch.nn import functional as f
import torch
from torch.utils.data import DataLoader
from utils import get_padding_mask
from tqdm import tqdm

def CreateDataLoader(dataset,batch_size):
    loader = DataLoader(dataset,batch_size=batch_size,shuffle=False,num_workers=8,prefetch_factor=4,collate_fn=pad_collate_fn_3d)
    return loader
    
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_path",
                        type=Path,
                        help="Path to the data folder with val_data and train_data inside.",
                        default=Path("/home/eb883/rds/rds-mphil-rkVIP0ZCj0k/ellis/annee/annee/data/Matrices_raw_96"))
    parser.add_argument("--model_path",
                        type=Path,
                        help="Location of the folder containing config.yaml and model.pt (if first run then model.pt will be created)",
                        default=Path(""))
    parser.add_argument("--values_path",
                        type=Path,
                        help="Location of the values that are to be predicted by the model. The values should be provided using the same indexing as the val_inds and train_inds",
                        default=Path("/home/eb883/rds/rds-mphil-rkVIP0ZCj0k/ellis/annee/annee/data/qm9_molnet/gdb9.sdf.csv"))
    parser.add_argument("--name",
                        type=str,
                        help="Name of WANDB run",
                        default="Trial run")       
    args: argparse.Namespace = parser.parse_args()
    data_path = args.data_path
    model_path = args.model_path
    values_path = args.values_path
    name = args.name

    config = model_path / "config.yaml"
    train_path = data_path / "train_data"
    val_path = data_path / "val_data"
    train_inds = data_path / "train_inds"
    val_inds = data_path / "val_inds"

    check_path = model_path / "model.pt"
    inference_path = model_path / "inference"

    #LOAD HYPERPARAMS#
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    config = yaml.safe_load(open(config))
    lr_downstream = float(config['train']['learning_rate_downstream'])
    lr_compressor = float(config['train']['learning_rate_compressor'])
    EPOCHS = config['train']['epochs']
    accumulation = config['train']['accumulation']
    shuffle_buffer = config['train']['shuffle_buffer']
    batch_size = config['train']['batch_size']
    kld_weight = float(config['train']['kld_weight'])
    warmup_time = float(config['train']['warmup_time'])
    downstream_weight = config['train']['downstream_weight']
    take_log = config['train']['take_log']
    best_vloss = config['train']['best_loss']
    mode = config['train']['mode']

    hidden_dims = config['model']['hidden_dims']
    num_of_downstream_heads = config['model']['num_of_downstream_heads']
    prediction_start = config['model']['prediction_start']
    pool_method = config['model']['pool_method']
    token_dimension = config['model']['token_dimension']
    num_transformer_blocks = config['model']['num_transformer_blocks']
    num_transformer_heads = config['model']['num_transformer_heads']
    feed_forward_ratio = config['model']['feed_forward_ratio']
    max_input_size = config['model']['max_input_size']
    kernel_size = config['model']['kernel_size']
    kernel_overlap = config['model']['kernel_overlap']
    latent_dim = config['model']['latent_dim']
    input_channels = config['model']['input_channels']
    reconstruct = config['model']['reconstruct']
    num_pool_tokens = config['model']['num_pool_tokens']
    print("Train params: ", config['train'])
    print("Model params", config['model'])

    #Define pad_collate_fn_3d based on the kernel size used by the model#
    def rotate_batch(input: torch.Tensor):
        rots_x = torch.randint(4,(1,)).item()
        rots_y = torch.randint(4,(1,)).item()
        rots_z = torch.randint(4,(1,)).item()
        input = torch.rot90(input,k=rots_x,dims=(3,4))
        input = torch.rot90(input,k=rots_y,dims=(2,4))
        input = torch.rot90(input,k=rots_z,dims=(2,3))
        return input

    def center_of_charge(tensor: torch.Tensor):
        """
        tensor: (X, Y, Z) electron density
        returns: (cx, cy, cz) in index coordinates
        """
        device = tensor.device
        X, Y, Z = tensor.shape

        grid_x = torch.arange(X, device=device)
        grid_y = torch.arange(Y, device=device)
        grid_z = torch.arange(Z, device=device)

        xx, yy, zz = torch.meshgrid(grid_x, grid_y, grid_z, indexing="ij")

        mass = tensor.sum()
        if mass == 0:
            # pathological but safe
            return torch.tensor([(X-1)/2, (Y-1)/2, (Z-1)/2], device=device)

        cx = (tensor * xx).sum() / mass
        cy = (tensor * yy).sum() / mass
        cz = (tensor * zz).sum() / mass

        return torch.stack([cx, cy, cz])

    def shift_to_center(tensor: torch.Tensor):
        """
        tensor: (X, Y, Z)
        returns: shifted tensor with CoC at center
        """
        X, Y, Z = tensor.shape
        coc = center_of_charge(tensor)

        target = torch.tensor(
            [(X - 1) / 2, (Y - 1) / 2, (Z - 1) / 2],
            device=tensor.device,
        )

        shift = torch.round(target - coc).to(torch.int64)

        return torch.roll(
            tensor,
            shifts=tuple(shift.tolist()),
            dims=(0, 1, 2),
        )

    def pad_collate_fn_3d(batch, kernel_size = 24, rotate: bool = True):
        """
        batch: list of tensors with shape (X_i, Y_i, Z_i)

        returns:
            out:              (B, 1, X, Y, Z)
            key_padding_mask: (B, N, 1)
            padding_mask:     (B, 1, X, Y, Z)
        """

        # ----------------------------------------------------
        # 1) CoC-center first (no padding yet)
        # ----------------------------------------------------
        centered = [shift_to_center(t[0]) for t in batch]
        indices = [data[1] for data in batch]

        B = len(centered)
        device = centered[0].device
        dtype = centered[0].dtype
        K = kernel_size

        # ----------------------------------------------------
        # 2) Find padded batch size (divisible by K)
        # ----------------------------------------------------
        max_x = max(t.shape[0] for t in centered)
        max_y = max(t.shape[1] for t in centered)
        max_z = max(t.shape[2] for t in centered)

        def make_divisible(D):
            return D + (K - D % K) % K

        max_x = make_divisible(max_x)
        max_y = make_divisible(max_y)
        max_z = make_divisible(max_z)

        # ----------------------------------------------------
        # 3) Pad samples symmetrically
        # ----------------------------------------------------
        out = torch.zeros((B, 1, max_x, max_y, max_z),
                        device=device, dtype=dtype)

        for i, t in enumerate(centered):
            X, Y, Z = t.shape
            px = (max_x - X) // 2
            py = (max_y - Y) // 2
            pz = (max_z - Z) // 2

            out[i, 0,
                px:px + X,
                py:py + Y,
                pz:pz + Z] = t

        # ----------------------------------------------------
        # 4) Apply rotation BEFORE mask construction
        # ----------------------------------------------------
        if rotate:
            out = rotate_batch(out)

        # ----------------------------------------------------
        # 5) Build padding_mask (voxel-level)
        # ----------------------------------------------------
        padding_mask = (out == 0)

        # ----------------------------------------------------
        # 6) Build key_padding_mask (kernel-level)
        # ----------------------------------------------------
        blocks = out.reshape(
            B, 1,
            max_x // K, K,
            max_y // K, K,
            max_z // K, K
        )


        block_charge = blocks.sum(dim=(1, 3, 5, 7))
        key_padding_mask = (block_charge == 0)
        key_padding_mask = key_padding_mask.view(B, -1)

        return out, indices, key_padding_mask, padding_mask
    #LOAD MODELS#
    trans_model = ANNEEForm(mode=mode,
    activation_function=torch.nn.Tanh(),latent_dim=latent_dim*num_pool_tokens,kld_weight=kld_weight,num_transformer_blocks=num_transformer_blocks,
    num_transformer_heads=num_transformer_heads,num_pool_tokens=num_pool_tokens,feed_forward_ratio=feed_forward_ratio,kernel_size=kernel_size,
    token_dimension=token_dimension,kernel_overlap = kernel_overlap, device=device,pool_method=pool_method,input_channels=input_channels).to(device)

    model = DownstreamPredictor(trans_model,
                 hidden_dims = hidden_dims,
                 num_of_downstream_heads = num_of_downstream_heads,
                 latent_dimension = latent_dim*65,
                 kld_weight = kld_weight,
                 downstream_weight = downstream_weight,
                 pool_method = pool_method,
                 device = device,
                 mode = mode).to(device)

    model.load_state_dict(torch.load(check_path, weights_only=True, map_location=device),strict = False)

    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    epoch_number = 0

    step_total = 0

    #LOAD DATASETS#
    validation_data_base = IndexedDataset(val_path,val_inds)

    validation_data = ShuffleBufferDataset(
        validation_data_base,
        buffer_size=shuffle_buffer,  # tune this
        seed=0        # or set per-epoch
    )

    validation_loader = CreateDataLoader(validation_data,batch_size)
    print('EPOCH {}:'.format(epoch_number + 1), flush=True)

    latent_vectors = []
    predicted_save = []
    true_save = []

    dataset_values = torch.zeros(0,num_of_downstream_heads)

    with open(values_path, "r") as file:
        reader = csv.reader(file)
        for i,line in enumerate(reader):
            if i == 0:
                continue
            line = torch.tensor([float(value) for j, value in enumerate(line) if j > prediction_start+3 and j <= prediction_start+3+num_of_downstream_heads]).unsqueeze(0)
            dataset_values = torch.cat((dataset_values,torch.tensor(line)))
    values = []
    for i in range(num_of_downstream_heads):
        val_set = torch.tensor([value[i] for value in dataset_values])
        val_set = val_set-torch.min(val_set)
        values.append(val_set/torch.max(val_set))
    
    prediction_values = []
    for i in range(values[0].shape[0]):
        prediction_values.append(torch.tensor([value[i] for value in values]))

    prediction_values = torch.cat(prediction_values,dim=0).to(device)
    prediction_values = prediction_values.view(-1,num_of_downstream_heads)

    model.eval()
    with torch.no_grad():
        for i, vindexed_data in tqdm(enumerate(validation_loader)):
        
            vdata = torch.abs(vindexed_data[0]).to(device)
            vindices = vindexed_data[1]
            vkey_padding_mask = vindexed_data[2].to(device)
            vpadding_mask = vindexed_data[3].to(device)
            vdata = vdata.to(device)

            eps = 1e-12
            if take_log:
                vdata = torch.log(vdata.clamp(min=eps))

                # Safe normalization
                data_min = vdata.amin(dim=(-3,-2,-1), keepdim=True)
                vdata = vdata - data_min

            data_max = vdata.amax(dim=(-3,-2,-1), keepdim=True)
            vdata = vdata / data_max.clamp(min=eps)

            if input_channels == 2:
                mask = torch.sigmoid(70 * (vdata - 0.9*torch.max(vdata)))
                #input_mat = input_mat * mask
                ed = vdata * (1 - mask)
                ed = ed + mask * torch.max(ed)
                cusps = vdata * mask
                vdata = torch.cat((ed,cusps),dim=1)

            with torch.autocast(device_type="cuda",dtype=torch.bfloat16):
                voutput, vinput, vmu, vlog_var, vpredictions, vlatent_vector, vtokens = model(vdata,vkey_padding_mask)
                if i % 300 == 0:
                    string_to_save = "output"+str(i)+".pt"
                    torch.save(voutput.detach().cpu(), inference_path / string_to_save)
                    string_to_save =  "input"+str(i)+".pt"
                    torch.save(vinput.detach().cpu(), inference_path / string_to_save)
                    string_to_save = "padding_mask"+str(i)+".pt"
                    torch.save(vpadding_mask.detach().cpu(), inference_path / string_to_save)
                if i < 20:
                    latent_vectors.append([vlatent_vector.detach(),vindices])
                vpred_vals = prediction_values[vindices]
                predicted_save.append(vpredictions.detach())
                true_save.append(vpred_vals.detach())
                if i == 20:
                    torch.save(latent_vectors,"LatentVars.pt")
        torch.save(predicted_save,inference_path / "predicted_vals.pt")
        torch.save(true_save,inference_path / "true_vals.pt")