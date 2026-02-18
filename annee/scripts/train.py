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

def CreateDataLoader(dataset,batch_size):
    loader = DataLoader(dataset,batch_size=batch_size,shuffle=False,num_workers=12,prefetch_factor=8,collate_fn=pad_collate_fn_3d)
    return loader

def is_bad_batch(data, key_padding_mask, padding_mask):
    if not torch.isfinite(data).all():
        return True

    valid = ~key_padding_mask
    if 0 in valid.sum(dim=1):
        return True

    if data.abs().max() > 1e7:  # tune threshold
        return True

    return False

def train_one_epoch(epoch,step_total,gradient_accumulation):
    optimizer.zero_grad(set_to_none=True)
    num_passes_since_update = 0
    running_loss = 0.
    running_downstream_loss = 0.
    running_KLD_loss = 0.
    running_recons_loss = 0.
    running_prediction_loss = 0.
    last_loss = 0.
    for i, indexed_data in enumerate(training_loader):
        num_passes_since_update += 1
        step_total+=1
            # Zero your gradients for every batch!
        data = torch.abs(indexed_data[0]).to(device)

        indices = indexed_data[1]
        key_padding_mask = indexed_data[2].to(device)
        padding_mask = indexed_data[3].to(device)
        pred_vals = prediction_values[indices]
            # Make predictions for this batch
        #Modifying the data to assist with learning#
        # Safe epsilon for FP32

        eps = 1e-12

        if take_log:
            
            data = torch.log(data.clamp(min=eps))

            # Safe normalization
            data_min = data.amin(dim=(-3,-2,-1), keepdim=True)
            data = data - data_min

        data_max = data.amax(dim=(-3,-2,-1), keepdim=True)
        data = torch.abs(data) / data_max.clamp(min=eps)

        if input_channels == 2:
            mask = torch.sigmoid(70 * (data - 0.9*torch.max(data)))
            ed = data * (1 - mask)
            ed = ed + mask * torch.max(ed)
            cusps = data * mask
            data = torch.cat((ed,cusps),dim=1)

        if is_bad_batch(data,key_padding_mask,padding_mask):
            print("BAD BATCH")
            print(i,flush=True)
            continue

        with torch.autocast(device_type="cuda",dtype=torch.bfloat16):
            output, input, mu, log_var, predictions, latent_vector, transformer_output = model(data,key_padding_mask)
            # Compute the loss and its gradients - Here we compute loss based on unrotated sample as 
            # this will ideally yield a rotationally invariant latent space
            loss_out = model.loss_function(output, input, mu, log_var, pred_vals, predictions, padding_mask, key_padding_mask, latent_vector)
        loss = loss_out['loss']
        if torch.isinf(loss) or torch.isnan(loss):
            print(i)
            print("-------------------INPUT----------------------")
            print(input)
            print("-------------------OUTPUT----------------------")
            print(output)
            print("-------------------KEY_PADDING_MASK----------------------")
            print(key_padding_mask)
            print("-------------------PADDING_MASK----------------------")
            print(padding_mask)
            print("-------------------DATA----------------------")
            print(data)
            print(loss_out['loss'])
            print(loss_out['Downstream_Loss'])
            print(loss_out['KLD'])
            print(loss_out['Reconstruction_Loss'])
            raise Exception("Nan loss experienced")
        else:
            loss.backward()
            if num_passes_since_update == gradient_accumulation:
                num_passes_since_update = 0.
            # Adjust learning weights
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
            # Gather data and report
            running_loss += loss
            running_recons_loss += loss_out['Reconstruction_Loss']
            running_KLD_loss += loss_out['KLD']
            running_downstream_loss += loss_out['Downstream_Loss']
            running_prediction_loss += loss_out['Prediction_Loss']

            if i % 1000 == 0 and i != 0:
                last_loss = running_loss.item() / 1000 # loss per batch
                last_loss_recons = running_recons_loss.item() / 1000 # loss per batch
                last_loss_KLD = running_KLD_loss.item() / 1000 # loss per batch
                last_loss_downstream = running_downstream_loss.item() / 1000 # loss per batch
                last_loss_prediction = running_prediction_loss.item() / 1000
                print('  batch {} loss: {}'.format(i + 1, last_loss))
                wandb.log({"KLD Loss":last_loss_KLD,"Downstream Loss":last_loss_downstream,"Reconstruction Loss":last_loss_recons,"Loss":last_loss,"Prediction Loss":last_loss_prediction})
                running_loss = 0.
                running_downstream_loss = 0.
                running_KLD_loss = 0.
                running_recons_loss = 0.
                running_prediction_loss = 0.
    scheduler.step()
    return last_loss, step_total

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
    gamma = config['train']['gamma']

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

    def pad_collate_fn_3d(batch, kernel_size = kernel_size, rotate: bool = True):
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

    if check_path.exists():
        model.load_state_dict(torch.load(check_path, weights_only=True, map_location=device),strict = False)
        print("Loaded model from checkpoint (FORMER)")
    else:
        print("No existing checkpoint found, loaded new model")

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

    optimizer = torch.optim.AdamW([{"params" : model.pretrained.parameters(), "lr":lr_compressor},
                                              {"params" : model.prediction_heads.parameters(), "lr":lr_downstream}])

    scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer,gamma=gamma)

    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    epoch_number = 0

    wandb.login()
    wandb.init(project="ANNEE-Form", config={"learning_rate":[lr_downstream,lr_compressor],"epochs":EPOCHS}, name=name)

    step_total = 0

    training_data_base = IndexedDataset(train_path,train_inds)
    validation_data_base = IndexedDataset(val_path,val_inds)

    for epoch in range(EPOCHS):
        training_data = ShuffleBufferDataset(
            training_data_base,
            buffer_size=shuffle_buffer,  # tune this
            seed=epoch      # or set per-epoch
        )

        validation_data = ShuffleBufferDataset(
            validation_data_base,
            buffer_size=shuffle_buffer,  # tune this
            seed=epoch        # or set per-epoch
        )

        training_loader = CreateDataLoader(training_data,batch_size)
        validation_loader = CreateDataLoader(validation_data,batch_size)
        #LOAD DATASETS#
        print('EPOCH {}:'.format(epoch_number + 1), flush=True) 

        # Make sure gradient tracking is on, and do a pass over the data
        model.train(True)
        avg_loss, step_total = train_one_epoch(epoch_number+1,step_total,accumulation)

        running_vloss = 0.0
        # Set the model to evaluation mode, disabling dropout and umath.sing population
        # statistics for batch normalization.
        model.eval()
        # Disable gradient computation and reduce memory consumption.
        with torch.no_grad():
            for i, vindexed_data in enumerate(validation_loader):
                vdata = torch.abs(vindexed_data[0]).to(device)

                vindices = vindexed_data[1]
                vkey_padding_mask = vindexed_data[2].to(device)
                vpadding_mask = vindexed_data[3].to(device)

                eps = 1e-12
                if take_log:
                    vdata = torch.log(vdata.clamp(min=eps))

                    # Safe normalization
                    data_min = vdata.amin(dim=(-3,-2,-1), keepdim=True)
                    vdata = vdata - data_min

                data_max = vdata.amax(dim=(-3,-2,-1), keepdim=True)
                vdata = vdata / data_max.clamp(min=eps)

                if is_bad_batch(vdata,vkey_padding_mask,vpadding_mask):
                    print("BAD BATCH")
                    print(i,flush=True)
                    print("Nan: ", True in torch.isnan(vdata))
                    print("Inf, ", True in torch.isinf(vdata))
                    continue

                if input_channels == 2:
                    mask = torch.sigmoid(70 * (vdata - 0.9*torch.max(vdata)))
                    #input_mat = input_mat * mask
                    ed = vdata * (1 - mask)
                    ed = ed + mask * torch.max(ed)
                    cusps = vdata * mask
                    vdata = torch.cat((ed,cusps),dim=1)

                with torch.autocast(device_type="cuda",dtype=torch.bfloat16):
                    vpred_vals = prediction_values[vindices]
                    voutput, vinput, vmu, vlog_var, vpredictions, vlatent_vector, vtokens = model(vdata,vkey_padding_mask)
                # Compute the loss and its gradients
                    vloss = model.loss_function(voutput, vinput, vmu, vlog_var, vpred_vals, vpredictions, vpadding_mask, vkey_padding_mask, vlatent_vector)

                    running_vloss += vloss['loss']
        avg_vloss = running_vloss / (i + 1)
        # Log the running loss averaged per batch
        # for both training and validation
        wandb.log({"AVG Loss":avg_loss,"AVG Validation Loss":avg_vloss})

        # Track best performance, and save the model's state
        if avg_vloss < best_vloss:
            best_vloss = avg_vloss
            config['train']['best_loss'] = avg_vloss.item()
            torch.save(model.state_dict(), check_path)
            print(epoch_number, flush=True)
            print("SAVED", flush=True)
        config['train']['learning_rate_downstream'] = optimizer.param_groups[1]['lr']
        config['train']['learning_rate_compressor'] = optimizer.param_groups[0]['lr']
        with open("config.yaml","w") as outfile:
            yaml.dump(config,outfile)
        epoch_number += 1
    wandb.finish()

#EXECUTION COMMAND: python scripts/train.py --checkpoint_path /home/eb883/rds/rds-mphil-rkVIP0ZCj0k/ellis/annee/annee/runs/TransformerModels/ANNEE-Form12/model.pt --train_path /home/eb883/rds/rds-mphil-rkVIP0ZCj0k/ellis/annee/annee/runs/TransformerModels/ANNEE-Form12/config.yaml --validation_path /home/eb883/rds/rds-mphil-rkVIP0ZCj0k/ellis/annee/annee/data/Matrices_64/val_data --name "First Trial" --config /home/eb883/rds/rds-mphil-rkVIP0ZCj0k/ellis/annee/annee/runs/Downstream_CLS/config.yaml --model /home/eb883/rds/rds-mphil-rkVIP0ZCj0k/ellis/annee/annee/runs/Downstream_CLS/model.pt