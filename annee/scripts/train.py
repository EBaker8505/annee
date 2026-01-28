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

def CreateDataLoader(dataset,batch_size):
    loader = DataLoader(dataset,batch_size=batch_size,shuffle=False,num_workers=8,prefetch_factor=4,collate_fn=pad_collate_fn_3d)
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
    optimizer_compressor.zero_grad(set_to_none=True)
    optimizer_downstream.zero_grad(set_to_none=True)
    num_passes_since_update = 0
    running_loss = 0.
    running_downstream_loss = 0.
    running_KLD_loss = 0.
    running_recons_loss = 0.
    last_loss = 0.
        # Here, we use enumerate(training_loader) instead of
        # iter(training_loader) so that we can track the batch
        # index and do some intra-epoch reporting
    predicted_vals = []
    true_vals = []
    latent_vectors = []
    transformer_tokens = []
    for i, indexed_data in enumerate(training_loader):
        num_passes_since_update += 1
        step_total+=1
            # Zero your gradients for every batch!
        data = torch.abs(indexed_data[0]).unsqueeze(1).to(device)
        indices = indexed_data[1]
        pred_vals = prediction_values[indices]
        data = model.rotate_batch(data)
        data_sizes = mat_sizes[indexed_data[1]].to(device)
        key_padding_mask, padding_mask = get_padding_mask(data.shape,data_sizes,kernel_size)
        key_padding_mask = key_padding_mask.to(device)
        padding_mask = padding_mask.to(device)
            # Make predictions for this batch
        #Modifying the data to assist with learning#
        # Safe epsilon for FP32

        eps = 1e-12

        if take_log:
            
            data = torch.log(data.clamp(min=eps))

            # Safe normalization
            data_min = data.amin(dim=(1,2,3), keepdim=True)
            data = data - data_min

        data_max = data.amax(dim=(1,2,3), keepdim=True)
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
            if i % 200 == 0:
                latent_vectors.append(latent_vector.detach())
                transformer_tokens.append(transformer_output)
            # Compute the loss and its gradients - Here we compute loss based on unrotated sample as 
            # this will ideally yield a rotationally invariant latent space
            loss_out = model.loss_function(output, input, mu, log_var, pred_vals, predictions, padding_mask, key_padding_mask)
            predicted_vals.append(predictions.detach())
            true_vals.append(pred_vals.detach())
            # if step_total % 20 == 0:
            #     print(predictions[0:10])
            #     print(pred_vals[0:10])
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
                # Adding noise to gradients
                for p in model.pretrained.parameters():
                    if p.grad is not None:
                        p.grad.add_(torch.randn_like(p.grad) * 1e-5)
                num_passes_since_update = 0.
            # Adjust learning weights
            optimizer_compressor.step()
            optimizer_downstream.step()
            optimizer_compressor.zero_grad(set_to_none=True)
            optimizer_downstream.zero_grad(set_to_none=True)
            # Gather data and report
            running_loss += loss
            running_recons_loss += loss_out['Reconstruction_Loss']
            running_KLD_loss += loss_out['KLD']
            running_downstream_loss += loss_out['Downstream_Loss']
            if i % 1000 == 0 and i != 0:
                last_loss = running_loss.item() / 1000 # loss per batch
                last_loss_recons = running_recons_loss.item() / 1000 # loss per batch
                last_loss_KLD = running_KLD_loss.item() / 1000 # loss per batch
                last_loss_downstream = running_downstream_loss.item() / 1000 # loss per batch
                print('  batch {} loss: {}'.format(i + 1, last_loss))
                torch.save(predicted_vals,inference_path / "predicted_vals_train.pt")
                torch.save(true_vals,inference_path / "true_vals_train.pt")
                wandb.log({"KLD Loss":last_loss_KLD,"Downstream Loss":last_loss_downstream,"Reconstruction Loss":last_loss_recons,"Loss":last_loss,"LR_downstream":optimizer_downstream.param_groups[0]['lr'],
                           "LR_Compressor":optimizer_compressor.param_groups[0]['lr']})
                running_loss = 0.
                running_downstream_loss = 0.
                running_KLD_loss = 0.
                running_recons_loss = 0.
    scheduler_downstream.step()
    scheduler_compressor.step()
    torch.save(latent_vectors,"LatentVarsUnreg.pt")
    torch.save(transformer_tokens,"TransformerTokens.pt")
    return last_loss, step_total

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_path",
                        type=Path,
                        help="Path to the data folder with val_data and train_data inside.",
                        default=Path("/home/eb883/rds/rds-mphil-rkVIP0ZCj0k/ellis/annee/annee/data/Matrices_raw"))
    parser.add_argument("--model_path",
                        type=Path,
                        help="Location of the folder containing config.yaml and model.pt (if first run then model.pt will be created)",
                        default=Path("/home/eb883/rds/rds-mphil-rkVIP0ZCj0k/ellis/annee/annee/runs/ClaudeTrials/POSTSHUFFLE/RegularCLS"))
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

    check_path = model_path / "model_old.pt"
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
    def pad_collate_fn_3d(batch):
        """
        Pads a list of 3D tensors (C, H, W) or (T, H, W)
        to the maximum shape along each dimension in the batch.
        """
        # Determine max shape across batch
        indices = [data[1] for data in batch]
        tensors = [data[0] for data in batch]
        max_shape = [max(sizes) for sizes in zip(*[x[0].shape for x in batch])]

        pad_value = torch.min(tensors[0])
        Cmax, Hmax, Wmax = max_shape

        Cmax+= kernel_size-(Cmax % kernel_size)
        Hmax+= kernel_size-(Hmax % kernel_size)
        Wmax+= kernel_size-(Wmax % kernel_size)

        padded_batch = []
        for tensor in tensors:
            C, H, W = tensor.shape
            # pad format: (W_left, W_right, H_top, H_bottom, C_front, C_back)
            pad_sizes = (0, Wmax - W, 0, Hmax - H, 0, Cmax - C)
            padded = f.pad(tensor, pad_sizes, value=pad_value)
            padded_batch.append(padded)

        return torch.stack(padded_batch), indices

    #LOAD MODELS#
    trans_model = ANNEEForm(activation_function=torch.nn.Tanh(),latent_dim=latent_dim*num_pool_tokens,kld_weight=kld_weight,num_transformer_blocks=num_transformer_blocks,
    num_transformer_heads=num_transformer_heads,num_pool_tokens=num_pool_tokens,feed_forward_ratio=feed_forward_ratio,kernel_size=kernel_size,
    token_dimension=token_dimension,kernel_overlap = kernel_overlap, device=device,pool_method=pool_method,input_channels=input_channels,
    reconstruct=reconstruct).to(device)

    model = DownstreamPredictor(trans_model,
                 hidden_dims = hidden_dims,
                 num_of_downstream_heads = num_of_downstream_heads,
                 latent_dimension = latent_dim*num_pool_tokens,
                 kld_weight = kld_weight,
                 downstream_weight = downstream_weight,
                 pool_method = pool_method,
                 device = device).to(device)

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

    optimizer_compressor = torch.optim.AdamW([{"params" : model.pretrained.parameters(), "lr":lr_compressor}])
    optimizer_downstream = torch.optim.AdamW([{"params" : model.prediction_heads.parameters(), "lr":lr_downstream}])

    scheduler_compressor = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
    optimizer_compressor,
    T_0 = 10,        # initial cycle length
    T_mult = 2,     # double cycle length each restart
    eta_min = 0.1 * lr_compressor)

    scheduler_downstream = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
    optimizer_downstream,
    T_0 = 10,        # initial cycle length
    T_mult = 2,     # double cycle length each restart
    eta_min = 0.1 * lr_downstream)

    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    epoch_number = 0

    mat_sizes = torch.stack(torch.load(data_path / "matrix_sizes.pt"))

    wandb.login()
    wandb.init(project="ANNEE-Form", config={"learning_rate":[lr_downstream,lr_compressor],"epochs":EPOCHS}, name=name)

    step_total = 0

    for epoch in range(EPOCHS):
        #LOAD DATASETS#
        training_data_base = IndexedDataset(train_path,train_inds)
        validation_data_base = IndexedDataset(val_path,val_inds)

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
        print('EPOCH {}:'.format(epoch_number + 1), flush=True)

        # Make sure gradient tracking is on, and do a pass over the data
        model.train(True)
        avg_loss, step_total = train_one_epoch(epoch_number+1,step_total,accumulation)

        running_vloss = 0.0
        # Set the model to evaluation mode, disabling dropout and umath.sing population
        # statistics for batch normalization.
        model.eval()
        predicted_vals = []
        true_vals = []
        # Disable gradient computation and reduce memory consumption.
        with torch.no_grad():
            for i, vindexed_data in enumerate(validation_loader):
                vdata = torch.abs(vindexed_data[0]).unsqueeze(1)
                vindices = vindexed_data[1]
                vdata = vdata.to(device)
                vdata = model.rotate_batch(vdata)
                vdata_sizes = mat_sizes[vindexed_data[1]].to(device)
                vkey_padding_mask, vpadding_mask = get_padding_mask(vdata.shape,vdata_sizes,kernel_size)
                vkey_padding_mask = vkey_padding_mask.to(device)
                vpadding_mask = vpadding_mask.to(device)

                eps = 1e-12
                if take_log:
                    vdata = torch.log(vdata.clamp(min=eps))

                    # Safe normalization
                    data_min = vdata.amin(dim=(1,2,3), keepdim=True)
                    vdata = vdata - data_min

                data_max = vdata.amax(dim=(1,2,3), keepdim=True)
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
                    predicted_vals.append(vpredictions.detach())
                    true_vals.append(vpred_vals.detach())
                # Compute the loss and its gradients
                    vloss = model.loss_function(voutput, vinput, vmu, vlog_var, vpred_vals, vpredictions, vpadding_mask, vkey_padding_mask)

                    running_vloss += vloss['loss']
                # if i == 0:
                #     rinput = vinput[0]
                #     routput = voutput[0]
                #     accuracy = model.find_reconstruction_accuracy(rinput,routput)
                    #wandb.log({"Reconstruction Accuracy":accuracy})
        avg_vloss = running_vloss / (i + 1)
        # Log the running loss averaged per batch
        # for both training and validation
        wandb.log({"AVG Loss":avg_loss,"AVG Validation Loss":avg_vloss})

        # Track best performance, and save the model's state
        if avg_vloss < best_vloss:
            best_vloss = avg_vloss
            config['train']['best_loss'] = avg_vloss.item()
            torch.save(model.state_dict(), check_path)
            torch.save(predicted_vals,inference_path / "predicted_vals.pt")
            torch.save(true_vals,inference_path / "true_vals.pt")
            print(epoch_number, flush=True)
            print("SAVED", flush=True)
        config['train']['learning_rate_downstream'] = optimizer_downstream.param_groups[0]['lr']
        config['train']['learning_rate_compressor'] = optimizer_compressor.param_groups[0]['lr']
        with open("config.yaml","w") as outfile:
            yaml.dump(config,outfile)
        epoch_number += 1
    wandb.finish()

#EXECUTION COMMAND: python scripts/train.py --checkpoint_path /home/eb883/rds/rds-mphil-rkVIP0ZCj0k/ellis/annee/annee/runs/TransformerModels/ANNEE-Form12/model.pt --train_path /home/eb883/rds/rds-mphil-rkVIP0ZCj0k/ellis/annee/annee/runs/TransformerModels/ANNEE-Form12/config.yaml --validation_path /home/eb883/rds/rds-mphil-rkVIP0ZCj0k/ellis/annee/annee/data/Matrices_64/val_data --name "First Trial" --config /home/eb883/rds/rds-mphil-rkVIP0ZCj0k/ellis/annee/annee/runs/Downstream_CLS/config.yaml --model /home/eb883/rds/rds-mphil-rkVIP0ZCj0k/ellis/annee/annee/runs/Downstream_CLS/model.pt