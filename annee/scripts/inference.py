import torch, csv, yaml, argparse
from pathlib import Path
from model import ANNEEForm, DownstreamPredictor
from utils import get_padding_mask
from dataset import IndexedDataset
from torch.utils.data import DataLoader
from torch.nn import functional as f
from ignite.metrics import SSIM
from ignite.metrics import PSNR
from ignite.engine import *

def get_inf_values(model, dataloader):
    reconstruction_losses = []
    downstream_prediction_losses = []
    ssims = []
    psnrs = []
    true_values = []
    predicted_values = []
    for i, indexed_data in enumerate(validation_loader):
        with torch.no_grad():
            data = indexed_data[0].to(device)
            _, H, W, D = data.shape
            # print(data.shape)
            # print("torch.cuda.memory_reserved: %fGB"%(torch.cuda.memory_reserved(0)/1024/1024/1024))
            # if H > 128 or W > 128 or D > 128:
            #     continue
            indices = indexed_data[1]
            pred_vals = prediction_values[indices]

            data_sizes = mat_sizes[indexed_data[1]].to(device)
            key_padding_mask, padding_mask = get_padding_mask(data.shape,data_sizes,kernel_size)
            key_padding_mask = key_padding_mask.to(device)
            padding_mask = padding_mask.to(device)
                # Make predictions for this batch
            #Modifying the data to assist with learning#
            with torch.autocast(device_type="cuda",dtype=torch.bfloat16):
                data = torch.abs(data)
                data = torch.log(data)
                data = data+torch.abs(torch.min(data))
                data = data/(torch.max(torch.abs(data))) 
                output, input, mu, log_var, predictions = model_downstream(data,key_padding_mask)
                loss_out = model_downstream.loss_function(output, input, mu, log_var, pred_vals, predictions, padding_mask, key_padding_mask)
                reconstruction_losses.append(loss_out['Reconstruction_Loss'].detach().item())
                downstream_prediction_losses.append(loss_out['Downstream_Loss'].detach().item())
            state = default_evaluator.run([[output,input.to(torch.bfloat16)]])
            ssims.append(state.metrics['ssim'])
            psnrs.append(state.metrics['psnr'])
            true_values.append(pred_vals.detach())
            predicted_values.append(predictions.detach())

            if i % 100 == 0:
                print("Tensors Processed: "+str(i),flush=True)

            if i == 4000:
                break

            del data
            del output
            del input

    return reconstruction_losses, downstream_prediction_losses, ssims, psnrs, true_values, predicted_values

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_path",
                        type=Path,
                        help="Path to the data folder with val_data, val_inds, train_data and train_inds inside.",
                        default=Path("/home/eb883/rds/rds-mphil-rkVIP0ZCj0k/ellis/annee/annee/data/Matrices_raw"))
    parser.add_argument("--model_path",
                        type=Path,
                        help="Location of the folder containing config.yaml and model.pt from the pretrained ANNEE-Former",
                        default=Path("/home/eb883/rds/rds-mphil-rkVIP0ZCj0k/ellis/annee/annee/runs/TransformerModels/ANNEE-FormKernel12"))
    parser.add_argument("--downstream_path",
                        type=Path,
                        help="Location of the folder containing config.yaml and model.pt from the new downstream model (if the first run then model.pt will be created in the folder)",
                        default=Path("/home/eb883/rds/rds-mphil-rkVIP0ZCj0k/ellis/annee/annee/runs/Kernel_12_SUM"))
    parser.add_argument("--values_path",
                        type=Path,
                        help="Location of the values that are to be predicted by the model. The values should be provided using the same indexing as the val_inds and train_inds",
                        default=Path("/home/eb883/rds/rds-mphil-rkVIP0ZCj0k/ellis/annee/annee/data/qm9_molnet/gdb9.sdf.csv"))
    parser.add_argument("--out_path",
                        type=Path,
                        help="Location to save all inference tensors to, will create a new folder if one does not already exist.",
                        default=Path("/home/eb883/rds/rds-mphil-rkVIP0ZCj0k/ellis/annee/annee/runs/Downstream_CLS_full/inference"))      
    args: argparse.Namespace = parser.parse_args()
    data_path = args.data_path
    model_path = args.model_path
    downstream_path = args.downstream_path
    values_path = args.values_path
    out_path = args.out_path

    config_path = model_path / "config.yaml"
    config_downstream = downstream_path / "config.yaml"
    val_path = data_path / "val_data"
    val_inds = data_path / "val_inds"

    check_path = model_path / "model.pt"
    model_downstream_path = downstream_path / "model.pt"

    #LOAD HYPERPARAMS#
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    config = yaml.safe_load(open(config_path))
    config_downstream = yaml.safe_load(open(config_downstream))
    lr = config_downstream['train']['learning_rate']
    EPOCHS = config_downstream['train']['epochs']
    gamma = config_downstream['train']['gamma']
    batch_size = config_downstream['train']['batch_size']
    kld_weight = float(config_downstream['train']['kld_weight'])
    warmup_time = float(config_downstream['train']['warmup_time'])
    downstream_weight = config_downstream['train']['downstream_weight']

    hidden_dims = config_downstream['model']['hidden_dims']
    num_of_downstream_heads = config_downstream['model']['num_of_downstream_heads']
    pool_method = config_downstream['model']['pool_method']

    token_dimension = config['model']['token_dimension']
    num_transformer_blocks = config['model']['num_transformer_blocks']
    num_transformer_heads = config['model']['num_transformer_heads']
    feed_forward_ratio = config['model']['feed_forward_ratio']
    max_input_size = config['model']['max_input_size']
    kernel_size = config['model']['kernel_size']
    kernel_overlap = config['model']['kernel_overlap']
    latent_dim = config['model']['latent_dim']
    pool_method = config['model']['pool_method']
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

    #LOAD DATASETS#
    batch_size = 1
    validation_data = IndexedDataset(val_path,val_inds)
    validation_loader =  DataLoader(validation_data,batch_size=batch_size,shuffle=False,num_workers=4,prefetch_factor=6,collate_fn=pad_collate_fn_3d)
    #LOAD MODELS#
    model = ANNEEForm(latent_dim=latent_dim,kld_weight=kld_weight,num_transformer_blocks=num_transformer_blocks,
    num_transformer_heads=num_transformer_heads,feed_forward_ratio=feed_forward_ratio,kernel_size=kernel_size,token_dimension=token_dimension,
    kernel_overlap = kernel_overlap, device=device,pool_method=pool_method).to(device)

    model_downstream = DownstreamPredictor(model,
                 hidden_dims = hidden_dims,
                 num_of_downstream_heads = num_of_downstream_heads,
                 latent_dimension = latent_dim,
                 kld_weight = kld_weight,
                 downstream_weight = downstream_weight,
                 device=device).to(device)
    if check_path.exists():
        model.load_state_dict(torch.load(check_path, weights_only=True))
        print("Loaded model from checkpoint (FORMER)")
    else:
        print("No existing checkpoint found, loaded new model")

    if model_downstream_path.exists():
        model_downstream.load_state_dict(torch.load(model_downstream_path, weights_only=True))
        print("Loaded model from checkpoint")
    else:
        print("No existing checkpoint found, loaded new model")

    dataset_values = torch.zeros(0,num_of_downstream_heads)

    with open(values_path, "r") as file:
        reader = csv.reader(file)
        for i,line in enumerate(reader):
            if i == 0:
                continue
            line = torch.tensor([float(value) for j, value in enumerate(line) if j > 3 and j <= 3+num_of_downstream_heads]).unsqueeze(0)
            dataset_values = torch.cat((dataset_values,torch.tensor(line)))
    values = []
    for i in range(12):
        val_set = torch.tensor([value[i] for value in dataset_values])
        val_set = val_set-torch.min(val_set)
        values.append(val_set/torch.max(val_set))
    
    prediction_values = []
    for i in range(values[0].shape[0]):
        prediction_values.append(torch.tensor([value[i] for value in values]))

    prediction_values = torch.cat(prediction_values,dim=0).to(device)
    prediction_values = prediction_values.view(-1,12)

    model_downstream.eval()

    mat_sizes = torch.stack(torch.load("/home/eb883/rds/rds-mphil-rkVIP0ZCj0k/ellis/annee/annee/data/Matrices_64/matrix_sizes.pt"))

    SSIM = SSIM(data_range=1,ndims=3)
    PSNR = PSNR(data_range=1)
    
    def eval_step(engine, batch):
        return batch

    default_evaluator = Engine(eval_step)

    SSIM.attach(default_evaluator, "ssim")
    PSNR.attach(default_evaluator, "psnr")

    reconstruction_losses, downstream_prediction_losses, ssims, psnrs, true_values, predicted_values = get_inf_values(model_downstream, validation_loader)

    out_path.mkdir(parents=False, exist_ok=True)
    torch.save(reconstruction_losses,out_path / "recons_loss.pt")
    torch.save(downstream_prediction_losses,out_path / "downstream_loss.pt")
    torch.save(ssims,out_path / "ssim.pt")
    torch.save(psnrs,out_path / "psnr.pt")
    torch.save(true_values,out_path / "true_vals.pt")
    torch.save(predicted_values,out_path / "predicted_vals.pt")