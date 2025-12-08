import torch, csv, yaml, argparse
from torch.nn import functional as f
from pathlib import Path
from model import ANNEEForm, DownstreamPredictor
from utils import get_padding_mask
from dataset import IndexedDataset
from torch.utils.data import DataLoader

def generate_vectors(model, dataloader, max_i, out_string):
    latent_vectors = []
    latent_inds = []
    for i, indexed_data in enumerate(dataloader):
        with torch.no_grad():
            data = indexed_data[0].to(device)
            _, H, W, D = data.shape
            # if H > 128 or W > 128 or D > 128:
            #     continue

            data_sizes = mat_sizes[indexed_data[1]].to(device)
            key_padding_mask, padding_mask = get_padding_mask(data.shape,data_sizes,kernel_size)
            key_padding_mask = key_padding_mask.to(device)
            padding_mask = padding_mask.to(device)
                # Make predictions for this batch
            #Modifying the data to assist with learning#
            with torch.autocast(device_type="cuda",dtype=torch.bfloat16):
                data = torch.abs(data)
                data = torch.log(torch.abs(data))
                data = data+torch.abs(torch.min(data))
                data = data/(torch.max(torch.abs(data))) 
                output, input, mu, log_var, latent_vector = model(data,key_padding_mask,False,False)
                for mu_ind, latent_cand in enumerate(mu):
                    latent_vectors.append(latent_cand[~key_padding_mask[mu_ind]].detach().cpu())
                for index in indexed_data[1]:
                    latent_inds.append(index)
            if i % 200 == 0:
                print("Tensors Processed: "+str(i*16),flush=True)
                save_string = out_string+"_vectors"+str(int(i/200))+".pt"
                torch.save(latent_vectors,out_path / save_string)
                save_string = out_string+"_inds"+str(int(i/200))+".pt"
                torch.save(latent_inds,out_path / save_string)
                latent_vectors = []
                latent_inds = []
            if i == max_i:
                break
            del data
            del output
            del input
    return latent_vectors, latent_inds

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
    parser.add_argument("--out_path",
                        type=Path,
                        help="Location to save all inference tensors to, will create a new folder if one does not already exist.",
                        default=Path("/home/eb883/rds/rds-mphil-rkVIP0ZCj0k/ellis/annee/annee/runs/TransformerModels/ANNEE-FormKernel12/latent_vectors"))      
    args: argparse.Namespace = parser.parse_args()
    data_path = args.data_path
    model_path = args.model_path
    out_path = args.out_path

    config_path = model_path / "config.yaml"
    val_path = data_path / "val_data"
    val_inds = data_path / "val_inds"
    train_path = data_path / "train_data"
    train_inds = data_path / "train_inds"

    check_path = model_path / "model.pt"

    #LOAD HYPERPARAMS#
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    config = yaml.safe_load(open(config_path))
    lr = config['train']['learning_rate']
    EPOCHS = config['train']['epochs']
    gamma = config['train']['gamma']
    kld_weight = float(config['train']['kld_weight'])
    warmup_time = float(config['train']['warmup_time'])
    batch_size = config['train']['batch_size']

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
    batch_size = 16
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
    validation_data = IndexedDataset(val_path,val_inds)
    validation_loader =  DataLoader(validation_data,batch_size=batch_size,shuffle=False,num_workers=4,prefetch_factor=6,collate_fn=pad_collate_fn_3d)
    train_data = IndexedDataset(train_path,train_inds)
    train_loader =  DataLoader(train_data,batch_size=batch_size,shuffle=False,num_workers=4,prefetch_factor=6,collate_fn=pad_collate_fn_3d)
    #LOAD MODELS#
    model = ANNEEForm(latent_dim=latent_dim,kld_weight=kld_weight,num_transformer_blocks=num_transformer_blocks,
    num_transformer_heads=num_transformer_heads,feed_forward_ratio=feed_forward_ratio,kernel_size=kernel_size,token_dimension=token_dimension,
    kernel_overlap = kernel_overlap, device=device,pool_method="SUM").to(device)

    if check_path.exists():
        model.load_state_dict(torch.load(check_path, weights_only=True))
        print("Loaded model from checkpoint (FORMER)")
    else:
        print("No existing checkpoint found, loaded new model")

    mat_sizes = torch.stack(torch.load("/home/eb883/rds/rds-mphil-rkVIP0ZCj0k/ellis/annee/annee/data/Matrices_64/matrix_sizes.pt"))

    model.eval()
    
    out_path.mkdir(parents=False, exist_ok=True)
    generate_vectors(model, train_loader, 2000, "train")
    generate_vectors(model, validation_loader, 500, "validation")