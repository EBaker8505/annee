import torch
from torch.nn import functional as f
import math
import random
def show_single_density(input_mat,out_string):
    H, W, D = input_mat.shape
    input_mat = (torch.log(input_mat.clamp(min=1e-15)))
    input_mat = input_mat+torch.abs(torch.min(input_mat))
    input_mat = input_mat/torch.max(input_mat)
    size = torch.sum(torch.abs(input_mat))
    plot_mat = (input_mat)/size.item()
    plot_mat = plot_mat.cpu().detach().numpy()
    largest = np.max(plot_mat)
    plot_dims = [0.85*largest,0.7*largest,0.55*largest]
    fig = plt.figure(figsize=(40,40))
    ax = fig.add_subplot(121,projection='3d')
    verts, faces,_,_ = measure.marching_cubes(plot_mat, plot_dims[2])
    ax.plot_trisurf(verts[:,0],verts[:,1],faces,verts[:,2],lw=1,alpha = 0.1, color="paleturquoise")
    verts, faces,_,_ = measure.marching_cubes(plot_mat, plot_dims[1])
    ax.plot_trisurf(verts[:,0],verts[:,1],faces,verts[:,2],lw=1,alpha = 0.3, color="mediumslateblue")
    verts, faces,_,_ = measure.marching_cubes(plot_mat, plot_dims[0])
    ax.plot_trisurf(verts[:,0],verts[:,1],faces,verts[:,2],lw=1,alpha = 1, color="blueviolet")
    plt.axis('off')
    plt.savefig(out_string+"3D.png",bbox_inches="tight")
    fig = plt.figure(figsize=(40,40))
    projected_density = project_density(plot_mat)
    fig, ax = plot_density_projections(projected_density,None,[H,W,D])

    plt.savefig(out_string+"2D.png")

def visualise(input_mat,model,out_string,pool_model = True,key_padding_mask = None):
    Path("figs").mkdir(parents=False, exist_ok=True)
    Path("figs/"+out_string).mkdir(parents=False, exist_ok=True)
    input_mat_dims = list(input_mat.shape)
    if take_log:
        print(torch.max(input_mat))
        print(torch.min(input_mat))
        input_mat = (torch.log(input_mat.clamp(min=1e-15)))
        shift = torch.abs(torch.min(input_mat))
        input_mat = input_mat+shift
    input_mat = input_mat / torch.max(input_mat)
    if input_channels == 2:
        k = 70.0  # sharpness
        mask = torch.sigmoid(k * (input_mat - 0.9*torch.max(input_mat)))
        ed = input_mat * (1 - mask)
        ed += mask * torch.max(ed)
        cusps = input_mat * mask
        input_mat = torch.cat((ed,cusps),dim=1)
    ##MODEL PROCESSING, GENERATES RECONSTRUCTION##
    #input_mat = chunk_tensor(input_mat,chunk_size,1)
    if pool_model:
        input_mat = model.rotate_batch(input_mat)
        output, input, mu, log_var, latent_vector = model.pretrained(input_mat,key_padding_mask,False,False)
    else:
        output, input, mu, log_var, latent_vector = model(input_mat,key_padding_mask,False,False,False)
    print("Reconstruction MAE: ", f.l1_loss(output,input).item())
    print("Reconstruction MSE: ", f.mse_loss(output,input).item())
    size = torch.sum(torch.abs(input))
    plot_mat = (input[0][0])/size.item()
    plot_mat = plot_mat.cpu().detach().numpy()
    #output = unchunk_tensor(output,chunk_size,1,input_mat_dims)
    pool_dim = int((1/32)*max(list(output.size())))*2+1
    print("Pool dims: ", pool_dim)
    output = avg_pool(output,pool_dim)
    #output = avg_pool(output,pool_dim-2)
    size = torch.sum(torch.abs(output[0]))
    output = (output)/size.item()
    H, W, D = output[0][0].shape
    model_mat = output[0][0].cpu().detach().numpy()

    #PLOTS 3D RECONSTRUCTION#
    largest = np.max(model_mat)
    plot_dims = [0.95*largest,0.9*largest,0.85*largest,0.75*largest]
    fig = plt.figure(figsize=(H,W))
    ax = fig.add_subplot(122,projection='3d')
    verts, faces,_,_ = measure.marching_cubes(model_mat, plot_dims[3])
    ax.plot_trisurf(verts[:,0],verts[:,1],faces,verts[:,2],lw=1,alpha = 0.1, color="paleturquoise")
    verts, faces,_,_ = measure.marching_cubes(model_mat, plot_dims[2])
    ax.plot_trisurf(verts[:,0],verts[:,1],faces,verts[:,2],lw=1,alpha = 0.3, color="mediumslateblue")
    verts, faces,_,_ = measure.marching_cubes(model_mat, plot_dims[1])
    ax.plot_trisurf(verts[:,0],verts[:,1],faces,verts[:,2],lw=1,alpha = 0.6, color="blueviolet")
    verts, faces,_,_ = measure.marching_cubes(model_mat, plot_dims[0])
    ax.plot_trisurf(verts[:,0],verts[:,1],faces,verts[:,2],lw=1,alpha = 1, color="red")
    print("Reconstruction Error (%): ",np.sum(np.abs(np.subtract(plot_mat,model_mat)))*100)
    plt.axis('off')
    largest = np.max(plot_mat)
    plot_dims = [0.95*largest,0.9*largest,0.85*largest,0.75*largest]
    ax = fig.add_subplot(121,projection='3d')
    verts, faces,_,_ = measure.marching_cubes(plot_mat, plot_dims[3])
    ax.plot_trisurf(verts[:,0],verts[:,1],faces,verts[:,2],lw=1,alpha = 0.1, color="paleturquoise")
    verts, faces,_,_ = measure.marching_cubes(plot_mat, plot_dims[2])
    ax.plot_trisurf(verts[:,0],verts[:,1],faces,verts[:,2],lw=1,alpha = 0.3, color="mediumslateblue")
    verts, faces,_,_ = measure.marching_cubes(plot_mat, plot_dims[1])
    ax.plot_trisurf(verts[:,0],verts[:,1],faces,verts[:,2],lw=1,alpha = 0.6, color="blueviolet")
    verts, faces,_,_ = measure.marching_cubes(plot_mat, plot_dims[0])
    ax.plot_trisurf(verts[:,0],verts[:,1],faces,verts[:,2],lw=1,alpha = 1, color="red")
    plt.axis('off')
    plt.savefig("figs/"+out_string+"/3D.png",bbox_inches='tight')

    plt.rcParams.update({'font.size': 15})
    ##PLOTS LINE REPRESENTATION##
    fig = plt.figure(figsize=(40,10))
    ax = fig.add_subplot(111)
    total_size = H*W*D
    slice_start = int(total_size/3)
    length = 1000
    line_mat = torch.from_numpy(plot_mat).view(total_size)[slice_start:slice_start+length]
    line_model_mat = torch.from_numpy(model_mat).view(total_size)[slice_start:slice_start+length]
    boundary = line_mat*0.05
    xs = torch.linspace(0,total_size,total_size)[slice_start:slice_start+length]
    ax.plot(xs,line_mat,linewidth=2,label="Original")
    ax.plot(xs,line_model_mat,linewidth=2,label="Prediction")
    ax.plot(xs,np.abs(line_mat-line_model_mat),linewidth=2,label="Error")
    ax.legend()
    fig.suptitle("Flattened Electron Density Comparison")
    ax.set_xlabel("Voxel Index")
    ax.set_ylabel("Pre Workup Electron Density")
    plt.savefig("figs/"+out_string+"/line.png")

    #PLOTS 2D REPRESENTATION USING PROJECT_DENSITY#
    fig = plt.figure(figsize=(40,40))
    projected_density = project_density(plot_mat)
    fig, ax = plot_density_projections(projected_density,None,[H,W,D])

    plt.savefig("figs/"+out_string+"/2DOriginal.png")
    projected_density = project_density(model_mat)
    fig, ax = plot_density_projections(projected_density,None,[H,W,D])

    plt.savefig("figs/"+out_string+"/2DReconstruction.png")
    projected_density = project_density(torch.abs(torch.tensor(model_mat-plot_mat)).numpy())
    fig, ax = plot_density_projections(projected_density,None,[H,W,D])

    plt.savefig("figs/"+out_string+"/2DDifference.png")

    plt.close()

def compare_inf_values(input_list,model,true_values, index_list):
    predictions = []
    true_values = true_values[index_list].squeeze(1)
    for mat in input_list:
        predictions.append(model.prediction_heads(model.encode(mat.unsqueeze(0))).squeeze(1).detach().numpy())
    fig = plt.figure()
    ax = fig.add_subplot(111)
    ax.scatter(predictions,true_values)
    ax.set_xlabel("Prediction")
    ax.set_ylabel("Truth")
    plt.savefig("Predictions.png")

def project_density(rho, proj_method="max"):
    """
    Project the density on every plane of a possibly cuboidal cell.

    Parameters
    ----------
    rho : np.ndarray
        3D density array of shape (nx, ny, nz).
    proj_method : str, optional
        Projection method, either 'max' or 'mean'.

    Returns
    -------
    projected_density : list of np.ndarray
        List of 2D arrays corresponding to projections onto
        the yz, xz, and xy planes, respectively.
    """
    proj_func = {
        "mean": lambda x, axis: np.mean(x, axis=axis),
        "max": lambda x, axis: np.max(x, axis=axis),
    }

    if proj_method not in proj_func:
        raise ValueError(f"Invalid proj_method '{proj_method}'. Use 'mean' or 'max'.")

    # Use a list instead of a fixed-shape array, since projections differ in size
    projected_density = []

    # Project along each axis of the original rho (not the transposed version)
    # and ensure the orientation matches (x, y, z) axes.
    projected_density.append(proj_func[proj_method](rho, axis=0))  # → yz-plane
    projected_density.append(proj_func[proj_method](rho, axis=1))  # → xz-plane
    projected_density.append(proj_func[proj_method](rho, axis=2))  # → xy-plane

    return projected_density

def plot_density_projections(projected_density, atom_positions, cell_lengths, ax=None, **kwargs):
    """
    Plot the projections of the density on every plane of a possibly cuboidal cell.
    """
    axis_labels = np.array(["x", "y", "z"])
    vmax = max(np.max(p) for p in projected_density)
    vmin = min(np.min(p) for p in projected_density)
    slices = [[1, 2], [0, 2], [0, 1]]  # coordinate pairs for yz, xz, xy

    cell_lengths = np.asarray(cell_lengths)
    if cell_lengths.shape != (3,):
        raise ValueError("cell_lengths must be [ax, ay, az].")

    extents = [
        [0, cell_lengths[1], 0, cell_lengths[2]],  # yz-plane
        [0, cell_lengths[0], 0, cell_lengths[2]],  # xz-plane
        [0, cell_lengths[0], 0, cell_lengths[1]],  # xy-plane
    ]

    if ax is None:
        fig, ax = plt.subplots(1, 3, figsize=(15, 5))
    else:
        fig = ax.flatten()[0].get_figure()

    for i in range(3):
        im = ax[i].imshow(
            projected_density[i].T,  # transpose for correct orientation
            origin="lower",
            vmin=vmin,
            vmax=vmax,
            extent=extents[i],
            **kwargs,
        )
        fig.colorbar(im, ax=ax[i])
        if atom_positions is not None:
            ax[i].scatter(
                atom_positions[:, slices[i][0]],
                atom_positions[:, slices[i][1]],
                color="red",
                marker="x",
            )
        ax[i].set_xlabel(axis_labels[slices[i][0]])
        ax[i].set_ylabel(axis_labels[slices[i][1]])
    return fig, ax

def save_reconstructed_density(input_mat,model,shift):
    torch.save(input_mat,"QM9Density.pt")
    input_mat = torch.log(input_mat).unsqueeze(0)
    input_mat = input_mat+shift
    mult = torch.max(input_mat)
    # mult = 1
    input_mat = input_mat.unsqueeze(1)/mult
    mu, log_var = model.encode(input_mat)
    z = model.reparameterize(mu, log_var)
    output = model.decode(z)
    smooth_output = model.smooth(output)
    output = smooth_output[0][0]*mult
    output = output-shift
    output = torch.pow(2.71828,output)
    torch.save(output,"ReconstructedDensity.pt")

def generate_random_molecules(model):
    fig = plt.figure(figsize=(60,60))
    axs = [(331),(332),(333),(334),(335),(336),(337),(338),(339)]
    for ax_num in axs:
        X = random.randrange(3,9)
        Y = random.randrange(3,9)
        Z = random.randrange(3,9)
        ax = fig.add_subplot(ax_num,projection="3d")
        print("Pass",flush=True)
        z = torch.randn(1,X*Y*Z,model.latent_dim) * 10
        z = model.decoder_input(z)
        z = z.view(1,X,Y,Z,-1)
        pos_enc = Summer(PositionalEncodingPermute3D(z.shape[1]))
        z = pos_enc(z)
        z = z.view(1,X*Y*Z,-1)
        z = model.transformer_blocks_out(z, None)
        output = model.patch_decode(z,[X,Y,Z])
        output = avg_pool(output,3)
        output = avg_pool(output,3)[0][0]
        output = (output/torch.sum(output)).detach().numpy()
        largest = np.max(output)
        plot_dims = [0.75*largest,0.60*largest,0.45*largest]
        verts, faces,_,_ = measure.marching_cubes(output, plot_dims[2])
        ax.plot_trisurf(verts[:,0],verts[:,1],faces,verts[:,2],lw=1,alpha = 0.1, color="paleturquoise")
        verts, faces,_,_ = measure.marching_cubes(output, plot_dims[1])
        ax.plot_trisurf(verts[:,0],verts[:,1],faces,verts[:,2],lw=1,alpha = 0.3, color="mediumslateblue")
        verts, faces,_,_ = measure.marching_cubes(output, plot_dims[0])
        ax.plot_trisurf(verts[:,0],verts[:,1],faces,verts[:,2],lw=1,alpha = 1, color="blueviolet")
        plt.axis("off")
        plt.subplots_adjust(wspace=0, hspace=0)
    plt.savefig("GeneratedMolecules.png",bbox_inches='tight')

def preprocess_single_mat(mat,index):
    pad_dims = [0,0,0,0,0,0]
    dims = torch.tensor(mat.size())
    max_dim = torch.max(dims).item()
    mat = torch.abs(mat)
    value = torch.min(mat)/2
    for i, dim in enumerate(dims):
        if dim < max_dim:
            pad_dims[2*i] = math.ceil((max_dim-dim)/2)
            pad_dims[2*i+1] = math.floor((max_dim-dim)/2)
            pad_dims.reverse()
    mat = f.pad(mat, tuple(pad_dims), mode='constant', value=value.item()).float()
    mat.unsqueeze_(0)
    mat.unsqueeze_(0)
    mat = f.interpolate(mat, (64,64,64), mode="trilinear")[0][0].float()
    axis = torch.load("/home/eb883/rds/rds-mphil-rkVIP0ZCj0k/ellis/Matrices_64/princ_axes.pt")[index]
    theta = torch.acos(torch.dot(axis,torch.tensor([1,0,0],dtype=torch.float32)))
    psi = torch.acos(torch.dot(axis,torch.tensor([0,1,0],dtype=torch.float32)))
    phi = torch.acos(torch.dot(axis,torch.tensor([0,0,1],dtype=torch.float32)))
    # mat = rotate_batch(mat.unsqueeze(0),theta,psi,phi,1,"cpu").squeeze(0).to("cpu")
    return mat

def voxel_to_pointcloud(voxel_grid):
    """
    Convert a 3D voxel grid (binary or occupancy values) into a point cloud.
    The coordintae of each voxel above half of the maximum is returned.
    """
    points = torch.argwhere(voxel_grid > torch.median(voxel_grid))  # get indices of filled voxels
    return points.astype(torch.float32)

def align_pytorch3d(src, tgt, iterations=100, lr=1e-2):
    # src, tgt: (N, 3) point clouds as torch tensors
    src = src.clone().requires_grad_(True)
    R = torch.eye(3, requires_grad=True)
    t = torch.zeros(3, requires_grad=True)

    optimizer = torch.optim.Adam([R, t], lr=lr)
    for i in range(iterations):
        transformed = (src @ R.T) + t
        loss, _ = chamfer_distance(transformed.unsqueeze(0), tgt.unsqueeze(0))
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return R.detach(), t.detach()

def chunk_tensor(input, chunk_size, batch_size):
    """
    Split a batched 5D tensor (B, D, H, W) into equal 3D chunks.

    Returns:
        chunks: (B * nD * nH * nW, chunk_size, chunk_size, chunk_size)
    """
    B, D, H, W = input.shape
    assert D % chunk_size == H % chunk_size == W % chunk_size == 0, \
        "Spatial dims must divide evenly by chunk_size"

    nD, nH, nW = D // chunk_size, H // chunk_size, W // chunk_size

    # Reshape into blocks
    x_blocks = input.reshape(
        B,
        nD, chunk_size,
        nH, chunk_size,
        nW, chunk_size
    )

    # Permute to group all chunks
    # Order: (B, nD, nH, nW, C, chunk_size, chunk_size, chunk_size)
    x_blocks = x_blocks.permute(0, 1, 3, 5, 2, 4, 6)

    # Merge the batch and chunk indices
    chunks = x_blocks.reshape(-1, chunk_size, chunk_size, chunk_size)

    return chunks

def unchunk_tensor(chunks, chunk_size, batch_size, mat_dims):
    """
    Merge 3D chunks back into the original 5D tensor (B, C, D, H, W).
    """
    D, H, W = mat_dims
    nD, nH, nW = D // chunk_size, H // chunk_size, W // chunk_size

    # Reshape back into grid
    x_blocks = chunks.reshape(batch_size, nD, nH, nW, chunk_size, chunk_size, chunk_size)

    # Undo permutation
    x_blocks = x_blocks.permute(0, 1, 4, 2, 5, 3, 6)

    # Recombine into full tensor
    x = x_blocks.reshape(batch_size, D, H, W)
    return x

def avg_pool(input_mat,kernel_size):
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

def read_cube(cube_path):
    with open(cube_path, "r") as cube:
        dims = []
        unit_dims = []
        atoms = []
        density = []
        for i, line in enumerate(cube):

            words = line.split(" ")
            words[-1] = words[-1].split("\n")[0]
            words = [value for value in words if value != ""]
            if i < 6:
                if i < 2:
                    continue
                if i == 2:
                    n_atoms = int(words[0])
                    origin = words[1:3]*-1
                else:
                    dims.append(int(words[0]))
                    unit_dims.append(float(words[(i-2)]))
            elif i < 6 + n_atoms:
                atoms.append([float(value) for i, value in enumerate(words) if i > 0])
            else:
                for word in words:
                    density.append(float(word))
    density = torch.abs(torch.tensor(density))
    density += torch.min(density[density.nonzero()])
    density = density.view(dims[0],dims[1],dims[2])
    return dims, unit_dims, atoms, density

def get_padding_mask(batch_shape, data_shapes, kernel_size, utils_mode = False):
    B, C, H, W, D = batch_shape
    if B == 1 and utils_mode:
        H += -H % kernel_size
        W += -W % kernel_size
        D += -D % kernel_size
        key_mask_shape = (H // kernel_size)*(W // kernel_size)*(D // kernel_size)
        key_padding_mask = torch.zeros((1,key_mask_shape),dtype=torch.bool)
        key_padding_mask[0][:] = False
        return key_padding_mask, ""
    else:
        key_masks = []
        masks = []
        max_H = int(H/kernel_size)
        max_W = int(W/kernel_size)
        max_D = int(D/kernel_size)
        for shape in data_shapes:
            valid_mask = torch.zeros((max_H,max_W,max_D),dtype=torch.bool)
            amount_H = max_H-int((H-shape[0])/kernel_size)
            amount_W = max_W-int((W-shape[1])/kernel_size)
            amount_D = max_D-int((D-shape[2])/kernel_size)
            valid_mask[amount_H:,:,:] = True
            valid_mask[:,amount_D:,:] = True
            valid_mask[:,:,amount_W:] = True
            valid_mask[:amount_H,:amount_D,:amount_W] = False
            key_masks.append(valid_mask.flatten())

            valid_full_mask = torch.zeros((H, W, D), dtype = torch.bool)
            valid_full_mask[:shape[0],:shape[1],:shape[2]] = False
            valid_full_mask[shape[0]:,:] = True
            valid_full_mask[:,shape[1]:,:] = True
            valid_full_mask[:,:,shape[2]:] = True
            masks.append(valid_full_mask)
        key_padding_mask = torch.stack(key_masks, dim=0)
        padding_mask = torch.stack(masks, dim=0)
    return key_padding_mask, padding_mask

def remove_low_density(density,threshold):
    maximum = torch.max(density)
    cutoff = maximum*threshold
    density = density * (density > cutoff)
    return density

def remove_high_density(density,threshold):
    maximum = torch.max(density)
    cutoff = maximum*threshold
    density = density * (density < cutoff)
    density += (torch.zeros(density.shape)+cutoff) * (density > cutoff)
    return density

    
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
    return f.pad(rot_mat,(0,1,0,0)).unsqueeze(0).repeat(batch_size,1,1)

def rotate_batch(self, batch,theta,phi,psi,batch_size,device):
    rot_mat = self.get_rot_mat(theta,phi,psi,batch_size,device)
    norm_grid = f.affine_grid(rot_mat,batch.unsqueeze(1).size(),align_corners=False)
    rotated_mat = f.grid_sample(batch.unsqueeze(1),norm_grid,mode='bilinear',align_corners=False,padding_mode="border")
    return rotated_mat.squeeze(1)


if __name__ == "__main__":
    from matplotlib import pyplot as plt
    import numpy as np
    import scipy.stats as stats
    import torch
    import matplotlib.tri as mtri
    from matplotlib import cm
    import math
    from scipy.stats import special_ortho_group as SO
    from scipy.ndimage import rotate
    import random
    import yaml
    import argparse
    from pathlib import Path
    from model import ANNEEForm, DownstreamPredictor
    import pickle
    from skimage import measure
    from torch.optim.lr_scheduler import ExponentialLR
    from dataset import IndexedDataset
    import bisect
    from torch import nn
    from torch.utils.data import DataLoader
    from positional_encodings.torch_encodings import PositionalEncodingPermute3D, Summer
    import csv

    #CONFIGURING MODEL PARAMETERS#
    pool_method = "CLS"

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    config = yaml.safe_load(open("config.yaml"))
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
    take_log = config['train']['take_log']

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

    # show_single_density(h, "fig_cube")
    # dataset = IndexedDataset(Path("/home/eb883/rds/rds-nov2025-LhjZoPz1e9s/hilbert/ellis/tensors10/train_data"),Path("/home/eb883/rds/rds-nov2025-LhjZoPz1e9s/hilbert/ellis/tensors10/train_inds"))
    # validation_loader = DataLoader(dataset,batch_size=1,shuffle=False,num_workers=1,prefetch_factor=1,collate_fn=pad_collate_fn_3d,pin_memory=True,persistent_workers=True)
    model = ANNEEForm(input_channels=input_channels,latent_dim=latent_dim,num_transformer_blocks=num_transformer_blocks,kernel_overlap=kernel_overlap,
    num_transformer_heads=num_transformer_heads,feed_forward_ratio=feed_forward_ratio,kernel_size=kernel_size,token_dimension=token_dimension,pool_method=pool_method,device=device).to(device)

    model = DownstreamPredictor(model,hidden_dims=hidden_dims,num_of_downstream_heads=num_of_downstream_heads,latent_dimension=latent_dim)

    model.load_state_dict(torch.load("model.pt",weights_only=True,map_location=device),strict=False)

    model.eval()

    # # names = ["Val0.100","Val1.500","Val2.5","Val3.40"]
    # validation_data = torch.load("/home/eb883/rds/rds-mphil-rkVIP0ZCj0k/ellis/annee/annee/data/Matrices_raw/visualisation_data/visualisation_data.pt")
    # validation_inds = torch.load("/home/eb883/rds/rds-mphil-rkVIP0ZCj0k/ellis/annee/annee/data/Matrices_raw/visualisation_inds/visualisationinds.pt")
    index = 50
    # matrix_sizes = torch.stack(torch.load("/home/eb883/rds/rds-mphil-rkVIP0ZCj0k/ellis/annee/annee/data/Matrices_raw/matrix_sizes.pt"))
    matrix_sizes = torch.stack(torch.load("/home/eb883/rds/rds-nov2025-LhjZoPz1e9s/hilbert/ellis/tensors/matrix_sizes.pt"))
    dims, unit_dims, atoms, h = read_cube("/home/eb883/rds/rds-nov2025-LhjZoPz1e9s/hilbert/ellis/QM9-DFT/"+str(index)+"/Dt.cube")
    h = torch.load("/home/eb883/rds/rds-mphil-rkVIP0ZCj0k/ellis/annee/annee/data/Matrices_raw/val_data/validationmats0.pt")[index]
    h = h.unsqueeze(0).unsqueeze(0).to(device)
    key_padding_mask, _ = get_padding_mask(h.shape,matrix_sizes[index],kernel_size,True)
    key_padding_mask = key_padding_mask.to(device)
    visualise(h,model,str(index),key_padding_mask=key_padding_mask)
    # generate_random_molecules(model)
    # show_single_density(h[0][0].detach(),"example.png")