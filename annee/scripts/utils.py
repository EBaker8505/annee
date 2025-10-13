import matplotlib
from matplotlib import pyplot as plt
import numpy as np
import scipy.stats as stats
import torch
import matplotlib.tri as mtri
from matplotlib import cm
from skimage import measure
import math
from torch.nn import functional as f
from scipy.stats import special_ortho_group as SO
from scipy.ndimage import rotate
import random
import argparse
from pathlib import Path
from model import VanillaVAE
from model import LogVAE
from dipole.dipole_model import DipoleNN
from scdp.data.dataset import LmdbDataset
import lz4.frame
from train_log import rotate_batch
import pickle
from scipy.misc import derivative
from torch.optim.lr_scheduler import ExponentialLR
from dataset import EDDataset
from dipole.dipole_dataset import DipoleDataset
import bisect
from torch import nn
from torch.utils.data import DataLoader

def show_density_reconstruction_log(input_mat, model, out_string, shift):
    # input_mat = (torch.log10(input_mat)/torch.log(torch.tensor([20]))).unsqueeze(0)
    input_mat = (torch.log(input_mat)).unsqueeze(0)
    input_mat = input_mat+shift
    input_mat = input_mat/torch.max(input_mat)
    size = torch.sum(torch.abs(input_mat[0]))
    ##PLOTTING STARTS HERE##
    plot_mat = (input_mat[0])/size.item()
    plot_mat = plot_mat.cpu().detach().numpy()
    print(np.max(plot_mat),np.min(plot_mat))
    fig = plt.figure(figsize=(40,40))
    ax = fig.add_subplot(121,projection='3d')
    #LOG10 VALUES - 3.5e-6,3.75e-6,4e-6#
    #LOGE VALUES - 3e-6,5e-6,7e-6
    verts, faces,_,_ = measure.marching_cubes(plot_mat, 3e-6)
    ax.plot_trisurf(verts[:,0],verts[:,1],faces,verts[:,2],lw=1,alpha = 0.1, color="paleturquoise")
    verts, faces,_,_ = measure.marching_cubes(plot_mat, 5e-6)
    ax.plot_trisurf(verts[:,0],verts[:,1],faces,verts[:,2],lw=1,alpha = 0.3, color="mediumslateblue")
    verts, faces,_,_ = measure.marching_cubes(plot_mat, 7e-6)
    ax.plot_trisurf(verts[:,0],verts[:,1],faces,verts[:,2],lw=1,alpha = 1, color="blueviolet")
    plt.axis('off')
    output, _, _, _ = model(input_mat)
    size = torch.sum(torch.abs(output[0]))
    output = (output[0])/size.item()
    model_mat = output[0].cpu().detach().numpy()
    ax = fig.add_subplot(122,projection='3d')

    verts, faces,_,_ = measure.marching_cubes(model_mat, 3e-6)
    ax.plot_trisurf(verts[:,0],verts[:,1],faces,verts[:,2],lw=1,alpha = 0.1, color="paleturquoise")
    verts, faces,_,_ = measure.marching_cubes(model_mat, 5e-6)
    ax.plot_trisurf(verts[:,0],verts[:,1],faces,verts[:,2],lw=1,alpha = 0.3, color="mediumslateblue")
    verts, faces,_,_ = measure.marching_cubes(model_mat, 7e-6)
    ax.plot_trisurf(verts[:,0],verts[:,1],faces,verts[:,2],lw=1,alpha = 1, color="blueviolet")
    print(np.sum(np.abs(np.subtract(plot_mat,model_mat))))
    plt.axis('off')
    plt.savefig(out_string,bbox_inches='tight')

def show_density_reconstruction_log_line(input_mat,model,out_string,shift,slice_start,length):
    plt.rcParams.update({'font.size': 15})
    input_mat = torch.log(input_mat)
    input_mat = input_mat+shift
    input_mat = input_mat/torch.max(input_mat)
    ##PLOTTING STARTS HERE##
    plot_mat = input_mat.detach()
    fig = plt.figure(figsize=(15,6))
    input_mat = torch.tensor(input_mat).unsqueeze(0)
    output, _, _, _ = model(input_mat)
    model_mat_trans = avg_pool(output,7)[0][0].detach()
    model_mat = output[0][0].detach()
    ax = fig.add_subplot(111)
    plot_mat = plot_mat.view(64**3)[slice_start:slice_start+length]
    model_mat = model_mat.view(64**3)[slice_start:slice_start+length]
    model_mat_trans = model_mat_trans.view(64**3)[slice_start:slice_start+length]
    boundary = plot_mat*0.05
    xs = torch.linspace(0,64**3,64**3)[slice_start:slice_start+length]
    ax.plot(xs,plot_mat,linewidth=2,label="Ground Truth")
    ax.plot(xs,model_mat,linewidth=2,label="Prediction")
    # ax.plot(xs,model_mat_trans,linewidth=1,label="Post Convolution")
    ax.plot(xs,np.abs(plot_mat-model_mat),linewidth=2,label="Error")
    # ax.plot(xs,boundary,linewidth=1,label="5% Boundary",linestyle="-")
    # ax.plot(xs,np.abs(plot_mat-model_mat_trans),linewidth=1,label="Post Convolution Error")
    ax.legend()
    fig.suptitle("Flattened Electron Density Comparison")
    ax.set_xlabel("Voxel Index")
    ax.set_ylabel("Pre Workup Electron Density")
    plt.savefig(out_string)

def compare_dipoles(dipole_list_one,dipole_list_two):
    plt.rcParams.update({'font.size': 15})
    fig = plt.figure(figsize=(10,10))
    x = [np.min(dipole_list_two),2]
    ax = fig.add_subplot((111))
    ax.scatter(dipole_list_one,dipole_list_two,marker=".",linewidths=0.01)
    # ax.plot(x,x,ls="--",c="r")
    ax.set_xlabel("ANNEE Dipole")
    ax.set_ylabel("QM9 Dipole")
    ax.set_title("Comparison of dipoles via machine learning/ab initio")
    corr = stats.pearsonr(dipole_list_one,dipole_list_two)[0]
    ax.text(0.5,0.8,"PearsonR: "+str(corr),horizontalalignment='center',verticalalignment='center', transform=ax.transAxes)
    plt.savefig("DipoleComparison.png")

def visualise_inference(inf_list_list): 
    fig = plt.figure(figsize=(10,10))
    ax = fig.add_subplot(111)
    for inf_list in inf_list_list:
        x = np.arange(len(inf_list))
        num_above = 0
        for i, score in enumerate(inf_list):
            inf_list[i] = 100-score
        ax.scatter(x,inf_list)
        break
    ax.set_xlim(0,2500)
    plt.tick_params(axis='x',which='both',bottom=False,top=False,labelbottom=False)
    plt.title("Inference of ANNEE")
    plt.ylabel("Reconstruction Accuracy")
    plt.savefig("Inference.png")

def project_density(rho, proj_method="max"):
    """
    Project the density on every plane of the cell.
    """
    proj_func = {"mean": lambda x, axis: np.mean(x, axis=axis), "max": lambda x, axis: np.max(x, axis=axis)}
    projected_density = np.zeros((3,) + rho.shape[:2])
    for i in range(3):
        # numpy uses zyx order so we have to transpose the array before the projection
        # https://stackoverflow.com/questions/46855793/understanding-axes-in-numpy
        projected_density[i] = proj_func[proj_method](rho.T, -1 - i)
    return projected_density
 
def plot_density_projections(projected_density, atom_positions, alat, ax=None, **kwargs):
    """
    Plot the projections of the density on every plane of the cell.
    """
    axis_labels = np.array(["x", "y", "z"])
    vmax = np.max(projected_density)
    vmin = np.min(projected_density)
    slices = [[0, 1], [0, 2], [1, 2]]
    extent = np.array([0, 1, 0, 1]) * alat
    if ax is None:
        fig, ax = plt.subplots(1, 3, figsize=(15, 5))
    else:
        fig = ax.flatten()[0].get_figure()
    for i in range(3):
        # Transpose to get the orientation that we want
        im = ax[i].imshow(projected_density[i].T, origin="lower", vmin=vmin, vmax=vmax, extent=extent)

        fig.colorbar(im)
        if atom_positions is not None:
            ax[i].scatter(
                atom_positions[:, slices[i][0]], atom_positions[:, slices[i][1]], color="red", marker="x"
            )
        ax[i].set_xlabel(axis_labels[slices[i][0]])
        ax[i].set_ylabel(axis_labels[slices[i][1]])
        # ax[i].set_title(f"Projection on the {''.join(axis_labels[slices[i]])} plane")
    return fig, ax

def seb_visualisation(input_mat,model,out_string,shift):
    input_mat = input_mat.repeat_interleave(2,dim=0).repeat_interleave(2,dim=1).repeat_interleave(2,dim=2)
    into_mat = input_mat.unsqueeze(0)
    input_mat = torch.log(input_mat)
    input_mat = input_mat+shift
    input_mat = input_mat/torch.max(input_mat)
    ##PLOTTING STARTS HERE##
    plot_mat = (input_mat).detach().numpy()
    input_mat = torch.tensor(input_mat).unsqueeze(0)
    output, _, _, _ = model(into_mat)
    model_mat = output[0][0].detach()
    model_mat = torch.log(torch.abs(model_mat))
    model_mat = model_mat+shift
    model_mat = (model_mat/torch.max(model_mat)).numpy()
    projected_density = project_density(plot_mat)
    fig, ax = plot_density_projections(projected_density,None,1)

    plt.savefig(out_string+"truth.png")
    projected_density = project_density(model_mat)
    fig, ax = plot_density_projections(projected_density,None,1)

    plt.savefig(out_string+"recons.png")
    projected_density = project_density(torch.abs(torch.tensor(model_mat-plot_mat)).numpy())
    fig, ax = plot_density_projections(projected_density,None,1)

    plt.savefig(out_string+"diff.png")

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

def generate_random_molecules(model,mult,shift):
    fig = plt.figure(figsize=(60,60))
    axs = [(331),(332),(333),(334),(335),(336),(337),(338),(339)]
    for ax_num in axs:
        ax = fig.add_subplot(ax_num,projection="3d")
        print("Pass",flush=True)
        z = torch.randn(256)
        output = model.decode(z)
        output = output[0][0]*mult
        output = output-shift
        output = torch.pow(2.71828,output)
        output = (output/torch.sum(output)).detach().numpy()
        print(np.max(output),np.min(output))
        verts, faces,_,_ = measure.marching_cubes(output, 1e-8)
        ax.plot_trisurf(verts[:,0],verts[:,1],faces,verts[:,2],lw=1,alpha = 0.1, color="paleturquoise")
        verts, faces,_,_ = measure.marching_cubes(output, 1e-7)
        ax.plot_trisurf(verts[:,0],verts[:,1],faces,verts[:,2],lw=1,alpha = 0.3, color="mediumslateblue")
        verts, faces,_,_ = measure.marching_cubes(output, 1e-5)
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

def get_rot_mat(theta,phi,psi,batch_size,device):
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

def rotate_batch(batch,theta,phi,psi,batch_size,device):
    rot_mat = get_rot_mat(theta,phi,psi,batch_size,device)
    norm_grid = f.affine_grid(rot_mat,batch.unsqueeze(1).size(),align_corners=False)
    rotated_mat = f.grid_sample(batch.unsqueeze(1),norm_grid,mode='bilinear',align_corners=False,padding_mode="border")
    return rotated_mat.squeeze(1)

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

def chunk_tensor(input,chunk_size):
    input = input.reshape(input.shape[0]//chunk_size,chunk_size,input.shape[0]//chunk_size,chunk_size,input.shape[0]//chunk_size,chunk_size)
    input = input.permute(0,2,4,1,3,5)
    input = input.reshape(-1,chunk_size,chunk_size,chunk_size)
    return input


if __name__ == "__main__":
    h = torch.load("/home/eb883/rds/rds-mphil-rkVIP0ZCj0k/ellis/annee/Matrices_64/test_data/testmats0.pt")[0]
    i = chunk_tensor(h,16)
    print(i.shape)



