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
from dipole.dipole_model import DipoleNN
from scdp.data.dataset import LmdbDataset
import lz4.frame
from train import rotate_batch
parser = argparse.ArgumentParser()
parser.add_argument("--input_path",
                    type=Path,
                    help="Path to input matrix file.")
parser.add_argument("--model_path",
                    type=Path,
                    help="Location where the model is stored.")
args: argparse.Namespace = parser.parse_args()
model_path = args.model_path
#input_mat = torch.load(args.input_path)[random.randint(0,1000)]
def singleFreq():
    fig = plt.figure(figsize=(10, 10), dpi=80)
    ax0 = fig.add_subplot(2,2,1,projection='3d')
    ax1 = fig.add_subplot(2,2,2)
    ax2 = fig.add_subplot(2,2,3)
    ax3 = fig.add_subplot(2,2,4)
    file = open("matrix_sizes_out")
    filelines = file.readlines()
    plot_x, plot_y, plot_z = np.zeros(len(filelines), dtype=int), np.zeros(len(filelines), dtype=int), np.zeros(len(filelines), dtype=int)
    for i, line in enumerate(filelines):
        array = line.split(",")
        array.remove("\n")
        plot_x[i] = int(array[0])
        plot_y[i] = int(array[1])
        plot_z[i] = int(array[2])
    ax0.scatter(plot_x, plot_y, plot_z, marker="x")
    ax0.set_xlim(min(plot_x),max(plot_x))
    ax0.set_xlim(min(plot_y),max(plot_y))
    ax0.set_xlim(min(plot_z),max(plot_z))
    ax1.scatter(plot_x,plot_y, marker="x")
    ax2.scatter(plot_x,plot_z, marker="x")
    ax3.scatter(plot_y,plot_z, marker="x")
    ax1.set_xlabel("X Size")
    ax1.set_ylabel("Y Size")
    ax2.set_xlabel("X Size")
    ax2.set_ylabel("Z Size")
    ax3.set_xlabel("Y Size")
    ax3.set_ylabel("Z Size")
    plt.savefig("matrix_spread.png")
    freqs = np.zeros(300)
    fig = plt.figure()
    ax4 = fig.add_subplot(1,1,1)
    for i in range(0,len(plot_x)-1):
        freqs[plot_x[i]+plot_y[i]+plot_z[i]]+=1
    freq_values = np.arange(0,300)
    ax4.plot(freq_values,freqs)
    ax4.set_ylabel("Frequency in data")
    ax4.set_xlabel("Total matrix size (X+Y+Z)")
    plt.savefig("freq_spread.png")

def show_density_linear(input_mat):
    fig = plt.figure(figsize=(30,30), dpi=80)
    xs = np.arange(np.shape(input_mat)[0])
    ys = np.arange(np.shape(input_mat)[1])
    zs = np.arange(np.shape(input_mat)[2])
    plt.scatter(zs,input_mat[90][50])
    plt.savefig("example_mats.png")

def show_sim_mat(mat_list):
    similarity_mat = np.zeros((len(mat_list),len(mat_list)))
    for i, mat in enumerate(mat_list):
        for j, mat_two in enumerate(mat_list):
            similarity_mat[i][j] = 1-torch.div(torch.sum(torch.abs(torch.subtract(mat,mat_two))),torch.sum(mat)+torch.sum(mat_two))
    for i in range(len(mat_list)):
        x = np.full(len(mat_list),i)
        plt.scatter(x,np.arange(len(mat_list)),c=similarity_mat[i])

    plt.colorbar()
    plt.savefig("sim_mat.png")

def show_density_2d(input_mat):
    fig = plt.figure()
    for i in range(4):
        slice = i*15
        xs = np.arange(input_mat[slice].shape[1])
        ys = np.arange(input_mat[slice].shape[0])
        ax = fig.add_subplot(2,2,i+1)
        X, Y = np.meshgrid(xs,ys)
        ax.contourf(X,Y,input_mat[slice],cmap="Blues")
        ax.set_title("Z = "+str(slice))
    plt.colorbar(cm.ScalarMappable(norm=None, cmap="Blues"),ax=ax)
    # error = False
    # pad_dims = [0,0,0,0,0,0]
    # dims = input_mat.size()
    # for i, dim in enumerate(dims):
    #     if dim >= mat_dim:
    #         print("Did not append matrix - too large")
    #         error = True
    #     else:
    #         pad_dims[2*i] = math.ceil((mat_dim-dim)/2)
    #         pad_dims[2*i+1] = math.floor((mat_dim-dim)/2)
    #         pad_dims.reverse()
    # if not error:
    #     input_mat = f.pad(input_mat, tuple(pad_dims))
    # else:
    #     input_mat = torch.zeros((mat_dim,mat_dim,mat_dim))
    # x = np.arange(mat_dim)
    # fig = plt.figure()
    # ax = fig.add_subplot(projection="3d")
    # x,y,z = np.meshgrid(x,x,x)
    # ax.scatter(x,y,z,marker=".",linewidths=0.01,c=abs(input_mat.flatten()/40))
    plt.savefig("ExampleED.png")

def show_density_randn(input_mat, model):
    size = torch.sum(input_mat)
    ##PLOTTING STARTS HERE##
    print(126,flush=True)
    plot_mat = input_mat/size.item()
    plot_mat = plot_mat.detach().numpy()
    fig = plt.figure(figsize=(40,40))
    ax = fig.add_subplot(121,projection='3d')
    verts, faces,_,_ = measure.marching_cubes(plot_mat, 1e-9)
    ax.plot_trisurf(verts[:,0],verts[:,1],faces,verts[:,2],lw=1,alpha = 0.1, color="paleturquoise")
    verts, faces,_,_ = measure.marching_cubes(plot_mat, 1e-7)
    ax.plot_trisurf(verts[:,0],verts[:,1],faces,verts[:,2],lw=1,alpha = 0.3, color="mediumslateblue")
    verts, faces,_,_ = measure.marching_cubes(plot_mat, 1e-5)
    ax.plot_trisurf(verts[:,0],verts[:,1],faces,verts[:,2],lw=1,alpha = 1, color="blueviolet")
    print(137,flush=True)
    plt.axis('off')
    input_mat = torch.tensor(input_mat).unsqueeze(0)
    output, _, _, _ = model(input_mat)
    print(141,flush=True)
    size = torch.sum(output)
    output = output/size.item()
    model_mat = output[0][0].detach().numpy()
    ax = fig.add_subplot(122,projection='3d')
    verts, faces,_,_ = measure.marching_cubes(model_mat, 1e-9)
    ax.plot_trisurf(verts[:,0],verts[:,1],faces,verts[:,2],lw=1,alpha = 0.05, color="paleturquoise")
    verts, faces,_,_ = measure.marching_cubes(model_mat, 1e-7)
    ax.plot_trisurf(verts[:,0],verts[:,1],faces,verts[:,2],lw=1,alpha = 0.1, color="mediumslateblue")
    verts, faces,_,_ = measure.marching_cubes(model_mat, 1e-5)
    ax.plot_trisurf(verts[:,0],verts[:,1],faces,verts[:,2],lw=1,alpha = 1, color="blueviolet")
    print(152,flush=True)
    plt.axis('off')
    plt.savefig("ExampleED.png",bbox_inches='tight')

def show_density_ontop(input_mat, model):
    size = torch.sum(input_mat)
    ##PLOTTING STARTS HERE##
    print(126,flush=True)
    plot_mat = input_mat/size.item()
    plot_mat = plot_mat.detach().numpy()
    fig = plt.figure(figsize=(40,40))
    ax = fig.add_subplot(111,projection='3d')
    verts, faces,_,_ = measure.marching_cubes(plot_mat, 1e-9)
    ax.plot_trisurf(verts[:,0],verts[:,1],faces,verts[:,2],lw=1,alpha = 0.05, color="paleturquoise")
    verts, faces,_,_ = measure.marching_cubes(plot_mat, 1e-7)
    ax.plot_trisurf(verts[:,0],verts[:,1],faces,verts[:,2],lw=1,alpha = 0.15, color="mediumslateblue")
    verts, faces,_,_ = measure.marching_cubes(plot_mat, 1e-5)
    ax.plot_trisurf(verts[:,0],verts[:,1],faces,verts[:,2],lw=1,alpha = 0.5, color="blueviolet")
    print(137,flush=True)
    plt.axis('off')
    input_mat = torch.tensor(input_mat).unsqueeze(0)
    output, _, _, _ = model(input_mat)
    print(141,flush=True)
    size = torch.sum(output)
    output = output/size.item()
    model_mat = output[0][0].detach().numpy()
    verts, faces,_,_ = measure.marching_cubes(model_mat, 1e-9)
    ax.plot_trisurf(verts[:,0],verts[:,1],faces,verts[:,2],lw=1,alpha = 0.05, color="lightsalmon")
    verts, faces,_,_ = measure.marching_cubes(model_mat, 1e-7)
    ax.plot_trisurf(verts[:,0],verts[:,1],faces,verts[:,2],lw=1,alpha = 0.15, color="red")
    verts, faces,_,_ = measure.marching_cubes(model_mat, 1e-5)
    ax.plot_trisurf(verts[:,0],verts[:,1],faces,verts[:,2],lw=1,alpha = 0.5, color="maroon")
    print(152,flush=True)
    plt.axis('off')
    plt.savefig("ExampleED.png",bbox_inches='tight')

def show_density_randn(input_mat, model):
    size = torch.sum(input_mat)
    ##PLOTTING STARTS HERE##
    print(126,flush=True)
    plot_mat = input_mat/size.item()
    plot_mat = plot_mat.detach().numpy()
    fig = plt.figure(figsize=(40,40))
    ax = fig.add_subplot(121,projection='3d')
    verts, faces,_,_ = measure.marching_cubes(plot_mat, 1e-9)
    ax.plot_trisurf(verts[:,0],verts[:,1],faces,verts[:,2],lw=1,alpha = 0.1, color="paleturquoise")
    verts, faces,_,_ = measure.marching_cubes(plot_mat, 1e-7)
    ax.plot_trisurf(verts[:,0],verts[:,1],faces,verts[:,2],lw=1,alpha = 0.3, color="mediumslateblue")
    verts, faces,_,_ = measure.marching_cubes(plot_mat, 1e-5)
    ax.plot_trisurf(verts[:,0],verts[:,1],faces,verts[:,2],lw=1,alpha = 1, color="blueviolet")
    print(137,flush=True)
    plt.axis('off')
    input_mat = torch.tensor(input_mat).unsqueeze(0)
    output, _, _, _ = model(input_mat)
    print(141,flush=True)
    size = torch.sum(output)
    output = output/size.item()
    model_mat = output[0][0].detach().numpy()
    ax = fig.add_subplot(122,projection='3d')
    verts, faces,_,_ = measure.marching_cubes(model_mat, 1e-9)
    ax.plot_trisurf(verts[:,0],verts[:,1],faces,verts[:,2],lw=1,alpha = 0.1, color="paleturquoise")
    verts, faces,_,_ = measure.marching_cubes(model_mat, 1e-7)
    ax.plot_trisurf(verts[:,0],verts[:,1],faces,verts[:,2],lw=1,alpha = 0.3, color="mediumslateblue")
    verts, faces,_,_ = measure.marching_cubes(model_mat, 1e-5)
    ax.plot_trisurf(verts[:,0],verts[:,1],faces,verts[:,2],lw=1,alpha = 1, color="blueviolet")
    print(152,flush=True)
    plt.axis('off')
    plt.savefig("ExampleED.png",bbox_inches='tight')

def draw_molecule():
    fig = plt.figure()
    ax = fig.add_subplot(111,projection="3d")
    dataset = LmdbDataset(Path("/home/eb883/rds/rds-mphil-rkVIP0ZCj0k/ellis/qm9/data.0000.lmdb"))
    data = dataset[0]

    for i, atom_pos in enumerate(data.coords):
        if data.atom_types[i] == 6:
            c = "b"
        if data.atom_types[i] == 7:
            c = "r"
        if data.atom_types[i] == 8:
            c = "y"
        if data.atom_types[i] == 1:
            c = "g"
        ax.scatter(atom_pos[0],atom_pos[1],atom_pos[2],s=data.atom_types[i]**2,c=c)
    plt.savefig("Molecule1.png")

def check_dipole(input_mat, dipole_model, model):
    mu, log_var, _, _ = model.encode(input_mat)
    dipole = dipole_model(torch.cat((mu,log_var),1))
    print(dipole)
model = VanillaVAE(in_channels=1,latent_dim=64,kld_weight=0.005,mat_dim=128,hidden_dims=[32, 64, 128, 256, 512])
model.load_state_dict(torch.load("/home/eb883/rds/rds-mphil-rkVIP0ZCj0k/ellis/annee/annee/runs/Fourth/model.pt", weights_only=True, map_location=torch.device('cpu')))
load_mat = torch.load("/home/eb883/rds/rds-mphil-rkVIP0ZCj0k/ellis/Matrices/val_data/validationmatsfinal.pt")[0]
# model.load_state_dict(torch.load("/home/eb883/rds/rds-mphil-rkVIP0ZCj0k/ellis/annee/annee/runs/dipole/FirstModel/model.pt", weights_only=True, map_location=torch.device('cpu')))
# dipole_model = DipoleNN(in_channels=64*2,hidden_dims=[512, 1024, 512, 256, 128, 64, 32, 16])
# dipole_model.eval()
# dipole_model.load_state_dict(torch.load("/home/eb883/rds/rds-mphil-rkVIP0ZCj0k/ellis/annee/annee/runs/dipole/FirstModel/dipole_model.pt", weights_only=True, map_location=torch.device('cpu')))
# check_dipole(load_mat.unsqueeze(0).unsqueeze(0),dipole_model,model)
show_density_randn(load_mat,model)

