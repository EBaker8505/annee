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
import pickle
from scipy.misc import derivative
from torch.optim.lr_scheduler import ExponentialLR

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

def show_density_randn(input_mat, model, out_string):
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
    plt.savefig(out_string,bbox_inches='tight')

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

def check_dipole(input_mat_list, dipole_model, model, dipole_list):
    calc_list = []
    for input_mat in input_mat_list:
        mu, log_var, _, _ = model.encode(input_mat.unsqueeze(0).unsqueeze(0))
        dipole = dipole_model(torch.cat((mu,log_var),1))
        calc_list.append(dipole.detach())
        print("done")
    torch.save(calc_list,"calc_dipoles.pt")
    torch.save(dipole_list,"true_dipoles.pt")

def compare_dipoles(dipole_list_one,dipole_list_two):
    fig = plt.figure()
    ax = fig.add_subplot((111))
    ax.scatter(dipole_list_one,dipole_list_two,marker=".",linewidths=0.01)
    ax.set_xlabel("ANNEE Dipole")
    ax.set_ylabel("Calculated Dipole")
    ax.set_title("Comparison of dipoles via machine learning/ab initio")
    corr = stats.pearsonr(dipole_list_one,dipole_list_two)[0]
    ax.text(0.5,0.5,"PearsonR: "+str(corr),horizontalalignment='center',verticalalignment='center', transform=ax.transAxes)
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
    plt.savefig("Inference5th.png")

def get_rot_align(dens):
    size = dens.shape[0]/2
    vector = [0,0,0]
    for i, x in enumerate(dens):
        for j, y in enumerate(x):
            for k, z in enumerate(y):
                vector[0]+=z*(i-size)
                vector[1]+=z*(j-size)
                vector[2]+=z*(k-size)
    vector = torch.tensor(vector,dtype=torch.float32)/torch.tensor(vector).norm()
    theta = torch.acos(torch.dot(vector,torch.tensor([1,0,0],dtype=torch.float32)))
    psi = torch.acos(torch.dot(vector,torch.tensor([0,1,0],dtype=torch.float32)))
    phi = torch.acos(torch.dot(vector,torch.tensor([0,0,1],dtype=torch.float32)))
    return theta, psi, phi

#VISUALISE DENSITY#
# model = VanillaVAE(in_channels=1,latent_dim=2048,kld_weight=0.005,mat_dim=128,hidden_dims=[32, 64, 128, 256, 512])
# load_mat = torch.load("/home/eb883/rds/rds-mphil-rkVIP0ZCj0k/ellis/Matrices/val_data/validationmats2.pt")[24]
# model.load_state_dict(torch.load("model.pt", weights_only=True, map_location=torch.device('cpu')))
# model.eval()
# show_density_randn(load_mat,model,"ExampleED_2nd.png")

#CHECK DIPOLE PREDICTION#
# dipole_model = DipoleNN(in_channels=64*2,hidden_dims=[128,64,32,16])
# dipole_model.eval()
# dipole_model.load_state_dict(torch.load("/home/eb883/rds/rds-mphil-rkVIP0ZCj0k/ellis/annee/annee/runs/dipole/SecondModel/dipole_model.pt", weights_only=True, map_location=torch.device('cpu')))
# check_dipole(load_mat.unsqueeze(0).unsqueeze(0),dipole_model,model)


#DIPOLE CALCULATIONS#
# string_front = "dsgdb9nsd_"
# ITALIAN_PATH = "/home/eb883/rds/rds-mphil-rkVIP0ZCj0k/ellis/annee/qm9_molnet/italian_dipoles.pkl"
# italian_dipoles = []
# indices = []
# with open(ITALIAN_PATH, "rb") as file:
#     f = pickle.load(file)
#     for i in range(1,30000):
#         string = string_front + str(i).zfill(6)
#         if string in f:
#             italian_dipoles.append(f[string]['h5_italian_dipole_total_norm'])
#             indices.append(i-1)
# #print(len(italian_array)) 12672
# my_dipoles = torch.load("/home/eb883/rds/rds-mphil-rkVIP0ZCj0k/ellis/annee/My_dipoles/dipole_moments.pt")
# qm9_dipoles = torch.load("/home/eb883/rds/rds-mphil-rkVIP0ZCj0k/ellis/annee/annee/scripts/dipole/dipole_moments.pt")

# my_dipoles = [x for i, x in enumerate(my_dipoles) if i in indices]
# qm9_dipoles = [x for i, x in enumerate(qm9_dipoles) if i in indices]
# print(stats.pearsonr(my_dipoles,qm9_dipoles))
# print(stats.pearsonr(my_dipoles,italian_dipoles))
# print(stats.pearsonr(qm9_dipoles,italian_dipoles))

# #compare_dipoles(dipole_list_one,dipole_list_two)
# compare_three_dipoles(my_dipoles,qm9_dipoles,italian_dipoles)


#CHECK DIPOLE MODEL#
# input_mat_list = torch.load("/home/eb883/rds/rds-mphil-rkVIP0ZCj0k/ellis/Matrices/val_data/validationmats0.pt")
# input_mat_inds = torch.load("/home/eb883/rds/rds-mphil-rkVIP0ZCj0k/ellis/Matrices/val_inds/validationmatinds0.pt")
# input_mat_inds = input_mat_inds[:50]
# input_mat_list = input_mat_list[:50]
# dipole_calc = torch.load("/home/eb883/rds/rds-mphil-rkVIP0ZCj0k/ellis/annee/annee/scripts/dipole/dipole_moments.pt")
# dipole_calc = [x for i, x in enumerate(dipole_calc) if i in input_mat_inds]
# check_dipole(input_mat_list, dipole_model, model, dipole_calc)
# calc_dipoles = torch.load("calc_dipoles.pt")
# true_dipoles = torch.load("true_dipoles.pt")
# calc_dipoles = np.array([x.squeeze(0).squeeze(0) for x in calc_dipoles])
# compare_dipoles(calc_dipoles,true_dipoles)

#INFERENCE CHECK##
# inf_list_list = []
# inf_list_list.append(torch.load("/home/eb883/rds/rds-mphil-rkVIP0ZCj0k/ellis/annee/annee/runs/Sqrt/inference.pt"))
# inf_list_list.append(torch.load("/home/eb883/rds/rds-mphil-rkVIP0ZCj0k/ellis/annee/annee/runs/Sqrt/Weights.pt"))
# visualise_inference(inf_list_list)

##COMPARE DENSITIES##
# dens1_list = torch.load("/home/eb883/rds/rds-mphil-rkVIP0ZCj0k/ellis/Matrices/train_data/trainmats0.pt")
# dens1_inds = torch.load("/home/eb883/rds/rds-mphil-rkVIP0ZCj0k/ellis/Matrices/train_inds/trainmatsinds0.pt")
# dens2_list = torch.load("/home/eb883/rds/rds-mphil-rkVIP0ZCj0k/ellis/annee/qm9_molnet/density_examples.pt")
# size = dens1_list[0].shape[0]
# for i_1, i_2 in enumerate(dens1_inds):
#     if i_2 >= len(dens2_list):
#         break
#     theta, psi, phi = get_rot_align(dens1_list[i_1])
#     dens1 = rotate_batch(dens1_list[i_1].unsqueeze(0),theta,psi,phi,1,"cpu").squeeze(0).float()
#     dens2 = f.interpolate(torch.from_numpy(dens2_list[i_2]).unsqueeze(0).unsqueeze(0),(size,size,size)).squeeze(0).squeeze(0).float()
#     theta, psi, phi = get_rot_align(dens2)
#     dens2 = rotate_batch(dens2.unsqueeze(0).float(),theta,psi,phi,1,"cpu").squeeze(0).float()
#     size_1 = torch.sum(dens1).item()
#     dens1 = dens1/size_1
#     dens2 = dens2/torch.sum(dens2).item()
#     score = (torch.sum(torch.abs(torch.subtract(dens1,dens2)))/1)*100
#     print(score)