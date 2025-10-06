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

def show_density_reconstruction(input_mat, recons_mat, out_string):
    size = torch.sum(input_mat)
    ##PLOTTING STARTS HERE##
    plot_mat = input_mat/size.item()
    plot_mat = plot_mat.detach().numpy()
    fig = plt.figure(figsize=(40,40))
    ax = fig.add_subplot(121,projection='3d')
    verts, faces,_,_ = measure.marching_cubes(plot_mat, 1e-8)
    ax.plot_trisurf(verts[:,0],verts[:,1],faces,verts[:,2],lw=1,alpha = 0.1, color="paleturquoise")
    verts, faces,_,_ = measure.marching_cubes(plot_mat, 1e-7)
    ax.plot_trisurf(verts[:,0],verts[:,1],faces,verts[:,2],lw=1,alpha = 0.3, color="mediumslateblue")
    verts, faces,_,_ = measure.marching_cubes(plot_mat, 1e-5)
    ax.plot_trisurf(verts[:,0],verts[:,1],faces,verts[:,2],lw=1,alpha = 1, color="blueviolet")
    plt.axis('off')
    output = recons_mat
    size = torch.sum(output)
    output = output/size.item()
    model_mat = output.detach().numpy()
    ax = fig.add_subplot(122,projection='3d')
    verts, faces,_,_ = measure.marching_cubes(model_mat, 1e-8)
    ax.plot_trisurf(verts[:,0],verts[:,1],faces,verts[:,2],lw=1,alpha = 0.1, color="paleturquoise")
    verts, faces,_,_ = measure.marching_cubes(model_mat, 1e-7)
    ax.plot_trisurf(verts[:,0],verts[:,1],faces,verts[:,2],lw=1,alpha = 0.3, color="mediumslateblue")
    verts, faces,_,_ = measure.marching_cubes(model_mat, 1e-5)
    ax.plot_trisurf(verts[:,0],verts[:,1],faces,verts[:,2],lw=1,alpha = 1, color="blueviolet")
    print(np.sum(np.abs(np.subtract(model_mat,plot_mat))))
    plt.axis('off')
    plt.savefig(out_string,bbox_inches='tight')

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

def show_raw_density_from_log(input_mat, model, out_string, shift):
    size = torch.sum(torch.abs(input_mat))
    plot_mat = input_mat/size.item()
    input_mat = torch.log(input_mat)
    plot_mat = plot_mat.detach().numpy()
    input_mat = input_mat+shift
    mult = torch.max(input_mat)
    input_mat = input_mat/mult
    ##PLOTTING STARTS HERE##
    fig = plt.figure(figsize=(40,40))
    ax = fig.add_subplot(121,projection='3d')
    verts, faces,_,_ = measure.marching_cubes(plot_mat, 1e-8)
    ax.plot_trisurf(verts[:,0],verts[:,1],faces,verts[:,2],lw=1,alpha = 0.1, color="paleturquoise")
    verts, faces,_,_ = measure.marching_cubes(plot_mat, 1e-7)
    ax.plot_trisurf(verts[:,0],verts[:,1],faces,verts[:,2],lw=1,alpha = 0.3, color="mediumslateblue")
    verts, faces,_,_ = measure.marching_cubes(plot_mat, 1e-5)
    ax.plot_trisurf(verts[:,0],verts[:,1],faces,verts[:,2],lw=1,alpha = 1, color="blueviolet")
    plt.axis('off')
    input_mat = torch.tensor(input_mat).unsqueeze(0)
    output, _, _, _ = model(input_mat)
    output = output*mult
    output = output-shift
    output = torch.pow(2.71828,output)
    size = torch.sum(torch.abs(output))
    output = output/size.item()
    model_mat = output[0][0].detach().numpy()
    ax = fig.add_subplot(122,projection='3d')
    verts, faces,_,_ = measure.marching_cubes(model_mat, 1e-8)
    ax.plot_trisurf(verts[:,0],verts[:,1],faces,verts[:,2],lw=1,alpha = 0.1, color="paleturquoise")
    verts, faces,_,_ = measure.marching_cubes(model_mat, 1e-7)
    ax.plot_trisurf(verts[:,0],verts[:,1],faces,verts[:,2],lw=1,alpha = 0.3, color="mediumslateblue")
    verts, faces,_,_ = measure.marching_cubes(model_mat, 1e-5)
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

def draw_molecule(input_mat,name):
    size = torch.sum(input_mat)
    # ##PLOTTING STARTS HERE##
    plot_mat = input_mat/size.item()
    plot_mat = plot_mat.detach().numpy()
    fig = plt.figure(figsize=(40,40))
    ax = fig.add_subplot(111,projection='3d')
    # verts, faces,_,_ = measure.marching_cubes(plot_mat, 1e-8)
    # ax.plot_trisurf(verts[:,0],verts[:,1],faces,verts[:,2],lw=1,alpha = 0.1, color="paleturquoise")
    # verts, faces,_,_ = measure.marching_cubes(plot_mat, 1e-7)
    # ax.plot_trisurf(verts[:,0],verts[:,1],faces,verts[:,2],lw=1,alpha = 0.3, color="mediumslateblue")
    verts, faces,_,_ = measure.marching_cubes(plot_mat, 2e-5)
    ax.plot_trisurf(verts[:,0],verts[:,1],faces,verts[:,2],lw=1,alpha = 1, color="blueviolet")
    plt.axis('off')
    plt.savefig(name,bbox_inches="tight")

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

def show_density_diff(input_mat,model,out_string):
    fig = plt.figure(figsize=(40,40))
    size = torch.sum(input_mat)
    plot_mat = input_mat/size.item()
    #BELOW IS THE MATRIX USED FOR PLOTTING#
    plot_mat = plot_mat.detach().numpy()
    input_mat = torch.tensor(input_mat).unsqueeze(0)
    output, _, _, _ = model(input_mat)
    size = torch.sum(output)
    output = output/size.item()
    #BELOW IS THE OTHER MATRIX USED FOR PLOTTING#
    model_mat = output[0][0].detach().numpy()
    #SUBTRACT MATRICES TO SEE DIFFERENCE#
    plot_mat = np.subtract(plot_mat,model_mat)
    plot_mat = np.absolute(plot_mat)
    ax = fig.add_subplot(121,projection='3d')
    verts, faces,_,_ = measure.marching_cubes(model_mat, 1e-8)
    ax.plot_trisurf(verts[:,0],verts[:,1],faces,verts[:,2],lw=1,alpha = 0.1, color="paleturquoise")
    verts, faces,_,_ = measure.marching_cubes(model_mat, 1e-7)
    ax.plot_trisurf(verts[:,0],verts[:,1],faces,verts[:,2],lw=1,alpha = 0.3, color="mediumslateblue")
    verts, faces,_,_ = measure.marching_cubes(model_mat, 1e-5)
    ax.plot_trisurf(verts[:,0],verts[:,1],faces,verts[:,2],lw=1,alpha = 1, color="blueviolet")
    plt.axis('off')
    ax = fig.add_subplot(122,projection='3d')
    verts, faces,_,_ = measure.marching_cubes(plot_mat, 1e-8)
    ax.plot_trisurf(verts[:,0],verts[:,1],faces,verts[:,2],lw=1,alpha = 0.1, color="darksalmon")
    verts, faces,_,_ = measure.marching_cubes(plot_mat, 1e-7)
    ax.plot_trisurf(verts[:,0],verts[:,1],faces,verts[:,2],lw=1,alpha = 0.3, color="lightcoral")
    verts, faces,_,_ = measure.marching_cubes(plot_mat, 1e-5)
    ax.plot_trisurf(verts[:,0],verts[:,1],faces,verts[:,2],lw=1,alpha = 1, color="darkred")
    plt.axis('off')
    plt.savefig(out_string,bbox_inches='tight')

def find_relative_errors(input_mat,model):
    input_mat = torch.tensor(input_mat).unsqueeze(0)
    output, _, _, _ = model(input_mat)
    input_mat = input_mat/torch.sum(input_mat).item()
    size = torch.sum(output)
    output = output/size.item()
    #BELOW IS THE OTHER MATRIX USED FOR PLOTTING#
    model_mat = output[0][0].detach().numpy()
    vis_mat = np.zeros((128,128,128))
    for i, x in enumerate(model_mat):
        for j, y in enumerate(x):
            for k, z in enumerate(y):
                vis_mat[i][j][k] = np.absolute((z-vis_mat[i][j][k])/(z))
    values = [0,0,0,0,0,0]
    for i, x in enumerate(model_mat):
        for j, z in enumerate(x):
            for k, y in enumerate(z):
                if y < 1e-9:
                    values[0]+=vis_mat[i][j][k]
                elif y < 1e-8:
                    values[1]+=vis_mat[i][j][k]
                elif y < 1e-7:
                    values[2]+=vis_mat[i][j][k]
                elif y < 1e-6:
                    values[3]+=vis_mat[i][j][k]
                elif y < 1e-5:
                    values[4]+=vis_mat[i][j][k]
                else:
                    values[5]+=vis_mat[i][j][k]
    torch.save(values,"ErrorData/RelativeErrors3728(GOOD).pt")

def find_absolute_errors(input_mat,model):
    input_mat = torch.tensor(input_mat).unsqueeze(0)
    output, _, _, _ = model(input_mat)
    input_mat = input_mat/torch.sum(input_mat).item()
    size = torch.sum(output)
    output = output/size.item()
    #BELOW IS THE OTHER MATRIX USED FOR PLOTTING#
    model_mat = output[0][0].detach().numpy()
    input_mat = input_mat[0].detach().numpy()
    error_mat = np.absolute(np.subtract(model_mat,input_mat))
    values = [0,0,0,0,0,0]
    for i, x in enumerate(input_mat):
        for j, z in enumerate(x):
            for k, y in enumerate(z):
                if y < 1e-9:
                    values[0]+=error_mat[i][j][k]
                elif y < 1e-8:
                    values[1]+=error_mat[i][j][k]
                elif y < 1e-7:
                    values[2]+=error_mat[i][j][k]
                elif y < 1e-6:
                    values[3]+=error_mat[i][j][k]
                elif y < 1e-5:
                    values[4]+=error_mat[i][j][k]
                else:
                    values[5]+=error_mat[i][j][k]
    torch.save(values,"ErrorData/AbsoluteErrors3728(GOOD).pt")

def visualise_differential(input_mat,out_string):
    fig = plt.figure(figsize=(40,40))
    plot_mat = torch.abs(input_mat)
    diff_mat = torch.diff(plot_mat,n=1,dim=0)
    diff_mat = torch.diff(diff_mat,n=1,dim=1)
    diff_mat = torch.diff(diff_mat,n=1,dim=2)
    print(359,flush=True)
    diff_mat = torch.abs(diff_mat).detach().numpy()
    #BELOW IS THE MATRIX USED FOR PLOTTING#
    plot_mat = plot_mat.detach().numpy()
    ax = fig.add_subplot(121,projection="3d")
    verts, faces,_,_ = measure.marching_cubes(plot_mat, 0.01)
    ax.plot_trisurf(verts[:,0],verts[:,1],faces,verts[:,2],lw=1,alpha = 0.05, color="paleturquoise")
    verts, faces,_,_ = measure.marching_cubes(plot_mat, 0.1)
    ax.plot_trisurf(verts[:,0],verts[:,1],faces,verts[:,2],lw=1,alpha = 0.3, color="mediumslateblue")
    verts, faces,_,_ = measure.marching_cubes(plot_mat, 1)
    ax.plot_trisurf(verts[:,0],verts[:,1],faces,verts[:,2],lw=1,alpha = 1, color="blueviolet")
    plt.axis('off')
    ax = fig.add_subplot(122,projection="3d")
    verts, faces,_,_ = measure.marching_cubes(diff_mat, 0.001)
    ax.plot_trisurf(verts[:,0],verts[:,1],faces,verts[:,2],lw=1,alpha = 0.05, color="paleturquoise")
    verts, faces,_,_ = measure.marching_cubes(diff_mat, 0.01)
    ax.plot_trisurf(verts[:,0],verts[:,1],faces,verts[:,2],lw=1,alpha = 0.3, color="mediumslateblue")
    verts, faces,_,_ = measure.marching_cubes(diff_mat, 0.1)
    ax.plot_trisurf(verts[:,0],verts[:,1],faces,verts[:,2],lw=1,alpha = 1, color="r")
    plt.axis('off')
    plt.savefig(out_string,bbox_inches='tight')

def show_differential_values(input_mat,out_string):
    fig = plt.figure(figsize=(10,10))
    plot_mat = torch.abs(input_mat)
    diff_mat = torch.diff(plot_mat,n=1,dim=0)
    diff_mat = torch.diff(diff_mat,n=1,dim=1)
    diff_mat = torch.diff(diff_mat,n=1,dim=2)
    diff_mat = torch.abs(diff_mat).flatten().detach().numpy()
    ax = fig.add_subplot(212)
    ax.hist(diff_mat,bins=40)
    ax.set_xlim(0.2,0.35)
    ax.set_ylim(0,50)
    ax.set_xlabel("Value")
    ax.set_ylabel("Frequency")
    ax = fig.add_subplot(211)
    ax.set_xlabel("Value")
    ax.set_ylabel("Frequency")
    ax.hist(diff_mat,bins=40)
    fig.suptitle("Values in differential of example molecule")
    plt.savefig(out_string)

def find_indices_from_inf(inference_list,boundary_values):
    list1 = torch.load("/home/eb883/rds/rds-mphil-rkVIP0ZCj0k/ellis/Matrices/val_inds/validationmatindsfinal.pt")
    list2 = torch.load("/home/eb883/rds/rds-mphil-rkVIP0ZCj0k/ellis/Matrices/val_inds/validationmatinds0.pt")
    list3 = torch.load("/home/eb883/rds/rds-mphil-rkVIP0ZCj0k/ellis/Matrices/val_inds/validationmatinds1.pt")
    list4 = torch.load("/home/eb883/rds/rds-mphil-rkVIP0ZCj0k/ellis/Matrices/val_inds/validationmatinds2.pt")
    print("Started!", flush=True)
    lists = [list1,list2,list3,list4]
    lengths = [len(list1),len(list2),len(list3),len(list4)]
    c_lengths = np.cumsum(lengths)
    bad_mols = []
    good_mols = []
    for i, element in enumerate(inference_list):
        if element > boundary_values[0]:
            list_ind = bisect.bisect(c_lengths,i)
            if list_ind != 0:
                index = i-c_lengths[list_ind-1]
            else:
                index = i
            bad_mols.append(lists[list_ind][index])
        if element < boundary_values[1]:
            list_ind = bisect.bisect(c_lengths,i)
            if list_ind != 0:
                index = i-c_lengths[list_ind-1]
            else:
                index = i
            good_mols.append(lists[list_ind][index])
    print(len(good_mols),len(bad_mols))
    torch.save(bad_mols,"Bad_Molecules"+str(boundary_values[0])+".pt")
    torch.save(good_mols,"Good_Molecules"+str(boundary_values[1])+".pt")

def visualise_mol_inf_data(bad_list,good_list):
    fig, axes = plt.subplots(figsize=(10,10),nrows=2,ncols=2,)
    axes = axes.flatten()
    titles = ["Carbon","Nitrogen","Oxygen","Fluorine"]
    counts_good = [[],[],[],[]]
    counts_bad = [[],[],[],[]]
    weight_good = []
    weight_bad = []
    for data in bad_list:
        atom_counts = [0,0,0,0]
        for atom in data:
            atom_counts[atom-6]+=1
        for j, count in enumerate(atom_counts):
            counts_bad[j].append(count)
        weight_bad.append(np.sum(atom_counts))
    for data in good_list:
        atom_counts = [0,0,0,0]
        for atom in data:
            atom_counts[atom-6]+=1
        for j, count in enumerate(atom_counts):
            counts_good[j].append(count)
        weight_good.append(np.sum(atom_counts))
    for i in range(4):
        binSize = np.max(counts_good[i])
        if np.max(counts_bad[i]) > binSize:
            binSize = np.max(counts_bad[i])
        # binSize+=1
        axes[i].set_title(titles[i])
        axes[i].hist([counts_bad[i],counts_good[i]],bins=binSize,label=["Bad","Good"])
        axes[i].set_xlabel("Number of Atom")
        if i == 0:
            axes[i].legend()
        axes[i].set_xticks(np.arange(binSize+1))
    fig.suptitle("Good vs Bad atom compositions comparison")
    plt.savefig("GoodBadCompAtoms.png")
    fig = plt.figure(figsize=(7,7))
    fig.suptitle("Good vs Bad molecule weight comparison")
    axs = fig.add_subplot(111)
    axs.hist([weight_bad,weight_good],bins=9,label=["Bad","Good"])
    axs.set_xlabel("Number of Heavy Atoms")
    plt.savefig("GoodBadCompWeights.png")

def visualise_values(density):
    density = torch.log(density)+13
    density = density/torch.max(density).item()
    fig = plt.figure(figsize=(10,10))
    axs = fig.add_subplot()
    plot_dens = torch.flatten(density).numpy()
    axs.hist(plot_dens,bins=20)
    axs.set_xlabel("Electron Density")
    axs.set_ylabel("Frequency")
    fig.suptitle("Distribution of electron density values in raw data")
    plt.savefig("Density64.png")

#From https://discuss.pytorch.org/t/how-to-sort-tensor-by-given-order/61625/2 #
def inidces_sort(tensor, indices):
    dim1, dim2 = tensor.size()
    sorted_tensor = tensor[torch.arange(dim1).unsqueeze(1).repeat((1, dim2)).flatten(),indices.flatten()].view(dim1, dim2)
    return sorted_tensor

def optimise_rotation(density1,density2):
    dummy_coords = torch.load("/home/eb883/rds/rds-mphil-rkVIP0ZCj0k/ellis/annee/annee/DummyCoords.pt")
    density1 = density1.view(64**3).unsqueeze(0)
    density2 = density2.view(64**3).unsqueeze(0)
    inds1 = torch.sort(density1)[1].repeat(3,1)
    inds2 = torch.sort(density2)[1].repeat(3,1)
    coords1 = inidces_sort(dummy_coords,inds1)
    coords2 = inidces_sort(dummy_coords,inds2).transpose(0,1)
    combine_mat = torch.matmul(coords1,coords2).float()
    U,S,V = torch.linalg.svd(combine_mat)
    R = torch.matmul(V.transpose(0,1),U.transpose(0,1))
    return R
    
def visualise_rotation_optim(input_mat):
    size = torch.sum(input_mat)
    ##PLOTTING STARTS HERE##
    plot_mat = input_mat/size.item()
    plot_mat = plot_mat.detach().numpy()
    fig = plt.figure(figsize=(40,40))
    ax = fig.add_subplot(121,projection='3d')
    verts, faces,_,_ = measure.marching_cubes(plot_mat, 1e-8)
    ax.plot_trisurf(verts[:,0],verts[:,1],faces,verts[:,2],lw=1,alpha = 0.1, color="paleturquoise")
    verts, faces,_,_ = measure.marching_cubes(plot_mat, 1e-7)
    ax.plot_trisurf(verts[:,0],verts[:,1],faces,verts[:,2],lw=1,alpha = 0.3, color="mediumslateblue")
    verts, faces,_,_ = measure.marching_cubes(plot_mat, 1e-5)
    ax.plot_trisurf(verts[:,0],verts[:,1],faces,verts[:,2],lw=1,alpha = 1, color="blueviolet")
    input_mat = input_mat.unsqueeze(0).unsqueeze(0)

def check_dipole_dist(dipole_list):
    fig = plt.figure(figsize=(7,7))
    axs = fig.add_subplot((111))
    axs.hist(dipole_list,bins=10)
    plt.savefig("DipoleDist.png")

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

def avg_pool(input_mat,kernel_size):
    #NOTE: kernel_size has to be an odd number in order to retain the same matrix dimensions
    #as were inputted
    
    pool_layer = nn.AvgPool3d(kernel_size,1,0)
    pad_amount = int((kernel_size-1)/2)
    mat_trans = f.pad(input_mat,(pad_amount,pad_amount,pad_amount,pad_amount,pad_amount,pad_amount),mode="replicate")
    mat_trans=pool_layer(mat_trans)
    return mat_trans

def compare_latent_vectors(input_mat,model,shift,load_path=None):
    if load_path is None:
        vectors = []
        orig_tensors = []
        rots = [[0,0,0],[1,0,0],[2,0,0],[3,0,0],[0,1,0],[0,3,0]]
        for rot in rots:
            tensor_rot1 = torch.rot90(input_mat.unsqueeze(0),k=rot[0],dims=(1,2))
            tensor_rot1 = torch.rot90(tensor_rot1,k=rot[1],dims=(1,3))
            for i in range(0,4):
                tensor_rot2 = torch.rot90(tensor_rot1,k=i,dims=(2,3)).unsqueeze(0)
                tensor = torch.log10(tensor_rot2)
                tensor = tensor+shift
                tensor = tensor/torch.max(tensor)
                orig_tensors.append(tensor)
                mu, logvar, _ = model.encode(tensor)
                app_tensor = torch.cat((mu,logvar),1)[0]
                vectors.append(app_tensor/app_tensor.norm())
        torch.save(vectors,"LatentVectors.pt")
    else:
        vectors = torch.load(load_path)
    print("Getting Sims...")
    sims = torch.zeros(24,24)
    tsims = torch.zeros(24,24)
    for i, tensor in enumerate(vectors):
        for j, tensor2 in enumerate(vectors):
            sims[i][j] = torch.dot(tensor,tensor2)
    for i, tensor in enumerate(orig_tensors):
        for j, tensor2 in enumerate(orig_tensors):
            tsims[i][j] = torch.sum(torch.abs(tensor-tensor2))
    print(torch.mean(sims))
    sims = sims.detach().numpy()
    fig, ax = plt.subplots()
    im = ax.imshow(sims)
    ax.figure.colorbar(im,ax=ax)
    ax.set_xlabel("Rotated Input Tensor Index")
    ax.set_ylabel("Rotated Input Tensor Index")
    fig.suptitle("Comparison of latent vectors of rotated tensors")
    plt.savefig("LatentVectors.png")
    print(torch.mean(tsims))
    tsims = tsims.detach().numpy()
    fig, ax = plt.subplots()
    im = ax.imshow(tsims)
    ax.figure.colorbar(im,ax=ax)
    ax.set_xlabel("Rotated Input Tensor Index")
    ax.set_ylabel("Rotated Input Tensor Index")
    fig.suptitle("Comparison of original tensors")
    plt.savefig("RotatedTensors.png")

def reconstructed_values_distribution(orig_mat,recon_mat,out_string):
    orig_mat = torch.log(orig_mat)
    orig_mat = orig_mat+13
    orig_mat = orig_mat/torch.max(orig_mat)
    recon_mat = torch.log(recon_mat)
    recon_mat = recon_mat+13
    recon_mat = recon_mat/torch.max(recon_mat)
    plot_mat = orig_mat.view(64**3).cpu().detach().numpy()
    fig = plt.figure(figsize=(12,12))
    ax = fig.add_subplot(111)
    model_mat = recon_mat.view(64**3).cpu().detach().numpy()
    xs = np.linspace(np.min(plot_mat),np.max(plot_mat),2000)
    error = [i*0.1 for i in xs]
    ax.scatter(model_mat,plot_mat,linewidths=0.1)
    ax.plot(xs,xs,c="r",ls="--")
    plt.fill_between(xs,xs+error,xs-error,edgecolor="#ff7f0e",facecolor="#ff7f0e",alpha=0.4)
    ax.set_xlabel("ANNEE Reconstruction",fontsize=16)
    ax.set_ylabel("QM9 Data",fontsize=16)
    fig.suptitle("Reconstructed against Original Electron Density Before workup",fontsize=24)
    plt.savefig(out_string)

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
#VISUALISE DENSITY#
model = LogVAE(in_channels=1,latent_dim=256,kld_weight=0.005,mat_dim=64,hidden_dims=[32,64,128,256,512,256],activation_function=nn.LeakyReLU(),pool_kernel_dims=[7])
index = 24
val_path = Path("/home/eb883/rds/rds-mphil-rkVIP0ZCj0k/ellis/Matrices_64/val_data")
dataset = EDDataset(val_path)
#Searches the dataset for the correct molecule#
for i, data in enumerate(dataset):
    if i == index:
        load_mat = data.float()
        break
# mats = torch.load("/home/eb883/rds/rds-mphil-rkVIP0ZCj0k/ellis/scdp/PredictedEDs.pt",map_location="cpu")
# sizes = torch.load("/home/eb883/rds/rds-mphil-rkVIP0ZCj0k/ellis/scdp/EDDims.pt",map_location="cpu")

# mat1 = mats[0:sizes[0][0]*sizes[0][1]*sizes[0][2]].view((sizes[0][0],sizes[0][1],sizes[0][2]))
# mats = torch.load("/home/eb883/rds/rds-mphil-rkVIP0ZCj0k/ellis/scdp/QM9EDs.pt",map_location="cpu")
# mat2 = mats[0:sizes[0][0]*sizes[0][1]*sizes[0][2]].view((sizes[0][0],sizes[0][1],sizes[0][2]))
# mat2 = preprocess_single_mat(mat2,999)
# mat1 = preprocess_single_mat(mat1,999)
# mat2 = mats[sizes[0][0]*sizes[0][1]*sizes[0][2]:(sizes[1][0]*sizes[1][1]*sizes[1][2]+sizes[0][0]*sizes[0][1]*sizes[0][2])].view((sizes[1][0],sizes[1][1],sizes[1][2]))

model.load_state_dict(torch.load("model.pt", weights_only=True,map_location="cpu"))
model.eval()
# generate_random_molecules(model,15,13)
# show_density_reconstruction_log_line(load_mat,model,"ThesisEDLine.png",13,95000,400)
# seb_visualisation(load_mat,model,"ThesisED",13)
save_reconstructed_density(load_mat,model,13)
show_density_reconstruction(torch.load("QM9Density.pt"),torch.load("ReconstructedDensity.pt"),"ED"+str(index)+".png")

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

#DIPOLE CHECKING#
# x = torch.load("dipoles.pt",map_location=torch.device("cpu"))
# dipole_list_one = [(i[0][0])*56 for i in x if i[0][0]!=0] #*29.5564
# dipole_list_two = [i[1]*56 for i in x if i[0][0]!=0]
# compare_dipoles(dipole_list_one,dipole_list_two)

#DIPOLE DISTRIBUTION CHECKS#
# dipole_list = torch.tensor(torch.load("/home/eb883/rds/rds-mphil-rkVIP0ZCj0k/ellis/annee/annee/scripts/dipole/dipole_moments.pt"))
# dipole_list = dipole_list/torch.max(dipole_list)
# dipole_list = torch.pow(dipole_list,1/2)
# check_dipole_dist(dipole_list)


#CHECK DIPOLE MODEL#
# calc_dipoles = torch.load("dipoles.pt",map_location="cpu")
# true_dipoles = torch.load("/home/eb883/rds/rds-mphil-rkVIP0ZCj0k/ellis/annee/annee/scripts/dipole/ValDipolesInOrder.pt")
# calc_dipoles = [x.numpy()[0]*29.5564 for x in calc_dipoles]
# true_dipoles = [x for i,x in enumerate(true_dipoles) if i < 20080]
# print(len(calc_dipoles))
# print(len(true_dipoles))
# print(calc_dipoles[0])
# print(true_dipoles[0])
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

#FIND MOLECULES FROM INFERENCE VALUES#
# inference_list = torch.load("/home/eb883/rds/rds-mphil-rkVIP0ZCj0k/ellis/annee/annee/runs/2048/InferenceData/inference_full.pt")
# find_indices_from_inf(inference_list,[39,21])

#VISUALISE THE ABOVE#
# good_list = torch.load("/home/eb883/rds/rds-mphil-rkVIP0ZCj0k/ellis/annee/annee/runs/2048/Mol_Data_Good.pt")
# bad_list = torch.load("/home/eb883/rds/rds-mphil-rkVIP0ZCj0k/ellis/annee/annee/runs/2048/Mol_Data_Bad.pt")
# visualise_mol_inf_data(bad_list,good_list)

#VISUALISE LOGGED DENSITY#
# x = torch.load("/home/eb883/rds/rds-mphil-rkVIP0ZCj0k/ellis/Matrices_64/train_data/trainmats12.pt")[233]
# visualise_values(x)

#SHOW ONE MOLECULE#
# x = torch.load("/home/eb883/rds/rds-mphil-rkVIP0ZCj0k/ellis/Matrices_64/train_data/trainmats0.pt")[23]
# draw_molecule(x)

#CHECK SVD METHOD#
# x = torch.load("/home/eb883/rds/rds-mphil-rkVIP0ZCj0k/ellis/Matrices_64/train_data/trainmats11.pt")[0].unsqueeze(0)
# y = rotate_batch(x,torch.tensor(0.5),torch.tensor(0),torch.tensor(0),1,"cpu").squeeze(0)
# R = optimise_rotation(y,x)
# if torch.linalg.det(R) < 0:
#     print("Swapped")
#     R[0][2]*=-1
#     R[1][2]*=-1
#     R[2][2]*=-1
# R = f.pad(R,(0,1,0,0)).unsqueeze(0).repeat(1,1,1)
# print(R)
# norm_grid = f.affine_grid(R,y.unsqueeze(0).unsqueeze(0).size(),align_corners=False)
# z = f.grid_sample(y.unsqueeze(0).unsqueeze(0).float(),norm_grid.float(),mode='bilinear',align_corners=False,padding_mode="border").squeeze(0).squeeze(0)
# draw_molecule(x.squeeze(0),"PreRotation.png")
# draw_molecule(z,"AfterRotation.png")