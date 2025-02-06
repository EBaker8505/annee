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
from model_64 import LogVAE
from dipole.dipole_model import DipoleNN
from scdp.data.dataset import LmdbDataset
import lz4.frame
from train import rotate_batch
import pickle
from scipy.misc import derivative
from torch.optim.lr_scheduler import ExponentialLR
from dataset import EDDataset
import bisect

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

def show_density_reconstruction(input_mat, model, out_string):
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
    input_mat = torch.tensor(input_mat).unsqueeze(0)
    output, _, _, _ = model(input_mat)
    size = torch.sum(output)
    output = output/size.item()
    model_mat = output[0][0].detach().numpy()
    ax = fig.add_subplot(122,projection='3d')
    verts, faces,_,_ = measure.marching_cubes(model_mat, 1e-8)
    ax.plot_trisurf(verts[:,0],verts[:,1],faces,verts[:,2],lw=1,alpha = 0.1, color="paleturquoise")
    verts, faces,_,_ = measure.marching_cubes(model_mat, 1e-7)
    ax.plot_trisurf(verts[:,0],verts[:,1],faces,verts[:,2],lw=1,alpha = 0.3, color="mediumslateblue")
    verts, faces,_,_ = measure.marching_cubes(model_mat, 1e-5)
    ax.plot_trisurf(verts[:,0],verts[:,1],faces,verts[:,2],lw=1,alpha = 1, color="blueviolet")
    plt.axis('off')
    plt.savefig(out_string,bbox_inches='tight')

def show_density_reconstruction_log(input_mat, model, out_string, shift):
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
    input_mat = torch.tensor(input_mat).unsqueeze(0)
    output, _, _, _ = model(input_mat)
    output = output-shift
    output = torch.pow(10,output)
    size = torch.sum(output)
    output = output/size.item()
    model_mat = output[0][0].detach().numpy()
    ax = fig.add_subplot(122,projection='3d')
    print(np.max(model_mat))
    print(np.min(model_mat))
    # verts, faces,_,_ = measure.marching_cubes(model_mat, 1e-10)
    # ax.plot_trisurf(verts[:,0],verts[:,1],faces,verts[:,2],lw=1,alpha = 0.1, color="paleturquoise")
    verts, faces,_,_ = measure.marching_cubes(model_mat, 5e-6)
    ax.plot_trisurf(verts[:,0],verts[:,1],faces,verts[:,2],lw=1,alpha = 0.3, color="mediumslateblue")
    # verts, faces,_,_ = measure.marching_cubes(model_mat, 1e-5)
    # ax.plot_trisurf(verts[:,0],verts[:,1],faces,verts[:,2],lw=1,alpha = 1, color="blueviolet")
    print(np.sum(np.abs(np.subtract(plot_mat,model_mat))))
    plt.axis('off')
    plt.savefig(out_string,bbox_inches='tight')

def draw_molecule(input_mat):
    size = torch.sum(input_mat)
    # ##PLOTTING STARTS HERE##
    plot_mat = input_mat/size.item()
    plot_mat = plot_mat.detach().numpy()
    fig = plt.figure(figsize=(40,40))
    ax = fig.add_subplot(111,projection='3d')
    verts, faces,_,_ = measure.marching_cubes(plot_mat, 1e-8)
    ax.plot_trisurf(verts[:,0],verts[:,1],faces,verts[:,2],lw=1,alpha = 0.1, color="paleturquoise")
    verts, faces,_,_ = measure.marching_cubes(plot_mat, 1e-7)
    ax.plot_trisurf(verts[:,0],verts[:,1],faces,verts[:,2],lw=1,alpha = 0.3, color="mediumslateblue")
    verts, faces,_,_ = measure.marching_cubes(plot_mat, 2e-5)
    ax.plot_trisurf(verts[:,0],verts[:,1],faces,verts[:,2],lw=1,alpha = 1, color="blueviolet")
    plt.axis('off')
    plt.savefig("NewMolecules.png",bbox_inches="tight")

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
    # density = torch.log(density)+13
    fig = plt.figure(figsize=(10,10))
    axs = fig.add_subplot()
    plot_dens = torch.flatten(density).numpy()
    axs.hist(plot_dens,bins=20)
    axs.set_xlabel("Electron Density")
    axs.set_ylabel("Frequency")
    fig.suptitle("Distribution of electron density values in raw data")
    plt.savefig("Density64.png")
#VISUALISE DENSITY#
# model = LogVAE(in_channels=1,latent_dim=1024,kld_weight=0.005,mat_dim=64,hidden_dims=[16, 32, 64, 128, 256],input_shift = 13)
# index = 200
# val_path = Path("/home/eb883/rds/rds-mphil-rkVIP0ZCj0k/ellis/Matrices_64/val_data")
# dataset = EDDataset(val_path)
# #Searches the dataset for the correct molecule#
# for i, data in enumerate(dataset):
#     if i == index:
#         load_mat = data
#         break
# model.load_state_dict(torch.load("model.pt", weights_only=True, map_location=torch.device('cpu')))
# model.eval()
# show_density_reconstruction_log(load_mat,model,"ExampleEDTrainCentre.png",13)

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

#FIND MOLECULES FROM INFERENCE VALUES#
# inference_list = torch.load("/home/eb883/rds/rds-mphil-rkVIP0ZCj0k/ellis/annee/annee/runs/2048/InferenceData/inference_full.pt")
# find_indices_from_inf(inference_list,[39,21])

#VISUALISE THE ABOVE#
# good_list = torch.load("/home/eb883/rds/rds-mphil-rkVIP0ZCj0k/ellis/annee/annee/runs/2048/Mol_Data_Good.pt")
# bad_list = torch.load("/home/eb883/rds/rds-mphil-rkVIP0ZCj0k/ellis/annee/annee/runs/2048/Mol_Data_Bad.pt")
# visualise_mol_inf_data(bad_list,good_list)

#VISUALISE LOGGED DENSITY#
x = torch.load("/home/eb883/rds/rds-mphil-rkVIP0ZCj0k/ellis/Matrices_64/train_data/trainmats1.pt")[23]
visualise_values(x)

#SHOW ONE MOLECULE#
# x = torch.load("/home/eb883/rds/rds-mphil-rkVIP0ZCj0k/ellis/Matrices_64/train_data/trainmats0.pt")[23]
# draw_molecule(x)