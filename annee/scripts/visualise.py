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

def show_density(input_mat):
    input_mat = input_mat.detach().numpy()
    fig = plt.figure(figsize=(40,40))
    ax = fig.add_subplot(221,projection='3d')
    verts, faces,_,_ = measure.marching_cubes(input_mat, 1, spacing=(0.1,0.1,0.1))
    ax.plot_trisurf(verts[:,0],verts[:,1],faces,verts[:,2],lw=1,alpha = 0.7)
    plt.axis('off')
    input_mat = np.rot90(input_mat, 1, axes=(0,1))
    ax = fig.add_subplot(222,projection='3d')
    verts, faces,_,_ = measure.marching_cubes(input_mat, 1, spacing=(0.1,0.1,0.1))
    ax.plot_trisurf(verts[:,0],verts[:,1],faces,verts[:,2],lw=1,alpha = 0.7)
    plt.axis('off')
    input_mat = np.rot90(input_mat, 1, axes=(0,2))
    ax = fig.add_subplot(223,projection='3d')
    verts, faces,_,_ = measure.marching_cubes(input_mat, 1, spacing=(0.1,0.1,0.1))
    ax.plot_trisurf(verts[:,0],verts[:,1],faces,verts[:,2],lw=1,alpha = 0.7)
    plt.axis('off')
    input_mat = np.rot90(input_mat, 1, axes=(1,2))
    ax = fig.add_subplot(224,projection='3d')
    verts, faces,_,_ = measure.marching_cubes(input_mat, 1, spacing=(0.1,0.1,0.1))
    ax.plot_trisurf(verts[:,0],verts[:,1],faces,verts[:,2],lw=1,alpha = 0.7)
    plt.axis('off')
    plt.savefig("ExampleEDNonRot.png",bbox_inches='tight')

def show_density_randn(input_mat):
    pad_dims = [0,0,0,0,0,0]
    dims = input_mat.size()
    for i, dim in enumerate(dims):
        pad_dims[2*i] = math.ceil((128-dim)/2) 
        pad_dims[2*i+1] = math.floor((128-dim)/2)
        pad_dims.reverse()   
    input_mat = f.pad(input_mat, tuple(pad_dims))
    input_mat = input_mat.detach().numpy()
    theta = random.randint(0,360)
    psi = random.randint(0,360)
    phi = random.randint(0,360)
    plot_mat = rotate(input_mat, theta, (1,0), reshape=False)
    plot_mat = rotate(plot_mat, phi, (2,0), reshape=False)
    plot_mat = rotate(plot_mat, psi, (2,1), reshape=False)
    fig = plt.figure(figsize=(40,40))
    ax = fig.add_subplot(122,projection='3d')
    verts, faces,_,_ = measure.marching_cubes(plot_mat, 1, spacing=(0.01,0.01,0.01))
    ax.plot_trisurf(verts[:,0],verts[:,1],faces,verts[:,2],lw=1,alpha = 0.7)
    plt.axis('off')
    plt.savefig("ExampleED.png",bbox_inches='tight')
show_density_randn(torch.load("/home/eb883/rds/rds-mphil-rkVIP0ZCj0k/ellis/Matrices/0000matrices.pt")[0])
#show_density(torch.load("/home/eb883/rds/rds-mphil-rkVIP0ZCj0k/ellis/Matrices/0000matrices.pt")[0])