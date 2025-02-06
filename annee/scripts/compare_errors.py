import torch
import numpy as np
from matplotlib import pyplot as plt
from pathlib import Path

def relative_errors():
    input_path = Path("/home/eb883/rds/rds-mphil-rkVIP0ZCj0k/ellis/annee/annee/runs/2048/ErrorData/RelativeErrors")
    xs = [9,8,7,6,5,4]
    fig = plt.figure(figsize=(15,6))
    ax1 = fig.add_subplot(131)
    ax2 = fig.add_subplot(132)
    ax3 = fig.add_subplot(133)
    for i, file in enumerate(input_path.iterdir()):
        ys = torch.load(file)
        ax1.plot(xs,ys,label=file.name.split("s")[1].split(".")[0])
        ax2.plot(xs,ys,label="_")
        ax3.plot(xs,ys,label="_")
    ax2.set_ylim(0,0.25e6)
    ax2.set_xlim(3.8,4.8)
    ax3.set_ylim(1.75e6,2e6)
    ax3.set_xlim(5,7)
    ax3.set_ylim(0,0.25e6)
    ax2.ticklabel_format(axis="y",scilimits=(6,6))
    ax3.ticklabel_format(axis="y",scilimits=(6,6))
    fig.suptitle("Comparison Of Error Locations in Good/Bad performing molecules")
    fig.legend()
    ax1.set_ylabel("Relative Error / %")
    ax1.set_xlabel("-log(ED)")
    ax2.set_xlabel("-log(ED)")
    ax3.set_xlabel("-log(ED)")
    plt.savefig("/home/eb883/rds/rds-mphil-rkVIP0ZCj0k/ellis/annee/annee/runs/2048/Figures/RelativeErrorComp")

def absolute_errors():
    input_path = Path("/home/eb883/rds/rds-mphil-rkVIP0ZCj0k/ellis/annee/annee/runs/2048/ErrorData/AbsoluteErrors")
    xs = [9,8,7,6,5,4]
    fig = plt.figure(figsize=(15,6))
    ax1 = fig.add_subplot(131)
    ax2 = fig.add_subplot(132)
    ax3 = fig.add_subplot(133)
    for i, file in enumerate(input_path.iterdir()):
        ys = torch.load(file)
        ys = [j*100 for j in ys]
        ax1.plot(xs,ys,label=file.name.split("s")[2].split(".")[0])
        ax2.plot(xs,ys,label="_")
        ax3.plot(xs,ys,label="_")
    ax2.set_ylim(0,2)
    ax2.set_xlim(6.5,8)
    ax3.set_ylim(0,2)
    ax3.set_xlim(8,9.5)
    fig.suptitle("Comparison Of Error Locations in Good/Bad performing molecules")
    fig.legend()
    ax1.set_ylabel("Absolute Error / %")
    ax1.set_xlabel("-log(ED)")
    ax2.set_xlabel("-log(ED)")
    ax3.set_xlabel("-log(ED)")
    plt.savefig("/home/eb883/rds/rds-mphil-rkVIP0ZCj0k/ellis/annee/annee/runs/2048/Figures/AbsoluteErrorComp")

absolute_errors()