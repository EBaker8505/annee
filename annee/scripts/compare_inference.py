import torch
import numpy as np
from matplotlib import pyplot as plt

inf4 = torch.load("/home/eb883/rds/rds-mphil-rkVIP0ZCj0k/ellis/annee/annee/runs/2048/InferenceData/inference_2nd.pt")
inf3 = torch.load("/home/eb883/rds/rds-mphil-rkVIP0ZCj0k/ellis/annee/annee/runs/1024/inference_2nd.pt")
inf2 = torch.load("/home/eb883/rds/rds-mphil-rkVIP0ZCj0k/ellis/annee/annee/runs/512/inference.pt")
inf5 = torch.load("/home/eb883/rds/rds-mphil-rkVIP0ZCj0k/ellis/annee/annee/runs/3600/inference.pt")
inf1 = torch.load("/home/eb883/rds/rds-mphil-rkVIP0ZCj0k/ellis/annee/annee/runs/Sqrt/inference.pt")

inf_list = [inf1,inf2,inf3,inf4,inf5]
lens = [len(i) for i in inf_list]
length = np.min(lens)
bins = 5
mean_colours = ["b","y","g","r","purple"]
labels = ["256","512","1024","2048","3600"]
height = 4000

inf_list = [[100-inf[i] for i in range(length)] for inf in inf_list]

def plot_inf(inf_list,name,title):

    fig = plt.figure()
    ax = fig.add_subplot()
    plt.ylabel("Frequency")
    plt.xlabel("Reconstruction Accuracy / %")
    ys = np.arange(height)
    mean_list = [np.full(height,np.mean(inf)) for inf in inf_list]
    print(mean_list)
    ax.hist(inf_list,bins=bins,label=labels)
    for i, means in enumerate(mean_list):
        ax.plot(means,ys,label=labels[i]+" (mean)",color=mean_colours[i])

    plt.ylim(0,height)
    plt.legend()
    plt.title(title)
    plt.savefig(name)

name = "InferenceCompFull"
title = "Comparison of Latent Space Sizes"

plot_inf(inf_list,name,title)