import torch
import numpy as np
from matplotlib import pyplot as plt

# inf4 = torch.load("/home/eb883/rds/rds-mphil-rkVIP0ZCj0k/ellis/annee/annee/runs/Inverse/inference_samebase_inverse.pt",map_location="cpu")
# inf1 = torch.load("/home/eb883/rds/rds-mphil-rkVIP0ZCj0k/ellis/annee/annee/runs/Finale52/inference_samebase_finale52.pt",map_location="cpu")
inf2 = torch.load("/home/eb883/rds/rds-mphil-rkVIP0ZCj0k/ellis/annee/annee/runs/Finale52/inference_testset.pt",map_location="cpu")
# inf5 = torch.load("/home/eb883/rds/rds-mphil-rkVIP0ZCj0k/ellis/annee/annee/runs/NoShift/inference_samebase_noshift.pt",map_location="cpu")
# inf3 = torch.load("/home/eb883/rds/rds-mphil-rkVIP0ZCj0k/ellis/annee/annee/runs/Finale52/inference_samebase_finale52.pt",map_location="cpu")
inf2 = [i for i in inf2 if i > 0]
inf_list = [inf2]
lens = [len(i) for i in inf_list]
length = np.min(lens)
bins = 20
mean_colours = ["b","y","g","r","purple"]
labels = ["Test Set","Test"]
height = 10000

inf_list = [[100-inf[i] for i in range(length)] for inf in inf_list]

def plot_inf(inf_list,name,title):

    fig = plt.figure(figsize = (10,7))
    ax = fig.add_subplot()
    plt.ylabel("Frequency")
    plt.xlabel("Reconstruction Accuracy / %")
    ys = np.arange(height)
    mean_list = [np.full(height,np.mean(inf)) for inf in inf_list]
    print(mean_list)
    ax.hist(inf_list,bins=bins,label=labels)
    for i, means in enumerate(mean_list):
        ax.plot(means,ys,label=labels[i]+" (mean)",color=mean_colours[i],ls="--")
    plt.xlim(90,98)
    plt.ylim(0,height)
    plt.legend(loc="upper left")
    plt.title(title)
    plt.savefig(name)

name = "InferenceCompTest"
title = "Test Set Accuracy"

plot_inf(inf_list,name,title)