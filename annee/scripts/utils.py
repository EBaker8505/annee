import torch
import numpy as np
def dipole(electron_density, grid_space):
    # dipole = torch.zeros(3)
    # for i, x in enumerate(electron_density):
    #     for j, y in enumerate(x):
    #         for k, z in enumerate(y):
    #             dipole[0]+=grid_space[0]*(64-i)*z
    #             dipole[1]+=grid_space[1]*(64-j)*z
    #             dipole[2]+=grid_space[2]*(64-k)*z
    # print("Fin")
    dipole1 = torch.zeros(3)
    for i, x in enumerate(electron_density):
        dipole1[0]+=(64-i)*torch.sum(x)
    for i, x in enumerate(electron_density[:]):
        dipole1[1]+=(64-i)*torch.sum(x)
    for i, x in enumerate(electron_density[:][:]):
        dipole1[2]+=(64-i)*torch.sum(x)
    return [dipole1,dipole]
electron_density = torch.load("/home/eb883/rds/rds-mphil-rkVIP0ZCj0k/ellis/annee/annee/matrix/0123matrices.pt")[0]
grid_space = [1,1,1]
print(dipole(electron_density,grid_space))