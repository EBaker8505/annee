import torch
from pathlib import Path
from annee.annee.scripts.lmdbdataset import LmdbDataset
import numpy
from train_log import rotate_batch
array = []

mat_path = Path("/rds/project/rds-rkVIP0ZCj0k/ellis/Matrices_64/test_data")
ind_path = Path("/rds/project/rds-rkVIP0ZCj0k/ellis/Matrices_64/test_inds")
princ_axes = torch.load("/rds/project/rds-rkVIP0ZCj0k/ellis/Matrices_64/princ_axes.pt")
def get_princ_axis(atomic_data):
    coord = numpy.array(atomic_data, float)
    # compute geometric center
    center = numpy.mean(coord, 0)
    # center with geometric center
    coord = coord - center
    # compute principal axis matrix
    inertia = numpy.dot(coord.transpose(), coord)
    e_values, e_vectors = numpy.linalg.eig(inertia)
    # warning eigen values are not necessary ordered!
    # http://docs.scipy.org/doc/numpy/reference/generated/numpy.linalg.eig.html
    #--------------------------------------------------------------------------
    # order eigen values (and eigen vectors)
    #
    # axis1 is the principal axis with the biggest eigen value (eval1)
    # axis2 is the principal axis with the second biggest eigen value (eval2)
    # axis3 is the principal axis with the smallest eigen value (eval3)
    #--------------------------------------------------------------------------
    order = numpy.argsort(e_values)
    eval3, eval2, eval1 = e_values[order]
    axis3, axis2, axis1 = e_vectors[:, order].transpose()

    #--------------------------------------------------------------------------
    # center axes to the geometric center of the molecule
    # and rescale them by order of eigen values
    #--------------------------------------------------------------------------
    # the large vector is the first principal axis
    axis1 = torch.from_numpy(axis1).float()
    return axis1


# for data_path in sorted(data_paths.iterdir()):
#     if data_path.name.split(".")[-1] == "lmdb":
#         dataset = LmdbDataset(data_path)
#         for data in dataset:
#             princaxis = get_princ_axis(data.coords)
#             array.append(princaxis)
#     torch.save(array,out_path)

for mat_file, ind_file in zip(sorted(mat_path.iterdir()),sorted(ind_path.iterdir())):
    mats = torch.load(mat_file,map_location="cpu")
    mat_list = []
    inds = torch.load(ind_file,map_location="cpu")
    for index, mat in zip(inds,mats):
        mat = mat.to("cuda")
        axis = princ_axes[index].to("cuda")
        theta = torch.acos(torch.dot(axis,torch.tensor([1,0,0],dtype=torch.float32).to("cuda"))).to("cuda")
        psi = torch.acos(torch.dot(axis,torch.tensor([0,1,0],dtype=torch.float32).to("cuda"))).to("cuda")
        phi = torch.acos(torch.dot(axis,torch.tensor([0,0,1],dtype=torch.float32).to("cuda"))).to("cuda")
        matrix = rotate_batch(mat.unsqueeze(0),theta,psi,phi,1,"cuda").squeeze(0).to("cpu")
        mat_list.append(matrix)
        del mat
        del matrix
        del theta
        del phi
        del psi
        del axis
    torch.save(mat_list,mat_file)
    print("SAVED",flush=True)
    print(mat_file.name)
    del mat_list
    del inds

