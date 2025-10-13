import torch
from matplotlib import pyplot as plt
latent_dims = torch.tensor([1024,512,256,128,64,32])

metric_locs = ["/home/eb883/rds/rds-mphil-rkVIP0ZCj0k/ellis/annee/annee/runs/Latent1024/inference_metrics.pt",
               "/home/eb883/rds/rds-mphil-rkVIP0ZCj0k/ellis/annee/annee/runs/Latent512/inference_metrics.pt",
               "/home/eb883/rds/rds-mphil-rkVIP0ZCj0k/ellis/annee/annee/runs/Latent256/inference_metrics.pt",
               "/home/eb883/rds/rds-mphil-rkVIP0ZCj0k/ellis/annee/annee/runs/Latent128/inference_metrics.pt",
               "/home/eb883/rds/rds-mphil-rkVIP0ZCj0k/ellis/annee/annee/runs/Latent64/inference_metrics.pt",
               "/home/eb883/rds/rds-mphil-rkVIP0ZCj0k/ellis/annee/annee/runs/Latent32/inference_metrics.pt"]

psnr_list = torch.zeros(len(metric_locs))
ssim_list = torch.zeros(len(metric_locs))
psnr_error_list = torch.zeros(len(metric_locs))
ssim_error_list = torch.zeros(len(metric_locs))

for i, metric_loc in enumerate(metric_locs):
    psnr_vals = []
    ssim_vals = []
    metric_list = torch.load(metric_loc)
    for element in metric_list:
        psnr_vals.append(element["psnr"])
        ssim_vals.append(element["ssim"])
    psnr_list[i] = torch.mean(torch.tensor(psnr_vals))
    ssim_list[i] = torch.mean(torch.tensor(ssim_vals))
    psnr_error_list[i] = torch.std(torch.tensor(psnr_vals))
    ssim_error_list[i] = torch.std(torch.tensor(ssim_vals))

fig = plt.figure(figsize=(8,5))
axs = fig.subplots()
axs2 = axs.twinx()
axs.plot(torch.log(latent_dims),psnr_list,c="black",lw=0.5)
axs2.plot(torch.log(latent_dims),ssim_list,c="red",lw=0.5)
axs.errorbar(torch.log(latent_dims),psnr_list,yerr=psnr_error_list,marker="s",c="black",label="PSNR",capsize=5,lw=1)
axs2.errorbar(torch.log(latent_dims),ssim_list,yerr=ssim_error_list,marker="o",c="red",label="SSIM",capsize=5,lw=1)#
print(psnr_list)
print(ssim_list)
axs.set_xlabel("Latent Dimension (log scale)")
axs.set_ylabel("PSNR Score")
axs2.set_ylabel("SSIM Score",c="red")
axs2.tick_params(axis='y', labelcolor="red")
fig.legend()
axs.set_xticks(torch.log(latent_dims),["1024","512","256","128","64","32"])
plt.savefig("LatentSpaceComp.png")
