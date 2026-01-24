import numpy as np
import json
indices = np.arange(0,100000)
np.random.shuffle(indices)
save_dict = {'train':[],'test':[],'validation':[]}
save_dict['train'] = indices[0:80000].tolist()
save_dict['test'] = indices[80000:90000].tolist()
save_dict['validation'] = indices[90000:100000].tolist()
json_object = json.dumps(save_dict, indent=4)
with open("/home/eb883/rds/rds-mphil-rkVIP0ZCj0k/ellis/annee/annee/data/datasplits/datasplits.json", "w") as file:
    file.write(json_object)