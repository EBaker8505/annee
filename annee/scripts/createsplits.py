import numpy as np
import json
for i in range(50):
    indices = np.arange(i*200,(i+1)*200)
    np.random.shuffle(indices)
    save_dict = {'train':[],'test':[],'validation':[]}
    save_dict['train'] = indices[0:160].tolist()
    save_dict['test'] = indices[160:180].tolist()
    save_dict['validation'] = indices[180:200].tolist()
    json_object = json.dumps(save_dict, indent=4)
    with open("/home/eb883/rds/rds-mphil-rkVIP0ZCj0k/ellis/annee/annee/data/datasplits10/datasplits"+str(i)+".json", "w") as file:
        file.write(json_object)