import argparse,json
from pathlib import Path
import numpy as np
from retarget.utils.BVH import load
parser=argparse.ArgumentParser();parser.add_argument('workspace');args=parser.parse_args()
p=Path(args.workspace);name='dataset-1_walk_normal_001';a,names,_=load(str(p/'prepared'/(name+'.bvh')),ground_feet=False)
data=np.load(p/'results'/name/'motion.npz');target_names=[x for x in names if x!='Chest'];feet=[i for i,n in enumerate(names) if 'Foot' in n or 'Toes' in n];target_feet=[i for i,n in enumerate(target_names) if 'Foot' in n or 'Toes' in n]
floor=float(np.percentile(data['source'][:,:,1].min(1),5));height=float(np.ptp(a.rest_pose[:,1]))
result={'assumption':'shared source-derived ground plane; descriptive diagnostic, not paired retarget accuracy','source_ground_estimate':floor,'source_rest_height':height,
'source_median_lowest_foot_height_percent':float(np.median(data['source'][:,feet,1].min(1)-floor)*100/height),
'retarget_median_lowest_foot_height_percent':float(np.median(data['retargeted'][:,target_feet,1].min(1)-floor)*100/height)}
(p/'results/ground_diagnostic.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
