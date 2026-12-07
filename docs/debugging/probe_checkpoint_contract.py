"""Diagnostic ablations, NOT model selection or validation."""
import json
from pathlib import Path
import numpy as np
import torch
from retarget.model import TransformerAutoEncoder
from retarget.tokenizer import Tokenizer
from retarget.utils.BVH import load
from retarget.utils.Animation import fk_for_batch
from retarget.utils.Quaternions import quat_2_rotmat

torch.set_num_threads(8)
p=Path('/work'); config=json.loads((p/'resolved_model_config.json').read_text())
state=torch.load('models/local/good-wave-692_best_model.pt',map_location='cpu',weights_only=True)
records=[]
for heads in (1,2,4,8,16):
    config['encoder']['nhead']=config['decoder']['nhead']=heads
    model=TransformerAutoEncoder.build_from_config(config).cuda().eval();model.load_state_dict(state,strict=True)
    tok=Tokenizer(model.feature_list);tok.to('cuda')
    for path in sorted((p/'processed_preserved').glob('*.bvh')):
        a,_,_=load(str(path),ground_feet=False)
        for variant in (('legacy','column_input') if heads==8 else ('legacy',)):
            x=tok.encode(a)
            if variant=='column_input':
                matrices=np.stack([quat_2_rotmat(q) for q in a.rotations.qs])
                columns=matrices.transpose(0,1,3,2)[:,:,:2,:].reshape(-1,6)
                x.batch.x[:,:6]=torch.tensor(columns,device='cuda',dtype=torch.float32)
            with torch.inference_mode():d,r,_,_=model(x.batch.x,x.batch.pos,x.batch.edge_index,mask=x.mask)
            fk,_=fk_for_batch(x.batch.clone().cpu(),d.cpu(),quater=False,rotations_fmt='d6',device='cpu')
            fk=(fk-fk[:,:1]).numpy()
            err=np.linalg.norm(fk-(a.positions-a.positions[:,:1]),axis=-1).mean()
            records.append(dict(heads=heads,variant=variant,clip=path.name,error_percent_height=float(100*err/np.ptp(a.rest_pose[:,1]))))
print(json.dumps(records,indent=2));(p/'fork_audit/checkpoint_ablations.json').write_text(json.dumps(records,indent=2))
