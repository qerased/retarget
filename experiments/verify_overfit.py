"""Reload a saved checkpoint and validate metrics and BVH with an independent reader."""
import argparse,json
from pathlib import Path
import numpy as np
import torch,bvhio
from retarget.model import TransformerAutoEncoder
from retarget.pipeline import _retarget_animation_with_model
from retarget.tokenizer import Tokenizer
from retarget.utils.BVH import load
p=argparse.ArgumentParser();p.add_argument('directory');args=p.parse_args();out=Path(args.directory)
torch.set_num_threads(8)
cfg=json.loads((out/'config.json').read_text());ck=torch.load(out/'best.pt',map_location='cpu',weights_only=True)
a,names,meta=load(cfg['input'],ground_feet=False)
m=TransformerAutoEncoder.build_from_config(ck['config']).cuda().eval();m.load_state_dict(ck['model'],strict=True)
tok=Tokenizer(m.feature_list);tok.to('cuda');r=_retarget_animation_with_model(m,tok,a)
data=np.load(out/'motion.npz');np.testing.assert_allclose(r.positions,data['reconstruction'],atol=2e-6)
error=np.linalg.norm((r.positions-r.positions[:,:1])-(a.positions-a.positions[:,:1]),axis=-1).mean()*100/cfg['height']
root=np.linalg.norm(r.positions[:,:1]-a.positions[:,:1],axis=-1).mean()*100/cfg['height']
assert abs(error-ck['metrics']['pose_percent_height'])<1e-3
assert abs(root-ck['metrics']['root_percent_height'])<1e-3
errors={}
for name,anim in [('source',a),('reconstruction',r)]:
    hierarchy=bvhio.readAsHierarchy(str(out/(name+'.bvh')));maximum=0.
    for frame in range(len(anim)):
        hierarchy.loadPose(frame,recursive=True)
        world=np.array([list(j.PositionWorld) for j,_,_ in hierarchy.layout()])
        maximum=max(maximum,float(np.abs(world-anim.positions[frame]).max()))
    assert maximum<5e-6,maximum
    errors[name]=maximum
result={'checkpoint_reload_pass':True,'pose_percent_height':float(error),'root_percent_height':float(root),'independent_bvh_fk_max_error':errors}
(out/'verification.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
