"""Independent checkpoint reload and BVH checks after test selection is locked."""
import argparse,json
from pathlib import Path
import numpy as np
import torch,bvhio
from retarget.model import TransformerAutoEncoder
from retarget.pipeline import _retarget_animation_with_model
from retarget.tokenizer import Tokenizer
from retarget.utils.BVH import load
from retarget.utils.Animation import Animation
from retarget.utils.Quaternions import Quaternions

def main():
    p=argparse.ArgumentParser();p.add_argument('workspace');args=p.parse_args();work=Path(args.workspace);out=work/'results'
    torch.set_num_threads(8)
    checkpoint=torch.load(out/'best.pt',weights_only=True,map_location='cpu');report=json.loads((out/'report.json').read_text());lock=json.loads((out/'selection_locked.json').read_text())
    assert checkpoint['step']==lock['step']==report['step']
    model=TransformerAutoEncoder.build_from_config(checkpoint['config']).cuda().eval();model.load_state_dict(checkpoint['model'],strict=True)
    tok=Tokenizer(model.feature_list);tok.to('cuda');checks=[]
    for metric in report['test_after']:
        name=metric['file'];case=out/Path(name).stem;data=np.load(case/'motion.npz');a,names,meta=load(str(work/'prepared'/name),ground_feet=False)
        np.testing.assert_allclose(a.positions,data['source'],atol=1e-8)
        rec=_retarget_animation_with_model(model,tok,a)
        np.testing.assert_allclose(rec.positions,data['reconstruction'],atol=2e-6)
        parents=data['target_parents'];rest=data['target_rest'][0];offsets=rest.copy()
        for j in range(1,len(parents)): offsets[j]-=rest[parents[j]]
        target=Animation(Quaternions.id((1,len(parents))),np.zeros((1,len(parents),3)),Quaternions.id(len(parents)).qs,offsets,parents)
        ret=_retarget_animation_with_model(model,tok,a,target)
        np.testing.assert_allclose(ret.positions,data['retargeted'],atol=3e-6)
        height=np.ptp(a.rest_pose[:,1]);frame_error=np.linalg.norm((rec.positions-rec.positions[:,:1])-(a.positions-a.positions[:,:1]),axis=-1).mean(axis=-1)*100/height
        assert abs(float(frame_error.mean())-metric['pose_percent'])<1e-3
        bvh_errors={}
        for label,anim in [('source',a),('reconstruction',rec),('retargeted',ret)]:
            root=bvhio.readAsHierarchy(str(case/(label+'.bvh')));maximum=0.
            for f in range(len(anim)):
                root.loadPose(f,recursive=True);positions=np.array([list(j.PositionWorld) for j,_,_ in root.layout()]);maximum=max(maximum,float(np.abs(positions-anim.positions[f]).max()))
            assert maximum<5e-6,(label,maximum)
            bvh_errors[label]=maximum
        checks.append({'file':name,'checkpoint_reload_pass':True,'pose_percent':float(frame_error.mean()),'pose_frame_p95_percent':float(np.percentile(frame_error,95)),'bvh_fk_max_abs':bvh_errors})
    (out/'verification.json').write_text(json.dumps(checks,indent=2));print(json.dumps(checks,indent=2))

if __name__=='__main__':main()
