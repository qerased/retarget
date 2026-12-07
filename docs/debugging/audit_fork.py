"""Compare network-space FK against exported animation, without adapters."""
import json
from pathlib import Path
import numpy as np
import torch
from retarget.pipeline import load_pretrained_model
from retarget.utils.BVH import load, save
from retarget.utils.Animation import fk_for_batch
from retarget.utils.Quaternions import d6_2_rotmat
from scripts.fix_bandai_namco import modifyFile
import bvhio

torch.set_num_threads(8)
p = Path('/work'); out=p/'fork_audit';out.mkdir(exist_ok=True)
model,tok=load_pretrained_model('good-wave-692','cuda')
records=[]
for path in sorted((p/'inputs').glob('*.bvh')):
    prepared=out/path.name
    modifyFile(str(path),str(prepared))
    a,names,meta=load(str(prepared),ground_feet=False)
    old,_,_=load(str(p/'processed_preserved'/path.name),ground_feet=False)
    x=tok.encode(a)
    with torch.inference_mode():
        d,r,_,_=model(x.batch.x,x.rest_pose.positions,x.batch.edge_index,mask=x.mask)
    fk,_=fk_for_batch(x.batch.clone().cpu(),d.cpu(),quater=False,device='cpu',rotations_fmt='d6')
    fk=fk-fk[:,:1]
    result=tok.decode(x.batch,d,r,x.rest_pose)
    expected=fk.numpy()+r.cpu().numpy()
    error=np.linalg.norm(fk.numpy()-(a.positions-a.positions[:,:1]),axis=-1).mean()
    export=out/(path.stem+'_reconstructed.bvh')
    save(str(export),result,names=names,frametime=meta[0])
    hierarchy=bvhio.readAsHierarchy(str(export))
    export_error=0.
    for frame in range(len(a)):
        hierarchy.loadPose(frame,recursive=True)
        world=np.array([list(j.PositionWorld) for j,_,_ in hierarchy.layout()])
        export_error=max(export_error,float(np.abs(world-result.positions[frame]).max()))
    record={'clip':path.name,'frames':len(a),
            'fork_preparation_vs_previous_adapter_excluding_last_max_abs':float(np.abs(a.positions[:-1]-old.positions[:-1]).max()),
            'network_fk_error_percent_height':float(100*error/np.ptp(a.rest_pose[:,1])),
            'network_fk_vs_animation_max_abs':float(np.abs(expected-result.positions).max()),
            'export_independent_fk_max_abs':export_error,
            'source_root_min':a.positions[:,0].min(axis=0).tolist(),
            'source_root_max':a.positions[:,0].max(axis=0).tolist()}
    assert record['fork_preparation_vs_previous_adapter_excluding_last_max_abs']<1e-6
    assert record['network_fk_vs_animation_max_abs']<2e-6
    assert export_error<3e-6
    records.append(record)
print(json.dumps(records,indent=2))
(out/'audit.json').write_text(json.dumps(records,indent=2))
