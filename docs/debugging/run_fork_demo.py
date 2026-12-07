"""Pretrained demonstration; no training, smoothing or contact correction."""
import copy
import hashlib
import json
import os
import time
import warnings
from pathlib import Path

import bvhio
import numpy as np
import torch
from scipy.spatial.transform import Rotation
from retarget.model import TransformerAutoEncoder
from retarget.pipeline import _retarget_animation_with_model
from retarget.tokenizer import Tokenizer
from retarget.utils.Animation import Animation
from retarget.utils.BVH import load
from retarget.utils.Quaternions import Quaternions



torch.set_num_threads(8)
torch.manual_seed(42)
work = Path('/work')
out = work/os.environ.get('RESULTS_DIR','results')
out.mkdir(exist_ok=True)
config = json.loads((work/'resolved_model_config.json').read_text())
checkpoint = Path('models/local/good-wave-692_best_model.pt')
state = torch.load(checkpoint, map_location='cpu', weights_only=True)
model = TransformerAutoEncoder.build_from_config(config)
model.load_state_dict(state, strict=True)
model.eval()


def infer_gpu(source, target):
    model.to('cuda')
    tok = Tokenizer(model.feature_list)
    tok.to('cuda')
    src, tgt = tok.encode(source), tok.encode(target)
    torch.cuda.synchronize()
    start = time.perf_counter()
    with torch.inference_mode():
        z, trajectory = model.encoder(src.batch.x, src.rest_pose.positions,
                                      src.batch.edge_index, mask=src.mask)
        pose, root = model.decoder(z, trajectory, tgt.rest_pose.positions,
                                   tgt.batch.edge_index, mask=tgt.mask)
    torch.cuda.synchronize()
    seconds = time.perf_counter()-start
    # Upstream decoder uses numpy/CPU FK. Device transfer is an adapter only.
    decoded = tok.decode(tgt.batch, pose, root, tgt.rest_pose)
    assert np.isfinite(decoded.positions).all()
    return decoded, seconds


def variant(source, names):
    # Deliberately controlled target, not a real animal or independently authored rig.
    removed = names.index('Chest')
    keep = [i for i in range(len(names)) if i != removed]
    index = {old: new for new, old in enumerate(keep)}
    offsets = source.offsets.copy()
    for i, name in enumerate(names):
        if any(s in name for s in ('Arm', 'Hand', 'Shoulder')): offsets[i] *= 1.4
        elif any(s in name for s in ('Leg', 'Foot', 'Toes')): offsets[i] *= 0.8
        elif i: offsets[i] *= 1.2
    parents = []
    for i in keep:
        parent = int(source.parents[i])
        if parent == removed:
            offsets[i] += offsets[removed]
            parent = int(source.parents[removed])
        parents.append(-1 if parent < 0 else index[parent])
    root = np.repeat(source.positions[:1, :1], len(source), axis=0)
    positions = np.repeat(root, len(keep), axis=1)
    target = Animation(Quaternions.id((len(source), len(keep))), positions,
                       np.asarray(source.orients)[keep].copy(), offsets[keep], np.array(parents))
    return target, [names[i] for i in keep]


def export_bvh(path, anim, names, dt):
    # Explicit root OFFSET=0 and original frame time; BVH coordinates are model units.
    parents = anim.parents
    lines = ['HIERARCHY']
    order = []
    def joint(i, depth):
        indent = '  '*depth
        lines.extend([f'{indent}{"ROOT" if i == 0 else "JOINT"} {names[i]}', indent+'{'])
        offset = np.zeros(3) if i == 0 else anim.offsets[i]
        lines.append(indent+'  OFFSET '+' '.join(f'{v:.10f}' for v in offset))
        lines.append(indent+'  CHANNELS '+('6 Xposition Yposition Zposition ' if i == 0 else '3 ')+
                     'Xrotation Yrotation Zrotation')
        order.append(i)
        children = np.where(parents == i)[0]
        for child in children: joint(int(child), depth+1)
        if not len(children):
            lines.extend([indent+'  End Site',indent+'  {',indent+'    OFFSET 0 0 0',indent+'  }'])
        lines.append(indent+'}')
    joint(0,0)
    assert len(order) == len(parents)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', UserWarning)
        euler = Rotation.from_quat(anim.rotations.qs.reshape(-1,4)[:,[1,2,3,0]]).as_euler('XYZ',degrees=True).reshape(len(anim),-1,3)
    lines.extend(['MOTION',f'Frames: {len(anim)}',f'Frame Time: {dt:.12f}'])
    for f in range(len(anim)):
        values = np.concatenate([anim.positions[f,0], euler[f,order].reshape(-1)])
        lines.append(' '.join(f'{v:.10f}' for v in values))
    path.write_text('\n'.join(lines)+'\n')
    # Independent BVH library validates actual exported FK, not just file existence.
    hierarchy = bvhio.readAsHierarchy(str(path))
    layout = hierarchy.layout()
    assert [j.Name for j,_,_ in layout] == [names[i] for i in order]
    max_error = 0.0
    for f in range(len(anim)):
        hierarchy.loadPose(f,recursive=True)
        actual = np.array([list(j.PositionWorld) for j,_,_ in layout])
        max_error = max(max_error,float(np.abs(actual-anim.positions[f,order]).max()))
    assert max_error < 2e-5, (str(path),max_error)
    return max_error


report = {'checkpoint':str(checkpoint),'checkpoint_sha256':hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
          'input_directory':os.environ.get('PROCESSED_DIR','processed'),
          'strict_state_dict':True,'config':config,'cases':[],
          'limitations':['author processed split unavailable','synthetic humanoid target, not quadruped',
                         'no ground-truth cross-topology motion','no training or postprocessing'],
          'adapters':['fork corrected quaternion conversion and CPU transfer',
                      'explicit BVH exporter: zero root offset and original frame time']}
if os.environ.get('PROCESSED_DIR') == 'processed_preserved':
    report['adapters'].append('per-frame world pose preservation when removing dummy root in preprocessing')
for path in sorted((work/os.environ.get('PROCESSED_DIR','processed')).glob('*.bvh')):
    source,names,meta = load(str(path),ground_feet=False)
    dt=meta[0]
    target,target_names=variant(source,names)
    reconstruction,t_rec=infer_gpu(source,source)
    transferred,t_ret=infer_gpu(source,target)
    # Compare against original CPU inference after the single numpy contact fix.
    model.cpu()
    cpu_tok=Tokenizer(model.feature_list)
    reference=_retarget_animation_with_model(model,cpu_tok,source)
    parity=float(np.abs(reference.positions-reconstruction.positions).max())
    # FP32 matrix->quaternion conversion contains square roots near zero.
    # Require agreement within 0.1% of input rest height; report the exact delta.
    parity_tolerance = 1e-3 * float(np.ptp(source.rest_pose[:,1]))
    assert parity < parity_tolerance, (parity,parity_tolerance)
    root_error=float(np.linalg.norm(reconstruction.positions[:,0]-source.positions[:,0],axis=-1).mean())
    a=source.positions-source.positions[:,:1]
    b=reconstruction.positions-reconstruction.positions[:,:1]
    error=float(np.linalg.norm(a-b,axis=-1).mean())
    height=float(np.ptp(source.rest_pose[:,1]))
    case_dir=out/path.stem;case_dir.mkdir(exist_ok=True)
    exports={}
    for name,anim,labels in [('source',source,names),('reconstruction',reconstruction,names),
                             ('target_rest',target,target_names),('retargeted',transferred,target_names)]:
        exports[name]=export_bvh(case_dir/(name+'.bvh'),anim,labels,dt)
    case={'name':path.stem,'frames':len(source),'fps':1/dt,'source_joints':len(names),
          'target_joints':len(target_names),'reconstruction_root_relative_mean_position_error_model_units':error,
          'source_rest_height_model_units':height,'error_percent_rest_height':100*error/height,
          'root_trajectory_mean_error_model_units':root_error,'cpu_gpu_max_position_difference':parity,
          'cpu_gpu_position_tolerance':parity_tolerance,
          'gpu_network_seconds_reconstruction':t_rec,'gpu_network_seconds_retarget':t_ret,
          'export_roundtrip_max_abs_error':exports}
    report['cases'].append(case)
    np.savez_compressed(case_dir/'motion_arrays.npz',source=source.positions,
                        reconstruction=reconstruction.positions,retargeted=transferred.positions,
                        target_rest=target.positions,source_parents=source.parents,target_parents=target.parents,
                        fps=1/dt)
    print(json.dumps(case,indent=2),flush=True)
(out/'report.json').write_text(json.dumps(report,indent=2))
print('DEMO_INFERENCE_AND_BVH_VALIDATION_PASS',flush=True)
