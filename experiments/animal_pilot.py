"""Exploratory cross-rig animal inference; no fitting or target motion supervision."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
import bvhio
from retarget.model import TransformerAutoEncoder
from retarget.tokenizer import Tokenizer
from retarget.pipeline import _retarget_animation_with_model
from retarget.utils.Animation import Animation
from retarget.utils.Quaternions import Quaternions
from retarget.utils.BVH import save
from experiments.animal_bvh import load_animal_bvh

CONFIG={'encoder':{'d_model':128,'d_input':18,'nhead':8,'num_layers':4},'decoder':{'d_model':128,'d_input':6,'nhead':8,'num_layers':4}}

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def verify_export(path, anim, names):
    root=bvhio.readAsHierarchy(str(path));layout=root.layout()
    assert [n.Name for n,_,_ in layout]==names
    error=0.
    for frame in range(len(anim)):
        root.loadPose(frame,recursive=True)
        world=np.array([list(node.PositionWorld) for node,_,_ in layout])
        if not np.isfinite(world).all():raise ValueError(f"Nonfinite exported FK: {path} frame {frame}")
        error=max(error,float(np.abs(world-anim.positions[frame]).max()))
    if error>1e-5:raise ValueError(f'Export FK mismatch {path}: {error}')
    return error

def main():
    p=argparse.ArgumentParser();p.add_argument('workspace');group=p.add_mutually_exclusive_group(required=True);group.add_argument('--human-checkpoint');group.add_argument('--animal-checkpoint');args=p.parse_args()
    work=Path(args.workspace);manifest=json.loads((work/'manifest.json').read_text());out=work/('fit_results' if args.animal_checkpoint else 'results');out.mkdir(exist_ok=False)
    torch.set_num_threads(8)
    variants=({'animal_fit':Path(args.animal_checkpoint)} if args.animal_checkpoint else {'published':Path('models/local/good-wave-692_best_model.pt'),'human_gauge':Path(args.human_checkpoint)})
    summaries=[]
    for pair in manifest['pairs']:
        s=work/'inputs'/pair['source'];t=work/'inputs'/pair['target']
        for path in [s,t]:assert sha(path)==manifest['inputs'][path.name]['sha256']
        source,snames,dt,sa=load_animal_bvh(str(s),start=pair.get('start',0),frames=pair.get('frames',180))
        target,tnames,_,ta=load_animal_bvh(str(t),frames=2)
        target=Animation(Quaternions.id((1,len(tnames))),np.zeros((1,len(tnames),3)),target.orients.copy(),target.offsets.copy(),target.parents.copy())
        for label,checkpoint in variants.items():
            ck=torch.load(checkpoint,weights_only=True,map_location='cpu')
            state=ck['model'] if label!='published' else ck
            model=TransformerAutoEncoder.build_from_config(ck['config'] if label!='published' else CONFIG).cuda().eval();model.load_state_dict(state,strict=True)
            tok=Tokenizer(model.feature_list);tok.to('cuda')
            reconstruction=_retarget_animation_with_model(model,tok,source)
            transferred=_retarget_animation_with_model(model,tok,source,target)
            case=out/(pair['id']+'__'+label);case.mkdir()
            export_errors={}
            for key,anim,names in [('source',source,snames),('target_rest',target,tnames),('reconstruction',reconstruction,snames),('retargeted',transferred,tnames)]:
                assert np.isfinite(anim.positions).all()
                save(str(case/(key+'.bvh')),anim,names=names,frametime=dt)
                export_errors[key]=verify_export(case/(key+'.bvh'),anim,names)
            # Unit extent, not physical metres or source height.
            relative=lambda a:a.positions-a.positions[:,:1]
            pose=float(np.linalg.norm(relative(source)-relative(reconstruction),axis=-1).mean()*100)
            root=float(np.linalg.norm(source.positions[:,0]-reconstruction.positions[:,0],axis=-1).mean()*100)
            actual=np.linalg.norm(transferred.positions[:,1:]-transferred.positions[:,target.parents[1:]],axis=-1)
            wanted=np.linalg.norm(target.offsets[1:],axis=-1)
            length_error=float(np.abs(actual-wanted).max())
            report={'pair':pair['id'],'source_label':pair['source_label'],'target_label':pair['target_label'],'model_label':label,
                'frames':len(source),'fps':1/dt,'source_joints':len(snames),'target_joints':len(tnames),
                'source_names':snames,'target_names':tnames,'source_audit':sa,'target_audit':ta,
                'checkpoint_sha256':sha(checkpoint),'reconstruction_pose_percent_extent':pose,'reconstruction_root_percent_extent':root,
                'retarget_max_bone_length_error':length_error,'export_max_abs':export_errors,
                'normalization':'Independent unit rest extent; not physical species sizes',
                'note':('KNOWN-CLIP animal calibration, no held-out claim. ' if args.animal_checkpoint else 'No animal fitting. ')+'Exploratory transfer; no paired transfer GT; no IK/contact correction.'}
            (case/'report.json').write_text(json.dumps(report,indent=2));summaries.append(report)
            np.savez_compressed(case/'motion.npz',source=source.positions,reconstruction=reconstruction.positions,retargeted=transferred.positions,
                target_rest=target.positions,source_parents=source.parents,target_parents=target.parents,fps=1/dt)
            print(json.dumps({k:report[k] for k in ['pair','model_label','source_joints','target_joints','reconstruction_pose_percent_extent','reconstruction_root_percent_extent']}),flush=True)
            del model
    (out/'report.json').write_text(json.dumps(summaries,indent=2))

if __name__=='__main__':main()
