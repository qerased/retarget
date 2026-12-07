"""Locked one-clip controls: reconstruction, morphology and FK-equivalent rig views."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
import torch
from retarget.model import TransformerAutoEncoder
from retarget.tokenizer import Tokenizer
from retarget.pipeline import _retarget_animation_with_model
from retarget.utils.Animation import Animation
from retarget.utils.Quaternions import Quaternions
from retarget.utils.BVH import save
from experiments.animal_bvh import load_animal_bvh
from experiments.animal_pilot import verify_export
from experiments.rig_variants import gauge_animation,insert_helper,scale_offsets,make_animation
from experiments.dog_contact_metrics import contact_diagnostics

def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def errors(x,y,scale):
    relative=lambda z:z-z[:,:1]
    return {'pose_percent_extent':float(np.linalg.norm(relative(x)-relative(y),axis=-1).mean()*100/scale),
            'root_percent_extent':float(np.linalg.norm(x[:,0]-y[:,0],axis=-1).mean()*100/scale),
            'world_percent_extent':float(np.linalg.norm(x-y,axis=-1).mean()*100/scale)}

def main():
 p=argparse.ArgumentParser();p.add_argument('workspace');p.add_argument('--checkpoint',required=True);args=p.parse_args();work=Path(args.workspace);manifest=json.loads((work/'manifest.json').read_text());source_path=work/'inputs'/manifest['source_file']
 if digest(source_path)!=manifest['source_sha256'] or digest(args.checkpoint)!=manifest['checkpoint_sha256']:raise ValueError('Input/checkpoint checksum mismatch')
 out=work/'results';out.mkdir(exist_ok=False);torch.set_num_threads(8)
 a,names,dt,audit=load_animal_bvh(source_path);scale=float(np.ptp(a.rest_pose,axis=0).max());j=len(names);mapping0=np.arange(j)
 ck=torch.load(args.checkpoint,weights_only=True,map_location='cpu');model=TransformerAutoEncoder.build_from_config(ck['config']).cuda().eval();model.load_state_dict(ck['model'],strict=True);tok=Tokenizer(model.feature_list);tok.to('cuda')
 baseline=_retarget_animation_with_model(model,tok,a)
 axes=np.random.default_rng(manifest['seed']).normal(size=(j,3));axes/=np.linalg.norm(axes,axis=1,keepdims=True)
 (out/'run.json').write_text(json.dumps({'manifest':manifest,'source_audit':audit,'gauge_axes':axes.tolist(),'normalization_scale_for_all_metrics':scale,'checkpoint_step':ck.get('step'),'no_training':True,'physical_parity_tolerance':2e-6,'runner_sha256':digest(__file__),'variants_sha256':digest(Path(__file__).with_name('rig_variants.py'))},indent=2))
 rows=[]
 for condition in manifest['cases']:
  cid=condition['id'];family=condition['family'];src=a;snames=names;smap=mapping0;ref=a;tnames=names;tmap=mapping0;parity={}
  if family=='proportions':ref=scale_offsets(a,names,manifest[condition['group']+'_edges'],condition['factor'])
  elif family=='representation':
   if condition['kind']=='gauge':transformed=gauge_animation(a,axes,condition['degrees']);newnames=names;newmap=mapping0
   else:transformed,newnames,newmap=insert_helper(a,names,condition['kind'])
   parity['transformed_original_joints_max_abs']=float(np.abs(transformed.positions[:,newmap]-a.positions).max())
   np.testing.assert_allclose(transformed.positions[:,newmap],a.positions,atol=2e-6,rtol=0)
   if condition['side'] in ('source','both'):src=transformed;snames=newnames;smap=newmap
   if condition['side'] in ('target','both'):ref=transformed;tnames=newnames;tmap=newmap
  target=Animation(Quaternions.id((1,len(tnames))),np.zeros((1,len(tnames),3)),Quaternions.id(len(tnames)).qs,ref.offsets.copy(),ref.parents.copy())
  prediction=_retarget_animation_with_model(model,tok,src,target)
  mapped=prediction.positions[:,tmap];mapped_ref=ref.positions[:,tmap]
  if family=='identity':np.testing.assert_allclose(prediction.positions,baseline.positions,atol=2e-6)
  contact=contact_diagnostics(a.positions,mapped,names,names,dt,scale)
  refcontact=contact_diagnostics(a.positions,mapped_ref,names,names,dt,scale)
  lengths=np.linalg.norm(prediction.positions[:,1:]-prediction.positions[:,prediction.parents[1:]],axis=-1)
  expected=np.linalg.norm(prediction.offsets[1:],axis=-1)
  bone_error=float(np.abs(lengths-expected).max());assert bone_error<1e-8
  root_change=float(np.linalg.norm(prediction.positions[:,0]-baseline.positions[:,0],axis=-1).mean()*100/scale)
  if family=='proportions':
   transported=make_animation(baseline,ref.offsets,ref.parents,baseline.rotations.transforms())
   baseline_compare=errors(mapped,transported.positions,scale)
  else:baseline_compare=errors(mapped,baseline.positions,scale)
  case=out/cid;case.mkdir();exports={}
  for key,anim,labels in [('source_model_input',src,snames),('target_reference',ref,tnames),('retargeted',prediction,tnames)]:
   path=case/(key+'.bvh');save(str(path),anim,names=labels,frametime=dt);exports[key]=verify_export(path,anim,labels)
  ref_kind='rotation-copy diagnostic, NOT physical retargeting GT' if family=='proportions' else 'exact original physical world motion on original joints'
  report={'condition':condition,'source_label':'Dog run (same world motion)','target_label':cid.replace('_',' '),'model_label':'animal_fit1500 / '+cid,
    'note':'No training/contact correction. '+ref_kind,'frames':len(a),'fps':1/dt,'source_joints':len(snames),'target_joints':len(tnames),
    'source_original_mapping':smap.tolist(),'target_original_mapping':tmap.tolist(),'target_names':tnames,
    'reference_kind':ref_kind,'reference_error':errors(mapped,mapped_ref,scale),'deviation_from_baseline_or_rotation_transport':baseline_compare,
    'root_change_from_baseline_percent_extent':root_change,'parity':parity,'max_bone_length_error':bone_error,'contacts':contact,'reference_contacts':refcontact,
    'export_max_abs':exports,'normalization':'Source unit rest extent once; changed targets NOT renormalized',
    'helper_constraint':'Identity helper prescribed in reference only; decoder is unconstrained' if cid.startswith('helper') else None}
  (case/'report.json').write_text(json.dumps(report,indent=2));rows.append(report)
  np.savez_compressed(case/'motion.npz',source=a.positions,reconstruction=baseline.positions,retargeted=prediction.positions,target_reference=ref.positions,target_rest=target.positions,source_parents=a.parents,target_parents=prediction.parents,fps=1/dt)
  print(json.dumps({'id':cid,'reference':report['reference_error'],'baseline_deviation':baseline_compare}),flush=True)
 (out/'report.json').write_text(json.dumps(rows,indent=2))

if __name__=='__main__':main()
