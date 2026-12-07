"""Locked comparison: neural reconstruction/gauge transfer vs separate grounding."""
import argparse,json
from pathlib import Path
import numpy as np
import torch,bvhio
from scipy.spatial.transform import Rotation
from retarget.model import TransformerAutoEncoder
from retarget.tokenizer import Tokenizer
from retarget.pipeline import _retarget_animation_with_model
from retarget.utils.BVH import load,save
from retarget.utils.Animation import Animation,fk_for_batch
from retarget.utils.Quaternions import Quaternions
from experiments.gauge_view import gauge_view
from experiments.grounding import ground_motion

def main():
 p=argparse.ArgumentParser();p.add_argument('workspace');p.add_argument('baseline');args=p.parse_args();work=Path(args.workspace);baseline=Path(args.baseline);out=work/'comparison';out.mkdir(exist_ok=True)
 torch.set_num_threads(8)
 manifest=json.loads((work/'manifest.json').read_text());lock=json.loads((work/'results/selection_locked.json').read_text())
 checkpoints={'baseline':torch.load(baseline/'best.pt',weights_only=True,map_location='cpu'),'augmented':torch.load(work/'results/best.pt',weights_only=True,map_location='cpu')}
 assert checkpoints['augmented']['step']==lock['step']
 model=TransformerAutoEncoder.build_from_config(checkpoints['baseline']['config']).cuda().eval();tok=Tokenizer(model.feature_list);tok.to('cuda')
 records=[]
 for entry in manifest['entries']:
  if entry['split']!='test':continue
  a,names,meta=load(str(work/'prepared'/entry['file']),ground_feet=False);height=float(np.ptp(a.rest_pose[:,1]));enc=tok.encode(a);b=enc.batch.to('cuda');j=len(names)
  rng=np.random.default_rng(20261207)
  def gauge():return torch.tensor(Rotation.from_euler('XYZ',rng.uniform(-15,15,(j,3)),degrees=True).as_matrix(),dtype=torch.float32,device='cuda')
  src_view=gauge_view(b,a.parents,gauge());tgt_view=gauge_view(b,a.parents,gauge());gauged_batch=b.clone();gauged_batch.offsets=tgt_view.offsets;gauged_batch.pos=tgt_view.pos
  src_positions=torch.tensor(a.positions-a.positions[:,:1],dtype=torch.float32,device='cuda');src_root=torch.tensor(a.positions[:,:1],dtype=torch.float32,device='cuda')
  data=np.load(work/'results'/Path(entry['file']).stem/'motion.npz');parents=data['target_parents'];rest=data['target_rest'][0];offsets=rest.copy()
  for k in range(1,len(parents)):offsets[k]-=rest[parents[k]]
  target=Animation(Quaternions.id((1,len(parents))),np.zeros((1,len(parents),3)),Quaternions.id(len(parents)).qs,offsets,parents)
  target_names=[n for n in names if n!='Chest'];case=out/Path(entry['file']).stem;case.mkdir(exist_ok=True);results={};motions={}
  for label,ck in checkpoints.items():
   model.load_state_dict(ck['model'],strict=True);model.eval();metrics={}
   for condition in ['original','source_gauge','target_gauge','both_gauge']:
    source_changed=condition in ('source_gauge','both_gauge');target_changed=condition in ('target_gauge','both_gauge')
    with torch.inference_mode():
     z,t=model.encoder(src_view.x if source_changed else b.x,src_view.pos if source_changed else b.pos,b.edge_index,mask=enc.mask)
     d,r=model.decoder(z,t,tgt_view.pos if target_changed else b.pos,b.edge_index,mask=enc.mask)
     fk,_=fk_for_batch(gauged_batch if target_changed else b,d,quater=False,device='cuda',rotations_fmt='d6');fk=fk-fk[:,:1]
     metrics[condition]={'pose_percent':float(torch.linalg.vector_norm(fk-src_positions,dim=-1).mean())*100/height,'root_percent':float(torch.linalg.vector_norm(r-src_root,dim=-1).mean())*100/height}
   raw=_retarget_animation_with_model(model,tok,a,target)
   if label=='augmented':np.testing.assert_allclose(raw.positions,data['retargeted'],atol=3e-6)
   corrected,ground=ground_motion(a.positions,raw.positions,names,target_names,1/meta[0],height)
   sf=[i for i,n in enumerate(names) if 'Foot' in n or 'Toes' in n]
   tf=[target_names.index(names[i]) for i in sf]
   support=(a.positions[:,sf,1]-ground['ground_y']<=ground['contact_height_threshold']) & (np.linalg.norm(np.gradient(a.positions[:,sf],meta[0],axis=0),axis=-1)<=ground['contact_speed_threshold'])
   speed=np.linalg.norm(np.gradient(raw.positions[:,tf],meta[0],axis=0),axis=-1)
   ground['target_speed_on_source_contacts_percent_height_per_second']=float(speed[support].mean()*100/height) if support.any() else None
   aligned=Animation(raw.rotations.copy(),corrected,raw.orients.copy(),raw.offsets.copy(),raw.parents.copy())
   np.testing.assert_allclose(aligned.positions,corrected,atol=2e-6)
   for suffix,anim in [('raw',raw),('grounded',aligned)]:
    path=case/f'{label}_{suffix}.bvh';save(str(path),anim,names=target_names,frametime=meta[0]);root=bvhio.readAsHierarchy(str(path));maximum=0.
    for frame in range(len(anim)):
     root.loadPose(frame,recursive=True);actual=np.array([list(node.PositionWorld) for node,_,_ in root.layout()]);maximum=max(maximum,float(np.abs(actual-anim.positions[frame]).max()))
    assert maximum<5e-6,(path,maximum)
    motions[f'{label}_{suffix}']=anim.positions
    ground[f'export_{suffix}_max_abs']=maximum
   # All-frame foot penetration is reported as a limitation, separate from fitted contact median.
   feet=[i for i,n in enumerate(target_names) if 'Foot' in n or 'Toes' in n]
   if ground['ground_y'] is not None:
    for suffix,anim in [('raw',raw),('grounded',aligned)]:
     gap=anim.positions[:,feet,1]-ground['ground_y']
     ground[f'{suffix}_all_frames_lowest_foot_median_percent']=float(np.median(gap.min(1))*100/height)
     ground[f'{suffix}_all_frames_min_foot_height_percent']=float(gap.min()*100/height)
   results[label]={'checkpoint_step':ck['step'],'metrics':metrics,'grounding':ground}
  record={'file':entry['file'],'evaluation_role':entry.get('evaluation_role'),'frames':len(a),'height':height,'models':results}
  records.append(record);(case/'report.json').write_text(json.dumps(record,indent=2))
  np.savez_compressed(case/'motion.npz',source=a.positions,**motions,source_parents=a.parents,target_parents=parents,fps=1/meta[0])
  print(json.dumps(record),flush=True)
 summary={'protocol':manifest['protocol'],'results':records,'note':'Gauges preserve lengths/topology and have exact world-pose reference. Morphology-changing stress target has no paired GT. Constant grounding is postprocessing, not IK.'}
 (out/'report.json').write_text(json.dumps(summary,indent=2))

if __name__=='__main__':main()
