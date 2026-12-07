"""Post-hoc intervention, NOT part of the predeclared 24 cases: clamp known helper."""
import argparse,json
from pathlib import Path
import numpy as np
from experiments.animal_bvh import load_animal_bvh
from experiments.animal_pilot import verify_export
from experiments.run_dog_controls import errors
from retarget.utils.Quaternions import Quaternions
from retarget.utils.Animation import Animation
from retarget.utils.BVH import save

def main():
 p=argparse.ArgumentParser();p.add_argument('workspace');a=p.parse_args();w=Path(a.workspace);case=w/'results/helper_root_target'
 original,names,dt,_=load_animal_bvh(case/'retargeted.bvh',normalize=False)
 if names[0]!='__fixed_root_helper__':raise ValueError('This intervention requires the explicitly constructed fixed root helper')
 q=original.rotations.qs.copy();angle=2*np.arccos(np.clip(np.abs(q[:,0,0])/np.linalg.norm(q[:,0],axis=-1),0,1))*180/np.pi;q[:,0]=[1,0,0,0]
 corrected=Animation(Quaternions(q),original.positions.copy(),original.orients.copy(),original.offsets.copy(),original.parents.copy())
 data=np.load(case/'motion.npz');source=data['source'];mapped=corrected.positions[:,1:]
 out=w/'posthoc_fixed_helper';out.mkdir(exist_ok=False)
 save(str(out/'retargeted.bvh'),corrected,names=names,frametime=dt);export=verify_export(out/'retargeted.bvh',corrected,names)
 report={'source_label':'Dog run','target_label':'Known root helper CLAMPED','model_label':'POST-HOC oracle constraint / no retraining',
 'note':'Known synthetic helper fixed to identity AFTER decoding; extra metadata, not automatic detection; no general-rig claim',
 'intervention':'Only predicted root helper rotation replaced by identity; child rotations and root trajectory unchanged',
 'helper_angle_degrees':{'mean':float(angle.mean()),'min':float(angle.min()),'max':float(angle.max())},
 'before':errors(data['retargeted'][:,1:],source,1.),'after':errors(mapped,source,1.),
 'after_vs_baseline':errors(mapped,data['reconstruction'],1.),'export_max_abs':export,'fps':1/dt}
 (out/'report.json').write_text(json.dumps(report,indent=2));np.savez_compressed(out/'motion.npz',source=source,reconstruction=data['reconstruction'],retargeted=corrected.positions,target_rest=data['target_rest'],source_parents=data['source_parents'],target_parents=data['target_parents'],fps=1/dt)
 (w/'posthoc_fixed_helper_decision.md').write_text('Post-hoc diagnostic chosen after observing target-only root helper pose error75.6%. Clamp only the explicitly known synthetic fixed helper to identity; no fitting or threshold tuning. Does not detect real-world helpers automatically.\n')
 print(json.dumps(report),flush=True)

if __name__=='__main__':main()
