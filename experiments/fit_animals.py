"""Known-clip animal calibration, not held-out validation or paper reproduction."""
import argparse,json,time,hashlib
from pathlib import Path
import numpy as np
import torch
from torch_geometric.data import Batch
from retarget.model import TransformerAutoEncoder,mask_from_batch
from retarget.utils.Animation import fk_for_batch
from retarget.utils.Quaternions import d6_2_rotmat
from experiments.animal_bvh import load_animal_bvh
from experiments.animal_pilot import CONFIG

def main():
 p=argparse.ArgumentParser();p.add_argument('workspace');p.add_argument('--steps',type=int,default=1500);args=p.parse_args();work=Path(args.workspace);out=work/'fit';out.mkdir(exist_ok=False)
 torch.set_num_threads(8);torch.manual_seed(42);rng=np.random.default_rng(42)
 model=TransformerAutoEncoder.build_from_config(CONFIG).cuda();initial=Path('models/local/good-wave-692_best_model.pt');model.load_state_dict(torch.load(initial,weights_only=True,map_location='cpu'))
 files=['dog_mocap.bvh','dog_idle.bvh','horse_feetup.bvh'];clips=[]
 for name in files:
  a,names,dt,audit=load_animal_bvh(work/'inputs'/name)
  graphs=a.as_graph(feature_list=model.feature_list);b=Batch.from_data_list(graphs).to('cuda');n=len(a);windows=[]
  for lo in range(0,n,32):
   hi=min(lo+32,n)
   if hi-lo<2:continue
   bb=Batch.from_data_list(graphs[lo:hi]).to('cuda');windows.append((lo,hi,bb,mask_from_batch(bb)))
  clips.append({'name':name,'batch':b,'mask':mask_from_batch(b),'windows':windows,'pose':torch.tensor(a.positions-a.positions[:,:1],dtype=torch.float32,device='cuda'),'root':torch.tensor(a.positions[:,:1],dtype=torch.float32,device='cuda'),'rot':torch.tensor(a.rotations.transforms(),dtype=torch.float32,device='cuda'),'children':torch.tensor(np.where(a.parents==0)[0],device='cuda'),'audit':audit})
 protocol={'seed':42,'steps':args.steps,'batch_size':32,'lr':1e-4,'weights':{'pose':100,'root_children':100,'rotation':5,'root':10,'velocity':1},'augmentation':False,'selection':'lowest macro pose+root error on these SAME fitted clips; no validation/test','files':{n:hashlib.sha256((work/'inputs'/n).read_bytes()).hexdigest() for n in files},'initial_sha256':hashlib.sha256(initial.read_bytes()).hexdigest(),'normalization':'same as zero-shot pilot; no centering/resampling/contact correction'}
 (out/'protocol.json').write_text(json.dumps(protocol,indent=2));opt=torch.optim.Adam(model.parameters(),lr=1e-4);sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,args.steps,eta_min=1e-6);best=float('inf');history=[];t0=time.perf_counter()
 def evaluate(step):
  nonlocal best
  model.eval();metrics=[]
  with torch.inference_mode():
   for c in clips:
    d,r,_,_=model(c['batch'].x,c['batch'].pos,c['batch'].edge_index,mask=c['mask']);fk,_=fk_for_batch(c['batch'],d,quater=False,device='cuda',rotations_fmt='d6');fk-=fk[:,:1].clone()
    metrics.append({'file':c['name'],'pose_percent_extent':float(torch.linalg.vector_norm(fk-c['pose'],dim=-1).mean()*100),'root_percent_extent':float(torch.linalg.vector_norm(r-c['root'],dim=-1).mean()*100)})
  score=float(np.mean([m['pose_percent_extent']+m['root_percent_extent'] for m in metrics]));record={'step':step,'score':score,'clips':metrics,'seconds':time.perf_counter()-t0};history.append(record);(out/'history.json').write_text(json.dumps(history,indent=2));print(json.dumps(record),flush=True)
  if score<best:
   best=score;torch.save({'model':model.state_dict(),'config':CONFIG,'step':step,'calibration':record},out/'best.pt')
  model.train()
 evaluate(0)
 for step in range(1,args.steps+1):
  c=clips[int(rng.integers(len(clips)))];lo,hi,b,mask=c['windows'][int(rng.integers(len(c['windows'])))];opt.zero_grad(set_to_none=True)
  d,r,_,_=model(b.x,b.pos,b.edge_index,mask=mask);fk,_=fk_for_batch(b,d,quater=False,device='cuda',rotations_fmt='d6');fk=fk-fk[:,:1]
  dist=torch.linalg.vector_norm(fk-c['pose'][lo:hi],dim=-1);rel=d6_2_rotmat(d).transpose(-1,-2)@c['rot'][lo:hi];angle=torch.acos(((rel.diagonal(dim1=-2,dim2=-1).sum(-1)-1)/2).clamp(-1+1e-6,1-1e-6)).mean()
  root=torch.linalg.vector_norm(r-c['root'][lo:hi],dim=-1).mean();vel=torch.linalg.vector_norm(torch.diff(fk,dim=0)-torch.diff(c['pose'][lo:hi],dim=0),dim=-1).mean()
  loss=100*dist.mean()+100*dist[:,c['children']].mean()+5*angle+10*root+vel
  if not torch.isfinite(loss):raise RuntimeError('Nonfinite loss')
  loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1,error_if_nonfinite=True);opt.step();sched.step()
  if step%100==0 or step==args.steps:evaluate(step)
 (out/'completed.json').write_text(json.dumps({'steps':args.steps,'seconds':time.perf_counter()-t0,'best_score':best},indent=2))

if __name__=='__main__':main()
