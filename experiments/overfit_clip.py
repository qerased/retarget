"""Single-clip learnability diagnostic, NOT held-out validation or paper reproduction."""
import argparse, csv, hashlib, json, math, time
from pathlib import Path
import numpy as np
import torch
from torch_geometric.data import Batch
from retarget.model import TransformerAutoEncoder, mask_from_batch
from retarget.tokenizer import Tokenizer
from retarget.utils.BVH import load, save
from retarget.utils.Animation import fk_for_batch
from retarget.utils.Quaternions import d6_2_rotmat

p=argparse.ArgumentParser()
p.add_argument('--input',required=True);p.add_argument('--output',required=True)
p.add_argument('--steps',type=int,default=2000);p.add_argument('--seed',type=int,default=42)
p.add_argument('--batch-size',type=int,default=32)
p.add_argument('--lr',type=float,default=1e-3)
p.add_argument('--init',choices=['scratch','pretrained'],default='scratch')
args=p.parse_args()
if args.batch_size<2 or args.steps<1 or args.lr<=0: p.error('batch-size >=2, steps >=1 and lr >0 required')
out=Path(args.output);out.mkdir(parents=True,exist_ok=False)
torch.set_num_threads(8);torch.manual_seed(args.seed);np.random.seed(args.seed)
config={'encoder':{'d_model':128,'d_input':18,'nhead':8,'num_layers':4},
        'decoder':{'d_model':128,'d_input':6,'nhead':8,'num_layers':4}}
model=TransformerAutoEncoder.build_from_config(config).cuda()
if args.init=='pretrained':
    model.load_state_dict(torch.load('models/local/good-wave-692_best_model.pt',weights_only=True,map_location='cpu'))
a,names,meta=load(args.input,ground_feet=False)
if len(a)<2: raise ValueError('At least two frames required for velocity supervision')
height=float(np.ptp(a.rest_pose[:,1])); graphs=a.as_graph(feature_list=model.feature_list)
positions=torch.tensor(a.positions-a.positions[:,:1],dtype=torch.float32,device='cuda')
roots=torch.tensor(a.positions[:,:1],dtype=torch.float32,device='cuda')
rotations=torch.tensor(a.rotations.transforms(),dtype=torch.float32,device='cuda')
children=torch.tensor(np.where(a.parents==0)[0],device='cuda')
starts=list(range(0,max(1,len(a)-args.batch_size+1),args.batch_size))
if len(a)>args.batch_size and starts[-1]!=len(a)-args.batch_size: starts.append(len(a)-args.batch_size)
batches=[]
for start in starts:
    stop=min(start+args.batch_size,len(a)); b=Batch.from_data_list(graphs[start:stop]).to('cuda')
    batches.append((start,stop,b,mask_from_batch(b)))
full=Batch.from_data_list(graphs).to('cuda');fullmask=mask_from_batch(full)
optimizer=torch.optim.Adam(model.parameters(),lr=args.lr)
scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,args.steps,eta_min=args.lr/100)
metadata=vars(args)|{'model':config,'torch':torch.__version__,'device':torch.cuda.get_device_name(),
 'frames':len(a),'fps':1/meta[0],'input_sha256':hashlib.sha256(Path(args.input).read_bytes()).hexdigest(),
 'height':height,'weights':{'position':100,'root_children':100,'rotation_geodesic':5,'root':10,'velocity':1},
 'augmentation':False,'evaluation':'same training clip; no held-out set',
 'gate_percent_height':1.0,'source_revision':'89a1f18','precision':'FP32'}
(out/'config.json').write_text(json.dumps(metadata,indent=2))
history=[]; starttime=time.perf_counter();best=(2,float('inf'))
def evaluate(step):
    global best
    model.eval()
    with torch.inference_mode():
        d,r,_,_=model(full.x,full.pos,full.edge_index,mask=fullmask)
        fk,_=fk_for_batch(full,d,quater=False,device='cuda',rotations_fmt='d6');fk=fk-fk[:,:1]
        pose=float(torch.linalg.vector_norm(fk-positions,dim=-1).mean())
        root=float(torch.linalg.vector_norm(r-roots,dim=-1).mean())
    rec={'step':step,'pose_percent_height':100*pose/height,'root_percent_height':100*root/height,
         'seconds':time.perf_counter()-starttime,'gpu_peak_allocated_mb':torch.cuda.max_memory_allocated()/2**20}
    history.append(rec);print(json.dumps(rec),flush=True)
    with (out/'history.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=rec.keys());writer.writeheader();writer.writerows(history)
    score=(0 if rec['pose_percent_height']<1 and rec['root_percent_height']<1 else 1, pose+root)
    if score<best:
        best=score
        torch.save({'model':model.state_dict(),'config':config,'step':step,'metrics':rec},out/'best.pt')
    model.train()
    return rec
initial=evaluate(0)
for step in range(1,args.steps+1):
    lo,hi,b,mask=batches[np.random.randint(len(batches))]
    optimizer.zero_grad(set_to_none=True)
    d,r,_,_=model(b.x,b.pos,b.edge_index,mask=mask)
    fk,_=fk_for_batch(b,d,quater=False,device='cuda',rotations_fmt='d6');fk=fk-fk[:,:1]
    distance=torch.linalg.vector_norm(fk-positions[lo:hi],dim=-1)
    rootloss=torch.linalg.vector_norm(r-roots[lo:hi],dim=-1).mean()
    matrices=d6_2_rotmat(d)
    relative=matrices.transpose(-1,-2)@rotations[lo:hi]
    cosine=((relative.diagonal(dim1=-2,dim2=-1).sum(-1)-1)/2).clamp(-1+1e-6,1-1e-6)
    angle=torch.acos(cosine).mean()
    velocity=torch.linalg.vector_norm(torch.diff(fk,dim=0)-torch.diff(positions[lo:hi],dim=0),dim=-1).mean()
    loss=100*distance.mean()+100*distance[:,children].mean()+5*angle+10*rootloss+velocity
    if not torch.isfinite(loss):raise RuntimeError(f'nonfinite loss step {step}')
    loss.backward()
    grad=torch.nn.utils.clip_grad_norm_(model.parameters(),1.0,error_if_nonfinite=True)
    optimizer.step();scheduler.step()
    if step==1 or step%100==0 or step==args.steps:
        rec=evaluate(step)
        if rec['pose_percent_height']<1 and rec['root_percent_height']<1:
            break
ckpt=torch.load(out/'best.pt',weights_only=True,map_location='cpu');model.load_state_dict(ckpt['model']);model.eval()
tok=Tokenizer(model.feature_list);tok.to('cuda');enc=tok.encode(a)
with torch.inference_mode(): d,r,_,_=model(enc.batch.x,enc.batch.pos,enc.batch.edge_index,mask=enc.mask)
result=tok.decode(enc.batch,d,r,enc.rest_pose)
save(str(out/'source.bvh'),a,names=names,frametime=meta[0]);save(str(out/'reconstruction.bvh'),result,names=names,frametime=meta[0])
np.savez_compressed(out/'motion.npz',source=a.positions,reconstruction=result.positions,parents=a.parents,fps=1/meta[0])
report={'initial':initial,'best':ckpt['metrics'],'last':history[-1],'elapsed_seconds':time.perf_counter()-starttime,
        'gate_pass':ckpt['metrics']['pose_percent_height']<1 and ckpt['metrics']['root_percent_height']<1,
        'training_steps':step,'limitation':'same clip training and evaluation; not retargeting generalization'}
(out/'report.json').write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)
