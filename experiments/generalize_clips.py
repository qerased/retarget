"""Predeclared multi-clip fine-tuning; held-out test is opened only after selection."""
import argparse,hashlib,json,time
from pathlib import Path
import numpy as np
import torch
from torch_geometric.data import Batch
from retarget.model import TransformerAutoEncoder,mask_from_batch
from retarget.pipeline import _retarget_animation_with_model
from retarget.tokenizer import Tokenizer
from retarget.utils.Animation import Animation,fk_for_batch
from retarget.utils.BVH import load,save
from retarget.utils.Quaternions import Quaternions,d6_2_rotmat
from scripts.fix_bandai_namco import modifyFile


def main():
    p=argparse.ArgumentParser();p.add_argument('workspace');args=p.parse_args();work=Path(args.workspace)
    manifest=json.loads((work/'manifest.json').read_text());protocol=manifest['protocol']
    out=work/'results';out.mkdir(exist_ok=False);prepared=work/'prepared';prepared.mkdir(exist_ok=True)
    if protocol['augmentation'] not in (False, True):raise ValueError('augmentation must be boolean')
    if protocol['augmentation']:
        from experiments.gauge_view import gauge_view
        from scipy.spatial.transform import Rotation
        aug_rng=np.random.default_rng(protocol['seed']+1000)
    entries=manifest['entries'];assert len({x['file'] for x in entries})==len(entries)
    assert len({x['raw_sha256'] for x in entries})==len(entries)
    torch.set_num_threads(8);torch.manual_seed(protocol['seed']);rng=np.random.default_rng(protocol['seed'])
    config={'encoder':{'d_model':128,'d_input':18,'nhead':8,'num_layers':4},'decoder':{'d_model':128,'d_input':6,'nhead':8,'num_layers':4}}
    model=TransformerAutoEncoder.build_from_config(config).cuda()
    initial=torch.load('models/local/good-wave-692_best_model.pt',weights_only=True,map_location='cpu');model.load_state_dict(initial,strict=True)
    tok=Tokenizer(model.feature_list);tok.to('cuda')
    inventory=[]
    for e in entries:
        raw=work/'inputs'/e['file'];assert hashlib.sha256(raw.read_bytes()).hexdigest()==e['raw_sha256']
        modifyFile(str(raw),str(prepared/e['file']))
        inventory.append(e|{'prepared_sha256':hashlib.sha256((prepared/e['file']).read_bytes()).hexdigest()})
    (out/'manifest.json').write_text(json.dumps(manifest|{'entries':inventory,'model':config},indent=2))
    def clip(e):
        a,names,meta=load(str(prepared/e['file']),ground_feet=False)
        assert len(a)>=2
        graphs=a.as_graph(feature_list=model.feature_list)
        b=Batch.from_data_list(graphs).to('cuda')
        h=float(np.ptp(a.rest_pose[:,1]));assert h>0
        return {'entry':e,'a':a,'names':names,'dt':meta[0],'graphs':graphs,'batch':b,'mask':mask_from_batch(b),'height':h,
          'positions':torch.tensor(a.positions-a.positions[:,:1],dtype=torch.float32,device='cuda'),
          'roots':torch.tensor(a.positions[:,:1],dtype=torch.float32,device='cuda'),
          'rotations':torch.tensor(a.rotations.transforms(),dtype=torch.float32,device='cuda'),
          'children':torch.tensor(np.where(a.parents==0)[0],device='cuda')}
    training=[clip(e) for e in entries if e['split']=='train'];validation=[clip(e) for e in entries if e['split']=='validation']
    # Reject exact prepared-motion duplicates across training/validation, including raw files with different formatting.
    fingerprints=[]
    for c in training+validation:
        fingerprints.append(hashlib.sha256(np.round(c['a'].positions,6).tobytes()+np.round(c['a'].rotations.qs,6).tobytes()).hexdigest())
    assert len(set(fingerprints))==len(fingerprints)
    for c in training:
        n=len(c['a']);bs=protocol['batch_size'];starts=list(range(0,max(1,n-bs+1),bs))
        if n>bs and starts[-1]!=n-bs:starts.append(n-bs)
        c['windows']=[]
        for lo in starts:
            hi=min(lo+bs,n);b=Batch.from_data_list(c['graphs'][lo:hi]).to('cuda');c['windows'].append((lo,hi,b,mask_from_batch(b)))
    def evaluate(c):
        b=c['batch']
        with torch.inference_mode():
            d,r,_,_=model(b.x,b.pos,b.edge_index,mask=c['mask'])
            fk,_=fk_for_batch(b,d,quater=False,device='cuda',rotations_fmt='d6');fk=fk-fk[:,:1]
        return {'file':c['entry']['file'],'frames':len(c['a']),
          'pose_percent':float(torch.linalg.vector_norm(fk-c['positions'],dim=-1).mean())*100/c['height'],
          'root_percent':float(torch.linalg.vector_norm(r-c['roots'],dim=-1).mean())*100/c['height']}
    model.eval();baseline={'train':[evaluate(c) for c in training],'validation':[evaluate(c) for c in validation]}
    (out/'baseline_train_validation.json').write_text(json.dumps(baseline,indent=2))
    optimizer=torch.optim.Adam(model.parameters(),lr=protocol['lr']);scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,protocol['steps'],eta_min=protocol['lr']/100)
    best=float('inf');history=[];t0=time.perf_counter()
    def validate(step):
        nonlocal best
        model.eval();metrics=[evaluate(c) for c in validation]
        score=float(np.mean([m['pose_percent']+m['root_percent'] for m in metrics]))
        record={'step':step,'validation_score':score,'clips':metrics,'seconds':time.perf_counter()-t0};history.append(record)
        (out/'history.json').write_text(json.dumps(history,indent=2));print(json.dumps(record),flush=True)
        if score<best:
            best=score;torch.save({'model':model.state_dict(),'config':config,'step':step,'validation':record},out/'best.pt')
        model.train()
    validate(0)
    for step in range(1,protocol['steps']+1):
        c=training[int(rng.integers(len(training)))];lo,hi,b,mask=c['windows'][int(rng.integers(len(c['windows'])))];optimizer.zero_grad(set_to_none=True)
        target_batch=b
        target_rotations=c['rotations'][lo:hi]
        if protocol['augmentation']:
            j=len(c['a'].parents)
            def draw_gauge():
                angles=aug_rng.uniform(-protocol['gauge_degrees'],protocol['gauge_degrees'],(j,3))
                if aug_rng.random()<protocol['identity_probability']:angles[:]=0
                return torch.tensor(Rotation.from_euler('XYZ',angles,degrees=True).as_matrix(),dtype=torch.float32,device='cuda')
            enc=gauge_view(b,c['a'].parents,draw_gauge());dec=gauge_view(b,c['a'].parents,draw_gauge())
            target_batch=b.clone();target_batch.offsets=dec.offsets;target_batch.pos=dec.pos
            target_rotations=d6_2_rotmat(dec.target_d6)
            d,r,_,_=model(enc.x,enc.pos,b.edge_index,rest_pose_decoder=dec.pos,mask=mask)
        else:
            d,r,_,_=model(b.x,b.pos,b.edge_index,mask=mask)
        fk,_=fk_for_batch(target_batch,d,quater=False,device='cuda',rotations_fmt='d6');fk=fk-fk[:,:1]
        dist=torch.linalg.vector_norm(fk-c['positions'][lo:hi],dim=-1)
        rel=d6_2_rotmat(d).transpose(-1,-2)@target_rotations
        angle=torch.acos(((rel.diagonal(dim1=-2,dim2=-1).sum(-1)-1)/2).clamp(-1+1e-6,1-1e-6)).mean()
        root=torch.linalg.vector_norm(r-c['roots'][lo:hi],dim=-1).mean()
        vel=torch.linalg.vector_norm(torch.diff(fk,dim=0)-torch.diff(c['positions'][lo:hi],dim=0),dim=-1).mean()
        loss=100*dist.mean()+100*dist[:,c['children']].mean()+5*angle+10*root+vel
        if not torch.isfinite(loss):raise RuntimeError('Nonfinite loss')
        loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1,error_if_nonfinite=True);optimizer.step();scheduler.step()
        if step%250==0 or step==protocol['steps']:validate(step)
    selected=torch.load(out/'best.pt',map_location='cpu',weights_only=True);selection={'step':selected['step'],'validation':selected['validation'],'training_seconds':time.perf_counter()-t0}
    (out/'selection_locked.json').write_text(json.dumps(selection,indent=2))
    # All configuration/checkpoint choices are now locked. No further optimizer updates.
    test=[clip(e) for e in entries if e['split']=='test']
    for c in test:
        fingerprint=hashlib.sha256(np.round(c['a'].positions,6).tobytes()+np.round(c['a'].rotations.qs,6).tobytes()).hexdigest()
        assert fingerprint not in fingerprints;fingerprints.append(fingerprint)
    model.load_state_dict(initial);model.eval();test_before=[evaluate(c) for c in test]
    model.load_state_dict(selected['model']);model.eval()
    summary=selection|{'baseline':baseline,'train_after':[evaluate(c) for c in training],
      'test_before':test_before,'test_after':[evaluate(c) for c in test],'retarget':'synthetic altered humanoid, no ground truth'}
    for c in test:
        a=c['a'];names=c['names'];case=out/Path(c['entry']['file']).stem;case.mkdir()
        # Predeclared stress target: change proportions and remove Chest (21 -> 20).
        removed=names.index('Chest');keep=[i for i in range(len(names)) if i!=removed];index={old:new for new,old in enumerate(keep)};offsets=a.offsets.copy()
        for i,name in enumerate(names):
            if any(s in name for s in ('Arm','Hand','Shoulder')):offsets[i]*=1.4
            elif any(s in name for s in ('Leg','Foot','Toes')):offsets[i]*=.8
            elif i:offsets[i]*=1.2
        parents=[]
        for i in keep:
            parent=int(a.parents[i])
            if parent==removed:offsets[i]+=offsets[removed];parent=int(a.parents[removed])
            parents.append(-1 if parent<0 else index[parent])
        target=Animation(Quaternions.id((1,len(keep))),np.zeros((1,len(keep),3)),np.asarray(a.orients)[keep].copy(),offsets[keep],np.array(parents))
        reconstruction=_retarget_animation_with_model(model,tok,a)
        retargeted=_retarget_animation_with_model(model,tok,a,target)
        for label,anim,labels in [('source',a,names),('reconstruction',reconstruction,names),('retargeted',retargeted,[names[i] for i in keep]),('target_rest',target,[names[i] for i in keep])]:
            assert np.isfinite(anim.positions).all();save(str(case/(label+'.bvh')),anim,names=labels,frametime=c['dt'])
        np.savez_compressed(case/'motion.npz',source=a.positions,reconstruction=reconstruction.positions,retargeted=retargeted.positions,target_rest=target.positions,source_parents=a.parents,target_parents=target.parents,fps=1/c['dt'])
        (case/'report.json').write_text(json.dumps({'clip':c['entry']['file'],'split':'held out from OUR fine-tuning','unknown_pretraining_overlap':True,'target':'arms1.4 legs0.8 torso1.2 Chest removed; no paired ground truth'},indent=2))
    (out/'report.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary),flush=True)

if __name__=='__main__':main()
