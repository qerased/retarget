"""Bake BoneViz rest geometry into a neutral-frame BVH target (not FBX skin export).

Input JSON is emitted by export_boneviz_rest.cpp linked to BoneViz. Select the
explicit Armature component; never connect the unrelated symmetryfix1 root.
All named descendants, including named *_end nodes, are retained. The model uses
positions/parents only, so local FBX rest rotations are baked into edge vectors.
"""
import argparse,hashlib,json
from pathlib import Path

def main():
 p=argparse.ArgumentParser();p.add_argument('dump');p.add_argument('output');p.add_argument('--root',default='Armature');a=p.parse_args();raw=Path(a.dump).read_bytes();joints=json.loads(raw)['joints'];roots=[j for j in joints if j['name']==a.root]
 if len(roots)!=1:raise ValueError('Expected exactly one explicit root')
 root=roots[0];byid={j['id']:j for j in joints};children={j['id']:[] for j in joints}
 for j in joints:
  if j['parent'] in children:children[j['parent']].append(j['id'])
 keep=[]
 def visit(k):
  keep.append(k)
  for c in children[k]:visit(c)
 visit(root['id']);lines=['HIERARCHY'];offsets=[]
 def emit(k,depth):
  j=byid[k];name=j['name']
  if any(ch.isspace() for ch in name):raise ValueError('BVH names must not contain whitespace')
  pad='\t'*depth;isroot=k==root['id'];off=[0.,0.,0.] if isroot else [x-y for x,y in zip(j['position'],byid[j['parent']]['position'])];offsets.append(off)
  lines.extend([pad+('ROOT ' if isroot else 'JOINT ')+name,pad+'{',pad+'\tOFFSET '+' '.join(f'{v:.12g}' for v in off),pad+'\tCHANNELS '+('6 Xposition Yposition Zposition ' if isroot else '3 ')+'Xrotation Yrotation Zrotation'])
  for c in children[k]:emit(c,depth+1)
  if not children[k]:lines.extend([pad+'\tEnd Site',pad+'\t{',pad+'\t\tOFFSET 0 0 0',pad+'\t}'])
  lines.append(pad+'}')
 emit(root['id'],0);lines+=['MOTION','Frames: 2','Frame Time: 0.033333333333', ' '.join(['0']*(3+3*len(keep))), ' '.join(['0']*(3+3*len(keep)))];out=Path(a.output);out.parent.mkdir(parents=True,exist_ok=True);out.write_text('\n'.join(lines)+'\n')
 # Sum baked edge vectors to verify every selected position relative to root.
 reconstructed={};maximum=0.
 for k,off in zip(keep,offsets):
  reconstructed[k]=off if k==root['id'] else [x+y for x,y in zip(reconstructed[byid[k]['parent']],off)]
  expected=[x-y for x,y in zip(byid[k]['position'],root['position'])]
  maximum=max(maximum,max(abs(x-y) for x,y in zip(reconstructed[k],expected)))
 if maximum>1e-8:raise ValueError('Rest geometry reconstruction failed')
 audit={'source_dump_sha256':hashlib.sha256(raw).hexdigest(),'root':a.root,'joint_count':len(keep),'kept_names':[byid[k]['name'] for k in keep],'excluded_nodes':[j['name'] for j in joints if j['id'] not in keep], 'removed_world_origin':root['position'],'rest_geometry_max_abs_error':maximum,'basis':'world-aligned local frames; rest rotations baked into offsets','scope':'BoneViz displayed rest geometry; no FBX skin deformation roundtrip claim','output_sha256':hashlib.sha256(out.read_bytes()).hexdigest()}
 out.with_suffix('.audit.json').write_text(json.dumps(audit,indent=2));print(json.dumps(audit))

if __name__=='__main__':main()
