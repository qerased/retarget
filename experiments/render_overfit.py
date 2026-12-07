"""Render single-clip results without smoothing; camera follows source XZ only."""
import argparse,csv,json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Line3DCollection
p=argparse.ArgumentParser();p.add_argument('directory');args=p.parse_args();out=Path(args.directory)
with (out/'history.csv').open() as f:history=list(csv.DictReader(f))
fig,axs=plt.subplots(1,2,figsize=(11,4),layout='constrained')
for ax,key,title in zip(axs,['pose_percent_height','root_percent_height'],['Root-relative pose error','Absolute root trajectory error']):
    ax.plot([int(x['step']) for x in history],[float(x[key]) for x in history],color='#147d92')
    ax.axhline(1,color='#bd5a35',linestyle='--',label='1% diagnostic target')
    ax.set_yscale('log');ax.set(xlabel='Optimizer steps',ylabel='% of rest height',title=title);ax.grid(alpha=.2);ax.legend()
fig.suptitle('Training and evaluation on the SAME clip — not a generalization test')
fig.savefig(out/'learning.png',dpi=160);plt.close(fig)
config=json.loads((out/'config.json').read_text())
data=np.load(out/'motion.npz');source=data['source'];pred=data['reconstruction'];parents=data['parents'];fps=float(data['fps'])
t=np.arange(len(source))/fps
fig,ax=plt.subplots(figsize=(11,4),layout='constrained')
for i,(c,l) in enumerate(zip(['#2c7fb8','#41ab5d','#d95f0e'],'XYZ')):
    ax.plot(t,source[:,0,i],color=c,label=f'Source {l}')
    ax.plot(t,pred[:,0,i],color=c,linestyle='--',label=f'Prediction {l}')
ax.set(xlabel='Time (s)',ylabel='Model units',title='Absolute root trajectory — no alignment');ax.legend(ncol=3);ax.grid(alpha=.2)
fig.savefig(out/'trajectory.png',dpi=160);plt.close(fig)
frames=out/'frames';frames.mkdir(exist_ok=True)
# Both panels use the SOURCE root for camera translation: prediction errors remain visible.
s=source.copy();r=pred.copy()
for seq in (s,r):
    seq[:,:,0]-=source[:,0:1,0];seq[:,:,2]-=source[:,0:1,2]
    seq[:,:,1]-=np.percentile(source[:,:,1].min(1),5)
coords=np.concatenate([s.reshape(-1,3),r.reshape(-1,3)])
radius=max(.65,float(np.abs(coords[:,[0,2]]).max())*1.1)
ylow=min(0,float(coords[:,1].min())-.05);yhigh=float(coords[:,1].max())+.1
edges=[(int(parent),i) for i,parent in enumerate(parents) if parent>=0]
fig=plt.figure(figsize=(12.8,7.2),dpi=100,facecolor='#101727');artists=[]
fig.text(.05,.94,'SINGLE-CLIP TRAINING ON NVIDIA THOR',color='white',fontsize=20)
label='From scratch' if config['init']=='scratch' else 'Fine-tuned published weights'
fig.text(.05,.89,label+' · same clip used for training and evaluation · no smoothing / IK',color='#b4c3d6',fontsize=11)
for i,(title,color) in enumerate([('SOURCE','#55c7ef'),('RECONSTRUCTION','#76df9b')]):
    ax=fig.add_axes([.02+i*.49,.14,.47,.68],projection='3d',facecolor='#101727')
    ax.set(xlim=(-radius,radius),ylim=(-radius,radius),zlim=(ylow,yhigh));ax.set_axis_off()
    ax.set_box_aspect((2*radius,2*radius,yhigh-ylow));ax.view_init(15,-65);ax.set_title(title,color=color)
    for line in np.linspace(-radius,radius,7):ax.plot([-radius,radius],[line,line],[0,0],color='#31415a',lw=.6)
    lc=Line3DCollection([],colors=color,linewidths=3);ax.add_collection3d(lc,autolim=False)
    ghost=Line3DCollection([],colors='#a1adc3',linewidths=1,alpha=.3);ax.add_collection3d(ghost,autolim=False)
    artists.append((lc,ghost))
fig.text(.05,.055,'Bandai Namco Research motion data · CC BY-NC 4.0 | Learnable Flattening research fork',color='#9aacc2',fontsize=9)
stamp=fig.text(.75,.89,'',color='white')
for k,f in enumerate(range(0,len(s),2)):
    stamp.set_text(f'{f/fps:.2f} / {len(s)/fps:.2f} s')
    for i,seq in enumerate((s,r)):
        xyz=seq[f][:,[0,2,1]];artists[i][0].set_segments([[xyz[a],xyz[b]] for a,b in edges])
        if i:
            xyz=s[f][:,[0,2,1]];artists[i][1].set_segments([[xyz[a],xyz[b]] for a,b in edges])
    fig.savefig(frames/f'{k:05d}.png',facecolor=fig.get_facecolor())
    if f==len(s)//2//2*2:fig.savefig(out/'preview.png',facecolor=fig.get_facecolor())
plt.close(fig)
print(json.dumps({'frames':k+1,'video_fps':fps/2}))
