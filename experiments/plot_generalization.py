"""Plot validation history and the locked test evaluation."""
import argparse,json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def main():
 p=argparse.ArgumentParser();p.add_argument('workspace');a=p.parse_args();out=Path(a.workspace)/'results'
 report=json.loads((out/'report.json').read_text());history=json.loads((out/'history.json').read_text())
 fig,axes=plt.subplots(1,2,figsize=(11,4),layout='constrained')
 names=['Walk (195 frames)','Run (24 frames)','Dance (1901 frames)'];x=np.arange(3)
 for ax,key,title in zip(axes,['pose_percent','root_percent'],['Root-relative pose error','Absolute root error']):
  before=[m[key] for m in report['test_before']];after=[m[key] for m in report['test_after']]
  ax.bar(x-.18,before,width=.36,label='Published weights',color='#8597ad');ax.bar(x+.18,after,width=.36,label='Fine-tuned',color='#218a75')
  for i,v in enumerate(after):ax.text(i+.18,v+.7,f'{v:.2f}%',ha='center',fontsize=9)
  ax.set_xticks(x,names,rotation=12);ax.set(ylabel='% of source rest height',title=title);ax.legend();ax.grid(axis='y',alpha=.2)
 fig.suptitle('Excluded from our fine-tuning; overlap with author pretraining unknown')
 fig.savefig(out/'test_comparison.png',dpi=150);plt.close(fig)
 fig,axes=plt.subplots(1,2,figsize=(11,4),layout='constrained')
 for ax,key,title in zip(axes,['pose_percent','root_percent'],['Validation pose','Validation root']):
  for i,label in enumerate(['Walk / happy','Run / happy']):ax.plot([r['step'] for r in history],[r['clips'][i][key] for r in history],label=label)
  ax.axvline(report['step'],linestyle='--',color='black',alpha=.5,label='Selected checkpoint');ax.set_yscale('log');ax.set(xlabel='Optimizer steps',ylabel='% of rest height',title=title);ax.legend();ax.grid(alpha=.2)
 fig.savefig(out/'validation.png',dpi=150);plt.close(fig)

if __name__=='__main__':main()
