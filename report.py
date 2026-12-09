"""Create presentation-ready charts from actual local run files."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from forge3d.dataset import ROOT

COLORS=['#4f46e5','#0d9488','#d97706','#64748b']


def save(fig,path):
    path.parent.mkdir(parents=True,exist_ok=True)
    fig.tight_layout()
    fig.savefig(path,dpi=180,bbox_inches='tight',facecolor='white')
    plt.close(fig)


def bars(path,title,labels,series,ylabel='Percentage (%)',percent=True):
    fig,ax=plt.subplots(figsize=(10,5.4))
    x=np.arange(len(labels))
    width=.74/max(len(series),1)
    for i,(name,values) in enumerate(series.items()):
        positions=x+(i-(len(series)-1)/2)*width
        values=[np.nan if v is None else v for v in values]
        container=ax.bar(positions,values,width*.94,label=name,color=COLORS[i%len(COLORS)])
        ax.bar_label(container,labels=[f'{v:.1f}%' if percent and np.isfinite(v) else f'{v:g}' if np.isfinite(v) else '' for v in values],fontsize=9,padding=3)
    ax.set_title(title,loc='left',fontweight='bold',fontsize=15,pad=14)
    ax.set_xticks(x,labels)
    ax.set_ylabel(ylabel)
    if percent:
        ax.set_ylim(0,117)
    ax.grid(axis='y',alpha=.18)
    ax.set_axisbelow(True)
    ax.spines[['top','right']].set_visible(False)
    if len(series)>1:
        ax.legend(loc='upper center',ncol=len(series),frameon=False)
    save(fig,path)


def loss_plot(history,path,title):
    fig,ax=plt.subplots(figsize=(9,5))
    plotted=False
    for i,(key,label) in enumerate([('loss','Training'),('eval_loss','Validation')]):
        points=[(r['step'],r[key]) for r in history if key in r and 'step' in r]
        if points:
            x,y=zip(*points)
            ax.plot(x,y,marker='.',markersize=3,label=label,color=COLORS[i])
            plotted=True
    if not plotted:
        plt.close(fig)
        return
    ax.set(xlabel='Optimizer step',ylabel='Loss')
    ax.set_title(title,loc='left',fontweight='bold',fontsize=15)
    ax.grid(alpha=.18)
    ax.legend(frameon=False)
    ax.spines[['top','right']].set_visible(False)
    save(fig,path)


def write_csv(path,rows):
    if not rows:
        return
    fields=list(dict.fromkeys(k for row in rows for k in row))
    with path.open('w',encoding='utf-8-sig',newline='') as file:
        writer=csv.DictWriter(file,fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main():
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--run-name',default='v3')
    args=parser.parse_args()
    root=ROOT/'artifacts'
    output=root/'reports'
    output.mkdir(parents=True,exist_ok=True)
    for run in ('checkpoints','checkpoints_v2',f'checkpoints_{args.run_name}'):
        path=root/run/'history.json'
        if path.exists():
            loss_plot(json.loads(path.read_text(encoding='utf-8')),output/f'{run}_loss.png',f'Training curves · {run}')
    overview=[]
    for exp in ('experiments_v3','challenge_v3'):
        data={name:json.loads((root/exp/f'{name}_summary.json').read_text(encoding='utf-8')) for name in ('v2','v3','qwen') if (root/exp/f'{name}_summary.json').exists()}
        if not data:
            continue
        for name,s in data.items():
            overview.append({'experiment':exp,'backend':name,**{k:v for k,v in s.items() if k not in ('groups','notes')}})
        metrics=['supported_compile_rate','supported_category_accuracy','supported_exact_plan_rate','unsupported_recall']
        labels=['Compiled\nsupported','Category\nsupported','Exact plan\nsupported','Unsupported\nrecall']
        series={n:[None if s.get(k) is None else 100*s[k] for k in metrics] for n,s in data.items() if n!='v2'}
        if series:
            bars(output/f'{exp}_quality.png',f'{exp} · model outputs',labels,series)
        if any(s.get('legacy_signature_rate') is not None for s in data.values()):
            bars(output/f'{exp}_legacy_proxy.png',f'{exp} · shared-family primitive signature proxy',['Signature match'],{n:[None if s.get('legacy_signature_rate') is None else 100*s['legacy_signature_rate']] for n,s in data.items()})
        languages={name:[None if s.get('groups',{}).get('language:'+lang,{}).get('supported_category_accuracy') is None else 100*s['groups']['language:'+lang]['supported_category_accuracy'] for lang in ('en','es')] for name,s in data.items() if name!='v2'}
        if languages:
            bars(output/f'{exp}_languages.png',f'{exp} · supported category by language',['English','Español'],languages)
    write_csv(output/'evaluation_summary.csv',overview)
    path=root/'neural_comparison_v3'/'results.json'
    if path.exists():
        rows=json.loads(path.read_text(encoding='utf-8'))
        flat=[{**{k:v for k,v in row.items() if k!='metrics'},**row.get('metrics',{})} for row in rows]
        write_csv(output/'mesh_comparison.csv',flat)
        names=list(dict.fromkeys(r['backend'] for r in rows))
        prompts=list(dict.fromkeys(r['prompt'] for r in rows))
        short=[f'P{i+1}' for i in range(len(prompts))]
        for key,label in [('triangles','Triangles'),('inference_seconds','Inference (s)'),('glb_bytes','GLB bytes')]:
            series={n:[next((r['metrics'][key] for r in rows if r['backend']==n and r['prompt']==p and r.get('success')),None) for p in prompts] for n in names}
            bars(output/f'mesh_{key}.png',f'Matched prompts · {label}',short,series,label,False)
        (output/'prompt_key.txt').write_text('\n'.join(f'{k}: {p}' for k,p in zip(short,prompts)),encoding='utf-8')
    print('Reports saved to:',output)


if __name__=='__main__':
    main()
