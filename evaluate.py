"""Evaluate model outputs without hiding failures behind the UI guard."""
import argparse
import csv
import json
from collections import defaultdict
from time import perf_counter

import numpy as np

from forge3d.backends import QwenGenerator, release_models, validate_intent
from forge3d.dataset import ROOT, read_split
from forge3d.dataset_v3 import DATA_V3, PREFIX_V3, challenge_rows
from forge3d.dataset_v2 import DEFAULTS as LEGACY_DEFAULTS, program_for
from forge3d.geometry import compile_program, parse_program
from forge3d.model import MODEL_V2, MODEL_V3, TextGenerator
from forge3d.plans import compile_plan, parse_plan


def signature(program):
    return tuple(c.kind for c in parse_program(program))


def evaluate_row(model, name, row):
    start=perf_counter()
    raw=''
    error=''
    result={'id':row['id'],'language':row['language'],'profile':row['profile'],'category':row['category'],
            'prompt':row['prompt'],'target':row['target'],'prediction':'','latency_s':None,'supported':row['category']!='UNSUPPORTED',
            'abstained':False,'valid_plan':False,'compiled':False,'category_match':None,'exact_plan':None,'guard_accepted':None,
            'legacy_signature_match':None,'extent_mae_m':None,'triangles':None,'error':''}
    try:
        raw=model.generate(row['prompt'],max_new_tokens=96) if name=='v3' else model.generate(row['prompt'])
        result['latency_s']=perf_counter()-start
        result['prediction']=raw
        result['abstained']=raw.strip()=='UNSUPPORTED'
        if result['abstained']:
            result['category_match']=not result['supported'] if name!='v2' else None
            result['exact_plan']=not result['supported'] if name!='v2' else None
            return result
        reference=parse_plan(row['target']) if result['supported'] else None
        if name=='v2':
            commands=parse_program(raw)
            result['valid_plan']=True
            scene=compile_program(raw,16)
            if reference and reference.kind in LEGACY_DEFAULTS:
                expected=signature(program_for(reference.kind,reference.parameters,reference.color))
                result['legacy_signature_match']=tuple(c.kind for c in commands)==expected
        else:
            plan=parse_plan(raw)
            result['valid_plan']=True
            result['category_match']=bool(reference and plan.kind==reference.kind)
            result['exact_plan']=bool(reference and plan==reference)
            try:
                validate_intent(row['prompt'],plan)
                result['guard_accepted']=True
            except ValueError:
                result['guard_accepted']=False
            scene=compile_plan(plan,16,1)
            if reference and reference.kind in LEGACY_DEFAULTS:
                if plan.kind in LEGACY_DEFAULTS:
                    result['legacy_signature_match']=signature(program_for(plan.kind,plan.parameters,plan.color))==signature(program_for(reference.kind,reference.parameters,reference.color))
                else:
                    result['legacy_signature_match']=False
        result['compiled']=True
        result['triangles']=sum(len(mesh.faces) for mesh in scene.geometry.values())
        if reference and (result['category_match'] or result['legacy_signature_match']):
            # v2 lacks the v3 recipe details; report conditional extents rather than absolute prompt fidelity.
            result['extent_mae_m']=float(np.abs(scene.extents-compile_plan(reference,16,1).extents).mean())
    except Exception as exc:
        result['error']=f'{type(exc).__name__}: {exc}'
        if result['latency_s'] is None:
            result['latency_s']=perf_counter()-start
    return result


def summarize(rows, name="v3"):
    supported=[r for r in rows if r['supported']]
    unsupported=[r for r in rows if not r['supported']]
    def rate(items,key):
        vals=[r[key] for r in items if r[key] is not None]
        return sum(bool(v) for v in vals)/len(vals) if vals else None
    def mean(items,key):
        vals=[r[key] for r in items if r[key] is not None]
        return float(np.mean(vals)) if vals else None
    legacy=[r for r in supported if r['category'] in LEGACY_DEFAULTS]
    # Failed/abstained outputs count as failures on supported prompts. For v2 no semantic category label is inferred.
    model_has_category=name!='v2'
    model_has_plan=name!='v2'
    return {'samples':len(rows),'supported_samples':len(supported),'unsupported_samples':len(unsupported),
            'supported_valid_rate':rate(supported,'valid_plan'),'supported_compile_rate':rate(supported,'compiled'),
            'supported_category_accuracy':sum(r['category_match'] is True for r in supported)/len(supported) if supported and model_has_category else None,
            'supported_exact_plan_rate':sum(r['exact_plan'] is True for r in supported)/len(supported) if supported and model_has_plan else None,
            'unsupported_recall':rate(unsupported,'abstained'),'supported_false_abstain_rate':rate(supported,'abstained'),
            'guarded_compile_rate':sum(r['guard_accepted'] is True and r['compiled'] for r in supported)/len(supported) if supported and model_has_plan else None,
            'legacy_signature_rate':sum(r['legacy_signature_match'] is True for r in legacy)/len(legacy) if legacy else None,'legacy_signature_samples':len(legacy),
            'mean_latency_s':mean(rows,'latency_s'),'conditional_extent_mae_m':mean(supported,'extent_mae_m'),
            'extent_sample_count':sum(r['extent_mae_m'] is not None for r in supported)}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--model',choices=['v2','v3','qwen','both','all'],default='v3')
    parser.add_argument('--challenge',action='store_true')
    parser.add_argument('--limit',type=int,default=200)
    args=parser.parse_args()
    if args.limit<1:
        parser.error('--limit must be positive')
    source=challenge_rows() if args.challenge else read_split(DATA_V3,'test')
    unique={}
    for row in source:
        unique.setdefault(row['prompt'].casefold(),row)
    rows=list(unique.values())[:args.limit]
    folder=ROOT/'artifacts'/('challenge_v3' if args.challenge else 'experiments_v3')
    folder.mkdir(parents=True,exist_ok=True)
    names=['v3','qwen'] if args.model=='both' else ['v2','v3','qwen'] if args.model=='all' else [args.model]
    for name in names:
        path=MODEL_V3 if name=='v3' else MODEL_V2
        if name!='qwen' and not path.exists():
            raise SystemExit(f'Checkpoint missing: {path}')
        model=QwenGenerator() if name=='qwen' else TextGenerator(path,prefix=PREFIX_V3) if name=='v3' else TextGenerator(path)
        # Warm-up excluded from measured latency.
        try:
            model.generate('Create a wooden cart.')
        except Exception as exc:
            print('Warm-up warning:',exc)
        results=[evaluate_row(model,name,row) for row in rows]
        summary=summarize(results,name)
        groups=defaultdict(list)
        for row in results:
            for field in ('language','profile','category'):
                groups[f'{field}:{row[field]}'].append(row)
        summary['groups']={key:summarize(group,name) for key,group in sorted(groups.items())}
        summary['notes']='Legacy signature is a primitive-sequence proxy on common families, not semantic accuracy; bench and bridge share signatures. v3/Qwen category labels are model plans, not visual ratings.'
        with (folder/f'{name}.csv').open('w',newline='',encoding='utf-8-sig') as file:
            writer=csv.DictWriter(file,fieldnames=list(results[0]))
            writer.writeheader()
            writer.writerows(results)
        (folder/f'{name}_summary.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False),encoding='utf-8')
        print(name,json.dumps(summary,indent=2))
        del model
        release_models({})


if __name__=='__main__':
    main()
