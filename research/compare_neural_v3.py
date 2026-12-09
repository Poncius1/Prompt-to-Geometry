"""Export matched-prompt assets and a blank visual-rating sheet. No synthetic quality scores."""
import argparse
import csv
import json
from time import perf_counter

from forge3d.backends import NeuralGenerator, QwenGenerator, release_models, validate_intent
from forge3d.dataset import ROOT
from forge3d.dataset_v3 import PREFIX_V3
from forge3d.model import MODEL_V3, TextGenerator
from forge3d.pipeline import build_neural_asset, build_plan_asset
from forge3d.plans import parse_plan

PROMPTS = ['Create a small wooden cart.', 'Create a pine tree.', 'Create a traffic cone.',
           'A small medieval house with a triangular roof and a wooden door.', 'A treasure chest with golden decorations.',
           'A wooden barrel.', 'A cute low-poly fantasy dragon.']


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--limit',type=int,default=7)
    parser.add_argument('--steps',type=int,default=32)
    parser.add_argument('--budget',type=int,default=5000)
    parser.add_argument('--guidance',type=float,default=12)
    parser.add_argument('--seed',type=int,default=42)
    parser.add_argument('--models',nargs='+',choices=['v3','qwen','shap-e'],default=['v3','qwen','shap-e'])
    args=parser.parse_args()
    if not 1<=args.limit<=len(PROMPTS) or args.steps<1 or args.budget<0:
        parser.error('Invalid benchmark arguments.')
    folder=ROOT/'artifacts'/'neural_comparison_v3'
    folder.mkdir(parents=True,exist_ok=True)
    results=[]
    factories={'v3':lambda:TextGenerator(MODEL_V3,prefix=PREFIX_V3),'qwen':QwenGenerator,'shap-e':NeuralGenerator}
    for name in dict.fromkeys(args.models):
        try:
            model=factories[name]()
        except Exception as exc:
            for prompt in PROMPTS[:args.limit]:
                results.append({'prompt':prompt,'backend':name,'success':False,'error':f'Initialization: {exc}'})
            print(name,'initialization failed:',exc)
            continue
        try:
            if name=='shap-e':
                model.generate('A wooden cube.',args.seed,args.steps,args.guidance)
            elif name=='v3':
                model.generate('Create a cylinder.',max_new_tokens=96)
            else:
                model.generate('Create a cylinder.')
        except Exception as exc:
            print('Warm-up warning:',exc)
        for prompt in PROMPTS[:args.limit]:
            row={'prompt':prompt,'backend':name,'success':False}
            start=perf_counter()
            try:
                if name=='shap-e':
                    mesh=model.generate(prompt,args.seed,args.steps,args.guidance)
                    asset=build_neural_asset(mesh,prompt,perf_counter()-start,args.seed,args.steps,args.guidance,args.budget)
                else:
                    raw=model.generate(prompt,args.seed,0,max_new_tokens=96) if name=='v3' else model.generate(prompt,args.seed,0)
                    row['raw_plan']=raw
                    elapsed=perf_counter()-start
                    plan=validate_intent(prompt,parse_plan(raw))
                    asset=build_plan_asset(plan,prompt,name,elapsed,args.seed,0,16,1)
                row.update(success=True,metrics=asset.metrics,glb=str(asset.glb))
            except Exception as exc:
                row['error']=f'{type(exc).__name__}: {exc}'
            results.append(row)
            print(json.dumps(row,ensure_ascii=False))
        del model
        release_models({})
        (folder/'results.json').write_text(json.dumps(results,indent=2,ensure_ascii=False),encoding='utf-8')
    (folder/'results.json').write_text(json.dumps(results,indent=2,ensure_ascii=False),encoding='utf-8')
    with (folder/'visual_rating.csv').open('w',newline='',encoding='utf-8-sig') as file:
        fields=['prompt','backend','success','glb','semantic_fidelity_1_to_5','visual_quality_1_to_5','game_usability_1_to_5','reviewer_notes']
        writer=csv.DictWriter(file,fieldnames=fields)
        writer.writeheader()
        for row in results:
            writer.writerow({k:row.get(k,'') for k in fields})
    print('Results:',folder)


if __name__=='__main__':
    main()
