"""Collect controlled comparisons without changing the trained models."""
import argparse
import csv
import json
from pathlib import Path
from uuid import uuid4

from forge3d.dataset import ROOT
from forge3d.hybrid import HybridGenerator, condition_prompt

PROMPTS = [('es', 'Un pequeño cofre de madera con herrajes dorados.'),
           ('es', 'Un automóvil deportivo rojo con ventanas oscuras.'),
           ('es', 'Un pequeño dragón verde de fantasía con dos alas.')]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--experiment', choices=['engines', 'controls'], default='engines')
    parser.add_argument('--limit', type=int, default=3, choices=[1, 2, 3])
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--steps', type=int, default=32)
    parser.add_argument('--budget', type=int, default=10000)
    parser.add_argument('--reference', type=Path, help='Optional image for a single matched object (limit 1).')
    parser.add_argument('--prompt', help='Description of the uploaded reference, for limit 1.')
    args = parser.parse_args()
    if args.prompt and args.limit != 1:
        parser.error('Custom prompt requires limit 1.')
    if args.reference and (args.limit != 1 or args.experiment != 'engines' or not args.reference.is_file()):
        parser.error('Reference requires engines, limit 1 and an existing image.')
    folder = ROOT / 'artifacts' / 'final_experiments' / uuid4().hex[:12]
    folder.mkdir(parents=True)
    engine = HybridGenerator()
    rows = []
    for language, prompt in ([('es', args.prompt)] if args.prompt else PROMPTS[:args.limit]):
        if args.experiment == 'engines':
            variants = [('shap-e', args.seed, args.steps, 10, args.budget), ('hunyuan', args.seed, args.steps, 5, args.budget)]
        else:
            variants = [('shap-e', args.seed, args.steps, g, args.budget) for g in (5, 10, 15)]
            variants += [('shap-e', args.seed + 1, args.steps, 10, args.budget)]
        try:
            conditioning = engine.prepare(prompt, language, True, True, args.seed, 0, .9)
            preparation_error = None
        except Exception as exc:
            preparation_error = str(exc)
        for renderer, seed, steps, guidance, budget in variants:
            row = dict(prompt=prompt, renderer=renderer, seed=seed, steps=steps, guidance=guidance, budget=budget, success=False)
            try:
                if preparation_error:
                    raise RuntimeError(preparation_error)
                output, metadata = engine.generate(conditioning, seed, steps, guidance, budget, renderer,
                                                   reference=str(args.reference) if args.reference and renderer == 'hunyuan' else None)
                row.update(metadata['metrics'], success=True, glb=str(output / 'asset.glb'), metadata=str(output / 'metadata.json'), effective=metadata['actual_prompt'], plan_status=conditioning.plan_status, reference_source=metadata['reference_source'])
            except Exception as exc:
                row['error'] = f'{type(exc).__name__}: {exc}'
                engine.release_gpu()
            rows.append(row)
            print(json.dumps(row, ensure_ascii=False), flush=True)
            (folder / 'results.json').write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding='utf-8')
    fields = sorted(set().union(*(row.keys() for row in rows)))
    with (folder / 'metrics.csv').open('w', encoding='utf-8-sig', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    with (folder / 'visual_review.csv').open('w', encoding='utf-8-sig', newline='') as file:
        fields = ['prompt', 'renderer', 'seed', 'steps', 'guidance', 'success', 'glb', 'fidelity_1_to_5', 'quality_1_to_5', 'notes']
        writer = csv.DictWriter(file, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)
    print('Results:', folder)


if __name__ == '__main__':
    main()
