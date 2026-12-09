import argparse
import csv
import json
from time import perf_counter

import numpy as np

from forge3d.dataset import DATA_DIR, ROOT, read_split
from forge3d.geometry import GeometryError, compile_program, mesh_metrics, parse_program
from forge3d.model import BASE_MODEL, MODEL_DIR, MODEL_V2, TextGenerator
from forge3d.dataset_v2 import DATA_V2
from forge3d.backends import release_models
from forge3d.legacy_qwen import QwenGenerator
from forge3d.challenge import challenge_rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', choices=['base', 'trained', 'both', 'v1', 'v2', 'qwen', 'all'], default='both')
    parser.add_argument('--version', choices=['1', '2'], default='2')
    parser.add_argument('--challenge', action='store_true')
    parser.add_argument('--limit', type=int, default=48)
    args = parser.parse_args()
    if args.limit < 1:
        parser.error('--limit must be positive')
    rows = (challenge_rows() if args.challenge else read_split(DATA_V2 if args.version == '2' else DATA_DIR, 'test'))[:args.limit]
    folder = ROOT / 'artifacts' / ('challenge_v2' if args.challenge else 'experiments_v2' if args.version == '2' else 'experiments')
    folder.mkdir(parents=True, exist_ok=True)
    trained = MODEL_V2 if args.version == '2' else MODEL_DIR
    candidates = {'base': BASE_MODEL, 'trained': trained, 'v1': MODEL_DIR, 'v2': MODEL_V2, 'qwen': None}
    selected = ['base', 'trained'] if args.model == 'both' else ['base', 'v1', 'v2', 'qwen'] if args.model == 'all' else [args.model]
    for name in selected:
        path = candidates[name]
        if path is not None and path != BASE_MODEL and not path.exists():
            raise SystemExit(f'Missing checkpoint: {path}')
        model = QwenGenerator() if name == 'qwen' else TextGenerator(path)
        results = []
        for row in rows:
            start = perf_counter()
            output = model.generate(row['prompt'])
            result = {'id': row['id'], 'language': row.get('language','en'), 'profile': row.get('profile','explicit'), 'asset_category': row['category'], 'prompt': row['prompt'], 'target': row['target'], 'prediction': output,
                      'inference_seconds': perf_counter() - start, 'valid': False, 'compiled': False,
                      'category_correct': False, 'exact_match': False, 'extent_mae_m': None, 'triangles': None, 'error': ''}
            try:
                commands = parse_program(output)
                target = parse_program(row['target'])
                result['valid'] = True
                result['category_correct'] = [c.kind for c in commands] == [c.kind for c in target]
                result['exact_match'] = commands == target
                scene = compile_program(output)
                reference = compile_program(row['target'])
                result['compiled'] = True
                result['triangles'] = mesh_metrics(scene)['triangles']
                result['extent_mae_m'] = float(np.abs(scene.extents - reference.extents).mean())
            except GeometryError as exc:
                result['error'] = str(exc)
            results.append(result)
        with (folder / f'{name}.csv').open('w', newline='', encoding='utf-8') as file:
            writer = csv.DictWriter(file, fieldnames=list(results[0]))
            writer.writeheader()
            writer.writerows(results)
        summary = {key + '_rate': sum(r[key] for r in results) / len(results)
                   for key in ('valid', 'compiled', 'category_correct', 'exact_match')}
        valid_errors = [r['extent_mae_m'] for r in results if r['compiled'] and r['category_correct']]
        summary |= {'samples': len(results), 'mean_inference_seconds': float(np.mean([r['inference_seconds'] for r in results])),
                    'extent_mae_m_correct_category': float(np.mean(valid_errors)) if valid_errors else None,
                    'extent_mae_sample_count': len(valid_errors)}
        summary['groups'] = {}
        for field in ('language','profile','asset_category'):
            for value in sorted({r[field] for r in results}):
                group = [r for r in results if r[field] == value]
                summary['groups'][f'{field}:{value}'] = {'samples':len(group), **{key+'_rate':sum(r[key] for r in group)/len(group) for key in ('valid','compiled','category_correct','exact_match')}}
        (folder / f'{name}_summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
        print(name, json.dumps(summary, indent=2))
        del model
        release_models({})


if __name__ == '__main__':
    main()
