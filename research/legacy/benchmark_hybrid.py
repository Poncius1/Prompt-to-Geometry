"""Paired ablation: same renderer, translated prompt, style, seed and settings."""
import argparse
import csv
import json
from time import perf_counter
from uuid import uuid4

from forge3d.dataset import ROOT
from forge3d.hybrid import HybridGenerator, condition_prompt

PROMPTS = [
    ('es', 'Un carrito pequeño de madera.'),
    ('en', 'A wooden treasure chest with golden bands.'),
    ('es', 'Una casa medieval con techo triangular.'),
    ('en', 'A cute green fantasy dragon with two wings.'),
    ('es', 'Un automóvil deportivo rojo.'),
    ('en', 'A pine tree with green foliage.'),
]


def save_csv(path, rows, fields):
    with path.open('w', newline='', encoding='utf-8-sig') as file:
        writer = csv.DictWriter(file, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--limit', type=int, default=6)
    parser.add_argument('--steps', type=int, default=32)
    parser.add_argument('--budget', type=int, default=10000)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--guidance', type=float, default=10)
    parser.add_argument('--renderer', choices=['shap-e', 'hunyuan'], default='shap-e')
    args = parser.parse_args()
    if not 1 <= args.limit <= len(PROMPTS):
        parser.error('Invalid limit.')
    engine = HybridGenerator()
    folder = ROOT / 'artifacts' / 'hybrid_benchmarks' / uuid4().hex[:12]
    folder.mkdir(parents=True)
    rows = []
    try:
        warm = condition_prompt('A wooden cube.', 'A wooden cube.', use_plan=False)
        engine.generate(warm, args.seed, args.steps, args.guidance, args.budget, args.renderer)
    except Exception as exc:
        print(f'Warm-up failed: {exc}')
    for index, (language, prompt) in enumerate(PROMPTS[:args.limit]):
        try:
            start = perf_counter()
            hybrid = engine.prepare(prompt, language, True, True, args.seed, 0, .9)
            preparation = perf_counter() - start
            direct = condition_prompt(prompt, hybrid.translated, use_plan=False, low_poly=True)
        except Exception as exc:
            for name in ('direct', 'hybrid'):
                rows.append({'prompt': prompt, 'language': language, 'mode': name, 'success': False, 'error': str(exc)})
            continue
        modes = [('direct', direct), ('hybrid', hybrid)]
        if index % 2:
            modes.reverse()
        for name, conditioning in modes:
            row = {'prompt': prompt, 'language': language, 'mode': name, 'success': False,
                   'effective': conditioning.effective, 'plan_status': conditioning.plan_status,
                   'plan_category': conditioning.category, 'paired_preparation_seconds': preparation,
                   'changed_conditioning': direct.effective != hybrid.effective}
            try:
                output, metadata = engine.generate(conditioning, args.seed, args.steps, args.guidance, args.budget, args.renderer)
                row.update(metadata['metrics'], success=True, glb=str(output / 'asset.glb'))
            except Exception as exc:
                row['error'] = str(exc)
                if 'out of memory' in str(exc).lower():
                    engine.release_gpu()
            rows.append(row)
            print(json.dumps(row, ensure_ascii=False))
            (folder / 'results.json').write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding='utf-8')
    (folder / 'results.json').write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding='utf-8')
    fields = ['prompt', 'language', 'mode', 'success', 'changed_conditioning', 'effective', 'plan_status', 'plan_category',
              'paired_preparation_seconds', 'inference_seconds', 'geometry_seconds', 'triangles', 'original_triangles', 'glb_bytes', 'watertight_parts', 'glb', 'error']
    save_csv(folder / 'metrics.csv', rows, fields)
    save_csv(folder / 'visual_review.csv', rows, ['prompt', 'mode', 'success', 'glb', 'fidelity_1_to_5', 'quality_1_to_5', 'notes'])
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    successful = [r for r in rows if r['success']]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    for axis, metric, label in zip(axes, ['inference_seconds', 'triangles'], ['Generation seconds', 'Final triangles']):
        labels = ['direct', 'hybrid']
        values = [[r[metric] for r in successful if r['mode'] == name] for name in labels]
        axis.bar(labels, [sum(v)/len(v) if v else float('nan') for v in values])
        for i, v in enumerate(values):
            axis.text(i, sum(v)/len(v) if v else 0, f'n={len(v)}' if v else 'N/A', ha='center', va='bottom')
        axis.set_title(label)
    fig.suptitle('Neural conditioning ablation · successful generations only')
    fig.tight_layout()
    fig.savefig(folder / 'comparison.png', dpi=160)
    plt.close(fig)
    print('Results:', folder)


if __name__ == '__main__':
    main()
