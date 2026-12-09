"""Generate report figures from measured results, never from placeholders."""
import csv
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'artifacts' / 'final_reports'


def plot(rows, key, label, path):
    fig, ax = plt.subplots(figsize=(9, 4.5))
    names = [r['label'] for r in rows]
    values = [float(r[key]) for r in rows]
    bars = ax.bar(names, values)
    ax.bar_label(bars, fmt='%.3g', padding=3)
    ax.set_ylabel(label)
    ax.tick_params(axis='x', labelrotation=15)
    ax.margins(y=.18)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    with (ROOT / 'reports/evidence/shap_e_v4.csv').open(encoding='utf-8') as f:
        pilot = list(csv.DictReader(f))
    for row in pilot:
        row['label'] = row['asset']
        row['reduction_pct'] = 100 * (1-int(row['final_triangles'])/int(row['original_triangles']))
    plot(pilot, 'inference_s', 'Generation (s)', OUT/'pilot_generation.png')
    plot(pilot, 'reduction_pct', 'Triangle reduction (%)', OUT/'pilot_reduction.png')
    fig, ax = plt.subplots(figsize=(9, 4.5))
    x = np.arange(len(pilot))
    ax.bar(x-.18, [int(r['original_triangles']) for r in pilot], .36, label='Original')
    ax.bar(x+.18, [int(r['final_triangles']) for r in pilot], .36, label='Exported')
    ax.set_xticks(x, [r['asset'] for r in pilot]); ax.set_ylabel('Triangles'); ax.legend(); fig.tight_layout()
    fig.savefig(OUT/'pilot_triangles.png', dpi=180); plt.close(fig)
    for group in ('final_experiments', 'hybrid_benchmarks'):
        for path in sorted((ROOT/'artifacts'/group).glob('*/results.json')):
            rows = json.loads(path.read_text(encoding='utf-8'))
            good = [r for r in rows if r.get('success')]
            if not good:
                continue
            dest = OUT/group/path.parent.name; dest.mkdir(parents=True, exist_ok=True)
            for i,r in enumerate(good):
                r['label'] = f"{i+1}: {r.get('mode', r.get('renderer','?'))}"
            for key,label in [('inference_seconds','Generation (s)'), ('triangles','Final triangles'), ('glb_bytes','GLB bytes')]:
                if all(key in r for r in good):
                    plot(good,key,label,dest/f'{key}.png')
            (dest/'index.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2),encoding='utf-8')
    print('Report figures:', OUT)


if __name__ == '__main__':
    main()
