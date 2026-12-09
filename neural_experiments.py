"""Controlled seed and guidance experiments; raw meshes remain available."""
import argparse
import csv
from pathlib import Path
from uuid import uuid4
from forge3d.neural import NeuralStudio, export_candidate


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--prompt', default='A wooden treasure chest with golden metal bands')
    parser.add_argument('--steps', type=int, default=32)
    parser.add_argument('--budget', type=int, default=10000)
    args = parser.parse_args()
    studio = NeuralStudio()
    rows = []
    for seed, guidance in [(42, 5), (42, 8), (42, 12), (43, 8), (44, 8)]:
        folder = studio.sample(args.prompt, 'en', seed, args.steps, guidance)[0]
        output, m = export_candidate(folder, args.budget)
        rows.append(dict(seed=seed, guidance=guidance, steps=args.steps, inference_seconds=m['inference_seconds'],
                         original_triangles=m['original']['triangles'], optimized_triangles=m['optimized']['triangles'],
                         processing_seconds=m['processing_seconds'], watertight=m['optimized']['watertight'],
                         glb_bytes=m['glb_bytes'], path=str(output/'asset.glb'), fidelity='', visual_quality=''))
    destination = Path(__file__).resolve().parent / 'artifacts' / 'neural_experiments' / uuid4().hex / 'comparison.csv'
    destination.parent.mkdir(parents=True)
    with destination.open('w', newline='', encoding='utf-8') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    import matplotlib.pyplot as plt
    labels = [f"S{r['seed']} G{r['guidance']}" for r in rows]
    fig, ax = plt.subplots(figsize=(8,4))
    ax.bar(labels, [r['inference_seconds'] for r in rows])
    ax.set_ylabel('Generation + extraction (s)')
    fig.tight_layout(); fig.savefig(destination.with_name('latency.png'),dpi=160); plt.close(fig)
    fig, ax = plt.subplots(figsize=(8,4))
    ax.bar(labels, [100*(1-r['optimized_triangles']/r['original_triangles']) for r in rows])
    ax.set_ylabel('Triangle reduction (%)'); ax.set_ylim(0,100)
    fig.tight_layout(); fig.savefig(destination.with_name('reduction.png'),dpi=160); plt.close(fig)
    print(destination)


if __name__ == '__main__':
    main()
