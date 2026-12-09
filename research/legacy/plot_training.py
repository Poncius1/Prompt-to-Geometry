import json
import argparse

from forge3d.dataset import ROOT


def main():
    import matplotlib.pyplot as plt

    parser = argparse.ArgumentParser()
    parser.add_argument('--version', choices=['1', '2'], default='2')
    args = parser.parse_args()
    path = ROOT / 'artifacts' / ('checkpoints_v2' if args.version == '2' else 'checkpoints') / 'history.json'
    history = json.loads(path.read_text(encoding='utf-8'))
    for key, label in [('loss', 'Training'), ('eval_loss', 'Validation')]:
        points = [(row['step'], row[key]) for row in history if key in row]
        if points:
            x, y = zip(*points)
            plt.plot(x, y, marker='.', label=label)
    plt.xlabel('Optimizer step')
    plt.ylabel('Loss')
    plt.legend()
    plt.tight_layout()
    output = path.with_name('loss.png')
    plt.savefig(output, dpi=160)
    print(output)


if __name__ == '__main__':
    main()
