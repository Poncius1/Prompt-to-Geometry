import argparse
import json
import random
from pathlib import Path

from forge3d.geometry import SCHEMA, parse_program


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / 'data' / 'synthetic'
PREFIX = 'Convert to ForgeDSL: '
NAMES = {'BOX': 'box', 'WEDGE': 'ramp', 'CYLINDER': 'cylinder', 'CONE': 'cone', 'CAPSULE': 'capsule',
         'SPHERE': 'sphere', 'STAIRS': 'staircase', 'WALL': 'wall', 'DOORWAY': 'wall with a doorway',
         'TREE': 'low poly pine tree', 'CART': 'four-wheel wooden cart', 'TRAFFIC_CONE': 'traffic cone'}
EXAMPLES = {
    'BOX': 'BOX width=2 depth=1 height=0.5', 'WEDGE': 'WEDGE length=4 width=2 angle=30',
    'CYLINDER': 'CYLINDER radius=0.5 height=1', 'CONE': 'CONE radius=0.5 height=1',
    'CAPSULE': 'CAPSULE radius=0.3 height=1.8', 'SPHERE': 'SPHERE radius=0.5',
    'STAIRS': 'STAIRS width=2 depth=3 height=1.5 steps=6', 'WALL': 'WALL width=4 height=3 thickness=0.3',
    'DOORWAY': 'DOORWAY width=4 height=3 thickness=0.3 opening=1',
    'TREE': 'TREE height=3 radius=1 layers=3', 'CART': 'CART length=2 width=1 height=1',
    'TRAFFIC_CONE': 'TRAFFIC_CONE height=0.8 radius=0.25',
}


def sample_parameters(kind: str, rng: random.Random) -> dict:
    values = {}
    for key in SCHEMA[kind]:
        if key == 'angle':
            values[key] = rng.choice([15, 20, 25, 30, 35, 40, 45])
        elif key in ('steps', 'layers'):
            values[key] = rng.randint(2, 8 if key == 'steps' else 5)
        elif key in ('radius', 'thickness'):
            values[key] = rng.randint(2, 12) / 10
        else:
            values[key] = rng.randint(5, 60) / 10
    if kind == 'CAPSULE':
        values['height'] = round(2 * values['radius'] + rng.randint(1, 30) / 10, 1)
    if kind == 'DOORWAY':
        values['opening'] = round(values['width'] * rng.choice([.3, .4, .5, .6]), 2)
    return values


def describe(kind: str, values: dict, split: str, rng: random.Random) -> tuple[str, str]:
    name = NAMES[kind]
    fields = list(values.items())
    rng.shuffle(fields)
    def phrase(key, value):
        if key == 'angle':
            return f'{value:g} degree incline'
        if key in ('steps', 'layers'):
            return f'{value:g} {key}'
        label = {'opening': 'opening width', 'length': 'horizontal length' if kind == 'WEDGE' else 'body length',
                 'width': 'body width' if kind == 'CART' else 'width'}.get(key, key)
        return f'{label} {value:g} m'
    details = ', '.join(phrase(k, v) for k, v in fields)
    templates = {'train': ['Create a {name} with {details}.', 'Generate a {name}: {details}.',
                           'Make a {name} for a game, {details}.', 'I need a {name} with {details}.'],
                 'validation': ['Build a {name} using {details}.'],
                 'test': ['For my level, design a {name} having {details}.', 'Please model a {name}; {details}.']}
    template = rng.randrange(len(templates[split]))
    return templates[split][template].format(name=name, details=details), f'{split}_{template}'


def generate_dataset(folder: Path = DATA_DIR, count: int = 3000, seed: int = 42) -> dict:
    if count < 120:
        raise ValueError('Use at least 120 samples.')
    rng = random.Random(seed)
    folder.mkdir(parents=True, exist_ok=True)
    sizes = {'train': count * 8 // 10, 'validation': count // 10}
    sizes['test'] = count - sum(sizes.values())
    # Group by parameter combination: paraphrases cannot leak across splits.
    owners = {}
    for split, size in sizes.items():
        with (folder / f'{split}.jsonl').open('w', encoding='utf-8') as file:
            for index in range(size):
                kind = list(SCHEMA)[index % len(SCHEMA)]
                for attempt in range(2000):
                    values = sample_parameters(kind, rng)
                    target = kind + ' ' + ' '.join(f'{key}={value:g}' for key, value in values.items())
                    # Use finer radius sampling for single-parameter spheres.
                    group = (kind, target)
                    if kind == 'SPHERE':
                        values['radius'] = rng.randint(20, 600) / 100
                        target = f"SPHERE radius={values['radius']:.2f}".rstrip('0').rstrip('.')
                        group = (kind, target)
                    if group not in owners or owners[group] == split:
                        break
                else:
                    raise RuntimeError(f'Cannot find distinct parameters for {kind}.')
                parse_program(target)
                owners[group] = split
                prompt, template = describe(kind, values, split, rng)
                row = {'id': f'{split}_{index:05}', 'category': kind, 'prompt': prompt, 'target': target,
                       'template_id': template, 'parameters': values}
                file.write(json.dumps(row) + '\n')
    (folder / 'metadata.json').write_text(json.dumps({'seed': seed, 'sizes': sizes}, indent=2), encoding='utf-8')
    return sizes


def read_split(folder: Path, split: str) -> list[dict]:
    with (folder / f'{split}.jsonl').open(encoding='utf-8') as file:
        return [json.loads(line) for line in file]


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--count', type=int, default=3000)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    print(generate_dataset(count=args.count, seed=args.seed))
