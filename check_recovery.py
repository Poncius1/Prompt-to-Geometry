"""Read-only inventory of recovered artifacts."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def main():
    for name in ('forge3d-t5', 'forge3d-t5-v2', 'pons3d-t5-v3'):
        folder = ROOT / 'artifacts' / 'models' / name
        config = (folder / 'config.json').is_file()
        weights = any(folder.glob('*.safetensors')) or any(folder.glob('*.bin'))
        tokenizer = any((folder / f).is_file() for f in ('tokenizer.json', 'spiece.model'))
        print(f'{name}: config={config}, weights={weights}, tokenizer={tokenizer}')
    for name in ('checkpoints', 'checkpoints_v2', 'checkpoints_v3'):
        folder = ROOT / 'artifacts' / name
        print(f'{name}: history={ (folder / "history.json").is_file() }, trainer_states={len(list(folder.glob("checkpoint-*/trainer_state.json")))}')
    for name in ('synthetic', 'synthetic_v2', 'synthetic_v3'):
        folder = ROOT / 'data' / name
        counts = {}
        for split in ('train', 'validation', 'test'):
            path = folder / f'{split}.jsonl'
            if path.is_file():
                with path.open(encoding='utf-8') as f:
                    counts[split] = sum(bool(line.strip()) for line in f)
        print(f'{name}: {counts}')
    print('Inventory only; no weights were loaded or modified.')


if __name__ == '__main__':
    main()
