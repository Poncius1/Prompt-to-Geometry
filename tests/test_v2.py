import json
from pathlib import Path

import pytest
import trimesh

from forge3d.dataset import read_split
from forge3d.dataset_v2 import DEFAULTS, generate_v2, program_for, parameters
from forge3d.geometry import compile_program, mesh_metrics, parse_program
from forge3d.pipeline import build_neural_asset


@pytest.mark.parametrize('kind', list(DEFAULTS))
def test_default_geometry(kind):
    program = program_for(kind, DEFAULTS[kind])
    scene = compile_program(program)
    assert mesh_metrics(scene)['watertight_parts']
    assert mesh_metrics(scene)['triangles'] > 0


def test_small_cart():
    import random
    p = parameters('CART', random.Random(42), 'small')
    assert p == {'length':1.2,'width':.6,'height':.6}
    assert compile_program(program_for('CART',p)).extents.max() < 2


def test_dataset_v2(tmp_path):
    assert generate_v2(tmp_path, count=640) == {'train':512,'validation':64,'test':64}
    seen = set()
    for split in ('train','validation','test'):
        rows = read_split(tmp_path, split)
        assert {r['language'] for r in rows} == {'en','es'}
        assert any(len(parse_program(r['target'])) > 1 for r in rows)
        groups = {(r['category'],tuple(sorted(r['parameters'].items()))) for r in rows if r['profile']=='explicit'}
        assert not seen.intersection(groups)
        seen.update(groups)
        for row in rows:
            parse_program(row['target'])
    assert json.loads((tmp_path/'metadata.json').read_text())['version']==2


def test_neural_export_without_simplification(tmp_path, monkeypatch):
    import forge3d.pipeline as pipeline
    monkeypatch.setattr(pipeline,'ROOT',tmp_path)
    result = build_neural_asset(trimesh.creation.icosphere(), 'rock', .5, 42, 32, 15, 0)
    assert result.glb.exists() and result.obj.exists()
    assert 'extents_model_units' in result.metrics
    assert 'extents_m' not in result.metrics
    assert not result.program
