import math

import numpy as np
import pytest
import trimesh

from forge3d.dataset import EXAMPLES, generate_dataset, read_split
from forge3d.geometry import GeometryError, compile_program, export_asset, mesh_metrics, parse_program


@pytest.mark.parametrize('program', EXAMPLES.values())
def test_primitives(program):
    scene = compile_program(program)
    assert mesh_metrics(scene)['watertight_parts']
    assert scene.bounds[0, 2] == pytest.approx(0)
    assert mesh_metrics(scene)['triangles'] < 2000


def test_ramp(tmp_path):
    scene = compile_program(EXAMPLES['WEDGE'])
    assert scene.extents == pytest.approx([4, 2, 4 * math.tan(math.radians(30))])
    assert mesh_metrics(scene)['triangles'] == 8
    glb, obj = export_asset(scene, tmp_path)
    assert trimesh.load(glb, force='scene').extents == pytest.approx(scene.extents[[0, 2, 1]], rel=1e-5)
    assert trimesh.load(obj, force='mesh').extents == pytest.approx(scene.extents, rel=1e-5)


@pytest.mark.parametrize('source', ['BOX width=1', 'BOX width=nan depth=1 height=1',
    'CAPSULE radius=1 height=1', 'WEDGE length=3 width=2 angle=90', 'EXEC code=hello',
    'BOX width=1 width=2 depth=1 height=1', 'STAIRS width=2 depth=2 height=1 steps=2.5'])
def test_invalid(source):
    with pytest.raises(GeometryError):
        parse_program(source)


def test_composition():
    scene = compile_program('BOX width=1 depth=1 height=1; BOX width=1 depth=1 height=1 x=2')
    assert np.allclose(scene.extents, [3, 1, 1])


def test_dataset(tmp_path):
    generate_dataset(tmp_path, count=3000)
    groups = [read_split(tmp_path, s) for s in ('train', 'validation', 'test')]
    assert [len(g) for g in groups] == [2400, 300, 300]
    targets = [{r['target'] for r in g} for g in groups]
    assert not any(targets[i] & targets[j] for i, j in [(0, 1), (0, 2), (1, 2)])
    for group in groups:
        for row in group:
            parse_program(row['target'])
