import numpy as np
import trimesh
from forge3d.preview import preview_asset


def test_preview_preserves_source(tmp_path):
    source = tmp_path / 'asset.glb'
    mesh = trimesh.creation.box(extents=[2, 1, 4])
    mesh.visual.vertex_colors = [200, 20, 10, 255]
    mesh.apply_translation([10, 12, 13])
    mesh.export(source)
    before = source.read_bytes()
    path = preview_asset(source, 'X +90°', False)
    result = trimesh.load(path, force='scene')
    assert np.allclose(result.bounds.mean(axis=0), 0)
    assert np.isclose(max(result.extents), 2)
    assert np.allclose(result.extents, [1, 2, .5])
    assert source.read_bytes() == before
    assert len(result.geometry) == 1
    grid = trimesh.load(preview_asset(source, 'Normal', True), force='scene')
    assert len(grid.geometry) == 23
    assert source.read_bytes() == before
