from pathlib import Path

import pytest
import trimesh

from forge3d.hybrid import HybridGenerator, condition_prompt, process_mesh


def test_unsupported_keeps_prompt():
    result = condition_prompt('dragón verde', 'green dragon', 'UNSUPPORTED')
    assert result.effective.startswith('green dragon')
    assert result.category is None
    assert 'low-poly' in result.effective


def test_conflicting_plan_not_used():
    result = condition_prompt('carrito', 'wooden cart', 'BOX width=1 depth=1 height=1 color=brown')
    assert result.category is None
    assert 'box' not in result.effective


def test_matching_plan_preserves_attributes():
    result = condition_prompt('cofre de madera con adornos dorados', 'wooden chest with golden decorations',
                              'CHEST width=1.2 depth=0.7 height=0.8 color=gold')
    assert result.category == 'CHEST'
    assert result.effective.startswith('wooden chest with golden decorations')
    assert result.suggested_extent_m > 0
    assert result.effective.count('gold') == 1


def test_disabled_plan():
    result = condition_prompt('carrito', 'cart', 'CART length=2 width=1 height=1 color=brown', False, False)
    assert result.effective == 'cart'
    assert result.category is None


def test_no_plan_does_not_block_generation():
    generator = HybridGenerator()
    generator.planner = type('Mock', (), {'generate': lambda *a, **k: 'UNSUPPORTED'})()
    result = generator.prepare('dragon', 'en')
    assert result.category is None
    assert result.effective.startswith('dragon')


def test_planner_error_does_not_block():
    class Mock:
        def generate(self, *args, **kwargs):
            raise RuntimeError('test error')
    generator = HybridGenerator()
    generator.planner = Mock()
    result = generator.prepare('dragon', 'en')
    assert 'unavailable' in result.plan_status
    assert result.effective.startswith('dragon')


def test_mesh_export_and_uniform_scale(tmp_path):
    mesh = trimesh.creation.box(extents=[1, 2, 3])
    mesh.visual.vertex_colors = [200, 20, 30, 255]
    metrics = process_mesh(mesh, tmp_path, budget=0, extent_m=6)
    assert metrics['extents_m'] == [2, 4, 6]
    assert metrics['vertex_colors_present']
    assert metrics['triangles'] == 12
    assert (tmp_path / 'asset.glb').exists()
    assert (tmp_path / 'asset.obj').exists()


def test_mesh_units_not_meters_by_default(tmp_path):
    metrics = process_mesh(trimesh.creation.box(), tmp_path, 0)
    assert 'extents_model_units' in metrics
    assert 'extents_m' not in metrics


def test_empty_mesh_rejected(tmp_path):
    with pytest.raises(ValueError):
        process_mesh(trimesh.Trimesh(), tmp_path)


def test_simplify_preserves_color(tmp_path):
    pytest.importorskip('fast_simplification')
    mesh = trimesh.creation.icosphere(subdivisions=3)
    mesh.visual.vertex_colors = [100, 140, 200, 255]
    metrics = process_mesh(mesh, tmp_path, budget=100)
    assert metrics['triangles'] <= 100
    result = trimesh.load(tmp_path / 'asset.glb', force='mesh')
    assert result.visual.kind == 'vertex'
