import json
import numpy as np
import trimesh
from forge3d import neural


def test_original_untouched():
    raw = trimesh.creation.box()
    original = raw.vertices.copy()
    mesh, removed = neural.optimize_mesh(raw, 0)
    assert len(mesh.faces) == 12 and removed == 0
    assert np.array_equal(raw.vertices, original)


def test_small_fragment():
    body = trimesh.creation.icosphere(subdivisions=4)
    fragment = trimesh.creation.box()
    fragment.apply_translation([10,0,0])
    raw = trimesh.util.concatenate([body, fragment])
    mesh, removed = neural.optimize_mesh(raw, 0, True)
    assert removed == 12
    assert len(mesh.faces) == len(body.faces)


def test_variants_and_export(tmp_path, monkeypatch):
    monkeypatch.setattr(neural, 'ROOT', tmp_path)
    class Fake:
        def generate(self, prompt, seed, steps, guidance):
            return trimesh.creation.box()
    studio = neural.NeuralStudio(Fake)
    folders = studio.sample('box', count=3)
    assert [json.loads((neural.Path(p)/'generation.json').read_text())['seed'] for p in folders] == [42,43,44]
    output, m = neural.export_candidate(folders[0], 0)
    assert (output/'asset.glb').exists() and m['optimized']['triangles'] == 12
