"""Single text-to-mesh workflow, with reversible mesh processing."""
from pathlib import Path
from time import perf_counter
from uuid import uuid4
import json

import numpy as np
import trimesh

ROOT = Path(__file__).resolve().parents[1]
QUALITY = {'Draft': 24, 'Balanced': 32, 'High': 64}


def export_glb(mesh, path):
    """Convert native Z-up coordinates to glTF Y-up without mutating source."""
    converted = mesh.copy()
    converted.apply_transform(trimesh.transformations.rotation_matrix(-np.pi / 2, (1, 0, 0)))
    converted.export(path, file_type="glb")


def optimize_mesh(raw, budget=10000, filter_fragments=True):
    if not isinstance(raw, trimesh.Trimesh) or raw.is_empty or not np.isfinite(raw.vertices).all():
        raise ValueError('Invalid source mesh.')
    if budget < 0:
        raise ValueError('Invalid triangle budget.')
    mesh = raw.copy()
    mesh.update_faces(mesh.nondegenerate_faces() & mesh.unique_faces())
    mesh.remove_unreferenced_vertices()
    if mesh.is_empty:
        raise ValueError('No valid faces remain.')
    before_filter = len(mesh.faces)
    if filter_fragments:
        parts = mesh.split(only_watertight=False, repair=False)
        if len(parts) > 1:
            largest = max(len(p.faces) for p in parts)
            kept = [p for p in parts if len(p.faces) >= max(4, largest * .005)]
            if kept:
                mesh = trimesh.util.concatenate(kept)
    removed = before_filter - len(mesh.faces)
    source = mesh.copy()
    if budget and len(mesh.faces) > budget:
        from scipy.spatial import cKDTree
        mesh = mesh.simplify_quadric_decimation(face_count=int(budget))
        if source.visual.kind in ('vertex', 'face'):
            _, nearest = cKDTree(source.vertices).query(mesh.vertices)
            mesh.visual.vertex_colors = source.visual.vertex_colors[nearest]
    if mesh.is_empty or not np.isfinite(mesh.vertices).all():
        raise ValueError('Invalid processed mesh.')
    mesh.fix_normals()
    return mesh, removed


def mesh_stats(mesh):
    return {'vertices': len(mesh.vertices), 'triangles': len(mesh.faces),
            'watertight': bool(mesh.is_watertight), 'components': len(mesh.split(only_watertight=False, repair=False)),
            'vertex_colors': mesh.visual.kind == 'vertex', 'extents_model_units': mesh.extents.tolist()}


class NeuralStudio:
    def __init__(self, generator_factory=None):
        self.generator_factory = generator_factory
        self.generator = None
        self.translator = None

    def prepare(self, prompt, language):
        prompt = prompt.strip()
        if not prompt or len(prompt) > 500:
            raise ValueError('Escribe entre 1 y 500 caracteres.')
        if language == 'en':
            return prompt
        if language != 'es':
            raise ValueError('Idioma no soportado.')
        import torch
        from transformers import MarianMTModel, MarianTokenizer
        if self.translator is None:
            name = 'Helsinki-NLP/opus-mt-es-en'
            self.translator = MarianTokenizer.from_pretrained(name), MarianMTModel.from_pretrained(name).eval()
        tokenizer, model = self.translator
        with torch.inference_mode():
            result = model.generate(**tokenizer(prompt, return_tensors='pt', truncation=True, max_length=256), max_new_tokens=160, num_beams=4)
        return tokenizer.decode(result[0], skip_special_tokens=True)

    def sample(self, prompt, language='en', seed=42, steps=32, guidance=8, count=1):
        seed, steps, count = int(seed), int(steps), int(count)
        if not 1 <= count <= 4 or not 0 <= seed <= 2**32-count or not 1 <= steps <= 64 or not 1 <= guidance <= 20:
            raise ValueError('Configuración fuera de rango.')
        effective = self.prepare(prompt, language)
        if self.generator is None:
            if self.generator_factory is None:
                from forge3d.backends import NeuralGenerator
                self.generator_factory = NeuralGenerator
            self.generator = self.generator_factory()
        tokenizer = getattr(getattr(self.generator, 'pipe', None), 'tokenizer', None)
        if tokenizer is not None and len(tokenizer(effective, truncation=False)['input_ids']) > tokenizer.model_max_length:
            raise ValueError('El prompt traducido excede el límite CLIP; acórtalo.')
        batch = ROOT / 'artifacts' / 'neural_studio' / uuid4().hex
        batch.mkdir(parents=True)
        folders = []
        for i in range(count):
            folder = batch / f'candidate_{i+1}'
            folder.mkdir()
            start = perf_counter()
            mesh = self.generator.generate(effective, seed+i, steps, float(guidance))
            seconds = perf_counter()-start
            mesh.export(folder / 'original.ply')
            export_glb(mesh, folder / 'original.glb')
            metadata = {'prompt': prompt, 'effective_prompt': effective, 'language': language, 'seed': seed+i,
                        'steps': steps, 'guidance': float(guidance), 'inference_seconds': seconds,
                        'original': mesh_stats(mesh), 'model': 'openai/shap-e'}
            (folder / 'generation.json').write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding='utf-8')
            folders.append(str(folder))
        return folders


def export_candidate(folder, budget=10000, filter_fragments=True):
    folder = Path(folder)
    metadata = json.loads((folder / 'generation.json').read_text(encoding='utf-8'))
    raw = trimesh.load(folder / 'original.ply', force='mesh', process=False)
    start = perf_counter()
    mesh, removed = optimize_mesh(raw, int(budget), filter_fragments)
    output = folder / f'optimized_{int(budget)}_{int(filter_fragments)}'
    output.mkdir(exist_ok=True)
    export_glb(mesh, output / 'asset.glb')
    mesh.export(output / 'asset.obj')
    metadata.update(glb_up_axis='Y', obj_up_axis='Z', optimized=mesh_stats(mesh), budget=int(budget), fragment_filter=filter_fragments,
                    fragment_faces_removed=removed, processing_seconds=perf_counter()-start,
                    glb_bytes=(output / 'asset.glb').stat().st_size)
    (output / 'metadata.json').write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding='utf-8')
    return output, metadata
