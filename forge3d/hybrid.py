"""One neural asset workflow. T5 predicts semantic hints, not mesh vertices."""
from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter
from uuid import uuid4
import gc
import json
import os
import subprocess

import numpy as np
import trimesh

from forge3d.backends import NeuralGenerator, known_categories
from forge3d.dataset import ROOT
from forge3d.dataset_v3 import PREFIX_V3
from forge3d.geometry import GeometryError, export_asset, mesh_metrics
from forge3d.model import MODEL_V3, TextGenerator
from forge3d.plans import NAMES, compile_plan, parse_plan


@dataclass
class Conditioning:
    original: str
    translated: str
    effective: str
    raw_plan: str = ''
    category: str | None = None
    suggested_extent_m: float | None = None
    plan_status: str = 'Disabled'


def condition_prompt(prompt, english, raw_plan='', use_plan=True, low_poly=True):
    """Preserve user text. Never substitute an unsupported object with a recipe."""
    prompt, english = prompt.strip(), english.strip()
    if not prompt or not english or len(prompt) > 500:
        raise ValueError('Enter a prompt of 1–500 characters.')
    result = Conditioning(prompt, english, english, raw_plan)
    if use_plan:
        result.plan_status = 'No usable plan; neural generation remains available.'
        try:
            plan = parse_plan(raw_plan)
            candidates = known_categories(prompt) | known_categories(english)
            if candidates == {plan.kind}:
                result.category = plan.kind
                result.suggested_extent_m = float(max(compile_plan(plan, 16, 1).extents))
                result.effective += f', {NAMES[plan.kind][0]}'
                result.plan_status = 'T5 category hint accepted; scale is only an estimate.'
            else:
                result.plan_status = 'Ambiguous or conflicting T5 plan; ignored.'
        except (GeometryError, ValueError, KeyError):
            pass
    if low_poly:
        result.effective += ', stylized low-poly game asset, isolated single object'
    return result


class HybridGenerator:
    def __init__(self):
        self.planner = None
        self.translator = None
        self.shap_e = None

    def translate(self, prompt):
        from transformers import MarianMTModel, MarianTokenizer
        import torch
        if self.translator is None:
            name = 'Helsinki-NLP/opus-mt-es-en'
            tokenizer = MarianTokenizer.from_pretrained(name)
            model = MarianMTModel.from_pretrained(name).eval()
            self.translator = tokenizer, model
        tokenizer, model = self.translator
        inputs = tokenizer(prompt, return_tensors='pt', truncation=True, max_length=256)
        with torch.inference_mode():
            tokens = model.generate(**inputs, max_new_tokens=160, num_beams=4)
        return tokenizer.decode(tokens[0], skip_special_tokens=True)

    def prepare(self, prompt, language='es', use_plan=True, low_poly=True, seed=42, temperature=0, top_p=.9):
        if not prompt.strip() or len(prompt) > 500:
            raise ValueError('Enter a prompt of 1–500 characters.')
        if language not in ('es', 'en'):
            raise ValueError('Select Spanish or English.')
        english = self.translate(prompt) if language == 'es' else prompt
        raw = ''
        error = ''
        if use_plan:
            try:
                if self.planner is None:
                    if not MODEL_V3.is_dir():
                        raise FileNotFoundError(str(MODEL_V3))
                    self.planner = TextGenerator(MODEL_V3, device='cpu', prefix=PREFIX_V3)
                raw = self.planner.generate(prompt, seed, temperature, max_new_tokens=96, top_p=top_p)
            except Exception as exc:
                error = f'T5 unavailable: {type(exc).__name__}: {exc}'
        result = condition_prompt(prompt, english, raw, use_plan, low_poly)
        if error:
            result.plan_status = error
        return result

    def release_gpu(self):
        import torch
        self.shap_e = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def generate(self, conditioning, seed=42, steps=32, guidance=10, budget=10000,
                 renderer='shap-e', reference=None, extent_m=0, use_suggested_scale=False,
                 octree=256, override='', remove_fragments=False):
        if not 0 <= int(seed) < 2**32 or not 1 <= int(steps) <= 100 or not 1 <= guidance <= 20:
            raise ValueError('Invalid seed, steps or guidance.')
        effective = override.strip() or conditioning.effective
        if len(effective) > 800:
            raise ValueError('The effective prompt is too long.')
        if extent_m < 0 or extent_m > 1000 or int(budget) < 0:
            raise ValueError('Invalid geometry settings.')
        folder = ROOT / 'artifacts' / 'hybrid' / uuid4().hex[:12]
        folder.mkdir(parents=True)
        start = perf_counter()
        reference_path = None
        warnings = []
        if renderer == 'shap-e':
            if reference:
                raise ValueError('Shap-E in this application is text-conditioned; clear the image or select Hunyuan.')
            if self.shap_e is None:
                self.shap_e = NeuralGenerator()
            tokenizer = self.shap_e.pipe.tokenizer
            if len(tokenizer(effective, truncation=False)['input_ids']) > tokenizer.model_max_length:
                warnings.append('CLIP may truncate the effective prompt; shorten it or edit it.')
            load_seconds = perf_counter() - start
            start = perf_counter()
            mesh = self.shap_e.generate(effective, int(seed), int(steps), float(guidance))
        elif renderer == 'hunyuan':
            self.release_gpu()
            load_seconds = perf_counter() - start
            start = perf_counter()
            mesh, reference_path = generate_hunyuan(effective, folder, reference, seed, steps, guidance, octree)
            warnings.append('Hunyuan shape-only: no learned texture; guidance/steps apply to image-to-shape.')
        else:
            raise ValueError('Unknown neural renderer.')
        inference_seconds = perf_counter() - start
        scale = float(extent_m) or (conditioning.suggested_extent_m if use_suggested_scale else None)
        metrics = process_mesh(mesh, folder, int(budget), scale, remove_fragments)
        metrics.update(renderer=renderer, inference_seconds=inference_seconds, load_seconds=load_seconds,
                       timing_scope='generation and extraction; Hunyuan includes reference generation and worker startup',
                       seed=int(seed), steps=int(steps), guidance=float(guidance), octree=int(octree) if renderer == 'hunyuan' else None)
        metadata = {'conditioning': asdict(conditioning), 'actual_prompt': effective, 'manual_override': bool(override.strip()),
                    'reference_image': reference_path.name if reference_path else None, 'reference_source': ('uploaded' if reference else 'SD-Turbo') if renderer == 'hunyuan' else None,
                    'warnings': warnings, 'metrics': metrics}
        (folder / 'metadata.json').write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding='utf-8')
        return folder, metadata


def process_mesh(mesh, folder, budget=10000, extent_m=None, remove_fragments=False):
    """Validate, simplify and export; retain vertex color when it exists."""
    start = perf_counter()
    if not isinstance(mesh, trimesh.Trimesh) or mesh.is_empty or not np.isfinite(mesh.vertices).all():
        raise ValueError('Invalid neural mesh.')
    original = len(mesh.faces)
    mesh = mesh.copy()
    mesh.update_faces(mesh.nondegenerate_faces() & mesh.unique_faces())
    mesh.remove_unreferenced_vertices()
    if mesh.is_empty:
        raise ValueError('No valid faces remain.')
    if remove_fragments:
        parts = mesh.split(only_watertight=False)
        threshold = max(4, int(len(mesh.faces) * .005))
        kept = [part for part in parts if len(part.faces) >= threshold]
        if kept:
            mesh = trimesh.util.concatenate(kept)
    source = mesh.copy()
    colored = source.visual.kind in ('vertex', 'face')
    if budget and len(mesh.faces) > budget:
        from scipy.spatial import cKDTree
        mesh = mesh.simplify_quadric_decimation(face_count=budget)
        if colored:
            _, nearest = cKDTree(source.vertices).query(mesh.vertices)
            mesh.visual.vertex_colors = source.visual.vertex_colors[nearest]
    if mesh.is_empty or not np.isfinite(mesh.vertices).all():
        raise ValueError('Simplification returned an invalid mesh.')
    # Preserve relative proportions; never claim a native metric scale.
    if extent_m:
        maximum = float(max(mesh.extents))
        if maximum <= 0:
            raise ValueError('Mesh has no measurable extent.')
        mesh.apply_scale(float(extent_m) / maximum)
    mesh.fix_normals()
    center = mesh.bounds.mean(axis=0)
    mesh.apply_translation((-center[0], -center[1], -mesh.bounds[0, 2]))
    scene = trimesh.Scene(mesh)
    glb, obj = export_asset(scene, folder)
    metrics = mesh_metrics(scene)
    if not extent_m:
        metrics['extents_model_units'] = metrics.pop('extents_m')
    metrics.update(original_triangles=original, target_triangles=budget, glb_bytes=glb.stat().st_size,
                   geometry_seconds=perf_counter()-start, vertex_colors_present=bool(colored),
                   scale_target_max_extent_m=extent_m, fragment_filter=bool(remove_fragments))
    return metrics


def generate_hunyuan(prompt, folder, reference, seed, steps, guidance, octree):
    """Optional image-to-shape worker in a separate, user-configured environment."""
    from PIL import Image
    import torch
    python = os.environ.get('PONS3D_HUNYUAN_PYTHON')
    repo = os.environ.get('PONS3D_HUNYUAN_REPO')
    if not python or not Path(python).is_file() or not repo or not (Path(repo) / 'hy3dgen').is_dir():
        raise RuntimeError('Configure the isolated Hunyuan environment in README.md before using this renderer.')
    if int(octree) not in (128, 256, 380):
        raise ValueError('Unsupported octree resolution.')
    image_path = folder / 'reference.png'
    if reference:
        with Image.open(reference) as image:
            image.convert('RGBA').save(image_path)
    else:
        from diffusers import AutoPipelineForText2Image
        pipe = AutoPipelineForText2Image.from_pretrained('stabilityai/sd-turbo', torch_dtype=torch.float16, variant='fp16', use_safetensors=True)
        pipe.enable_model_cpu_offload()
        try:
            image = pipe(prompt=f'{prompt}, centered object, plain white background, three-quarter view',
                         num_inference_steps=4, guidance_scale=0, width=512, height=512,
                         generator=torch.Generator(device='cpu').manual_seed(int(seed))).images[0]
            image.save(image_path)
        finally:
            del pipe
            gc.collect()
            torch.cuda.empty_cache()
    output = folder / 'hunyuan_raw.glb'
    worker = Path(__file__).with_name('hunyuan_worker.py')
    subprocess.run([python, str(worker), '--repo', repo, '--image', str(image_path), '--output', str(output),
                    '--seed', str(int(seed)), '--steps', str(int(steps)), '--guidance', str(float(guidance)),
                    '--octree', str(int(octree))], check=True, cwd=repo)
    # GLB uses Y-up. The existing exporter expects Z-up input.
    mesh = trimesh.load(output, force='mesh')
    mesh.apply_transform(trimesh.transformations.rotation_matrix(np.pi/2, (1, 0, 0)))
    return mesh, image_path
