from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from uuid import uuid4
import json

from forge3d.dataset import ROOT
from forge3d.geometry import export_asset, mesh_metrics


@dataclass(frozen=True)
class AssetResult:
    program: str
    glb: Path
    obj: Path
    metrics: dict
    source: Path


def build_neural_asset(mesh, prompt, inference_seconds, seed, steps, guidance, target_triangles=5000):
    import numpy as np
    import trimesh

    start = perf_counter()
    if mesh.is_empty or not np.isfinite(mesh.vertices).all():
        raise ValueError('Invalid neural mesh.')
    original_triangles = len(mesh.faces)
    mesh = mesh.copy()
    source_mesh = mesh.copy()
    has_colors = source_mesh.visual.kind in ('vertex', 'face')
    if target_triangles and original_triangles > target_triangles:
        mesh = mesh.simplify_quadric_decimation(face_count=int(target_triangles))
        if has_colors:
            from scipy.spatial import cKDTree
            _, nearest = cKDTree(source_mesh.vertices).query(mesh.vertices)
            mesh.visual.vertex_colors = source_mesh.visual.vertex_colors[nearest]
    if mesh.is_empty or not np.isfinite(mesh.vertices).all():
        raise ValueError('Invalid simplified mesh.')
    # Shap-E coordinates are not guaranteed to represent meters.
    mesh.apply_translation((0, 0, -mesh.bounds[0,2]))
    scene = trimesh.Scene(mesh)
    folder = ROOT / 'artifacts' / 'meshes' / uuid4().hex[:12]
    glb, obj = export_asset(scene, folder)
    metrics = mesh_metrics(scene)
    metrics['extents_model_units'] = metrics.pop('extents_m')
    metrics |= {'original_triangles':original_triangles,'target_triangles':target_triangles,'geometry_seconds':round(perf_counter()-start,4),'inference_seconds':round(inference_seconds,4),'glb_bytes':glb.stat().st_size,'backend':'Shap-E','vertex_colors_preserved':bool(has_colors and mesh.visual.kind=='vertex')}
    source = folder / 'metadata.json'
    source.write_text(json.dumps({'prompt':prompt,'seed':seed,'steps':steps,'guidance':guidance,'metrics':metrics},indent=2),encoding='utf-8')
    return AssetResult('',glb,obj,metrics,source)


def build_plan_asset(plan, prompt, backend, inference_seconds, seed=42, temperature=0, sections=16, detail=1, top_p=.9):
    from forge3d.plans import compile_plan, serialize

    start=perf_counter()
    scene=compile_plan(plan,sections,detail)
    folder=ROOT/'artifacts'/'meshes'/uuid4().hex[:12]
    glb,obj=export_asset(scene,folder)
    program=serialize(plan)
    metrics=mesh_metrics(scene) | {'asset_category':plan.kind,'geometry_seconds':round(perf_counter()-start,4),
        'inference_seconds':round(inference_seconds,4),'glb_bytes':glb.stat().st_size,'backend':backend}
    source=folder/'plan.txt'
    source.write_text(program,encoding='utf-8')
    (folder/'metadata.json').write_text(json.dumps({'prompt':prompt,'plan':program,'seed':seed,'temperature':temperature,
        'top_p':top_p,'sections':sections,'detail':detail,'metrics':metrics},indent=2,ensure_ascii=False),encoding='utf-8')
    return AssetResult(program,glb,obj,metrics,source)
