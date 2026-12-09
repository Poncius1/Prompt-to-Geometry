"""Display-only framing. Exported assets are never modified."""
from pathlib import Path
from uuid import uuid4

import numpy as np
import trimesh

ORIENTATIONS = {'Normal': (0, 0), 'X +90°': (90, 0), 'X -90°': (-90, 0), 'Z +90°': (0, 90), 'Z -90°': (0, -90), 'X 180°': (180, 0)}


def preview_asset(source, orientation='Normal', grid=True):
    source = Path(source)
    scene = trimesh.load(source, force='scene', process=False)
    if scene.is_empty:
        raise ValueError('Empty preview mesh.')
    x, z = ORIENTATIONS[orientation]
    for angle, axis in ((x, (1, 0, 0)), (z, (0, 0, 1))):
        if angle:
            scene.apply_transform(trimesh.transformations.rotation_matrix(np.deg2rad(angle), axis))
    bounds = scene.bounds
    span = float(np.max(bounds[1] - bounds[0]))
    if not np.isfinite(span) or span <= 0:
        raise ValueError('Invalid preview bounds.')
    center = bounds.mean(axis=0)
    # Keep the asset centered around the orbit target, in glTF Y-up coordinates.
    scene.apply_translation(-center)
    scene.apply_scale(2 / span)
    if grid:
        floor = float(scene.bounds[0, 1]) - .025
        for i in range(-5, 6):
            v = i * .24
            for axis in (0, 2):
                extent = [.006, .006, .006]
                extent[axis] = 2.4
                pos = [0., floor, 0.]
                pos[2 if axis == 0 else 0] = v
                line = trimesh.creation.box(extents=extent)
                line.apply_translation(pos)
                color = ([185, 80, 80, 255] if axis == 0 else [80, 125, 195, 255]) if i == 0 else [110, 120, 135, 255]
                line.visual.face_colors = color
                scene.add_geometry(line, node_name=f'grid_{axis}_{i}', geom_name=f'grid_{axis}_{i}')
    dest = source.parent / 'previews'
    dest.mkdir(exist_ok=True)
    path = dest / f'{uuid4().hex}.glb'
    scene.export(path, file_type='glb')
    return str(path)
