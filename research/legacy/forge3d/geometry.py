from dataclasses import dataclass
from pathlib import Path
import math

import numpy as np
import trimesh


class GeometryError(ValueError):
    pass


@dataclass(frozen=True)
class Field:
    low: float
    high: float
    integer: bool = False


SIZE = Field(0.05, 20)
COUNT = Field(2, 12, True)
SCHEMA = {
    'BOX': {'width': SIZE, 'depth': SIZE, 'height': SIZE},
    'WEDGE': {'length': SIZE, 'width': SIZE, 'angle': Field(5, 60)},
    'CYLINDER': {'radius': SIZE, 'height': SIZE},
    'CONE': {'radius': SIZE, 'height': SIZE},
    'CAPSULE': {'radius': SIZE, 'height': SIZE},
    'SPHERE': {'radius': SIZE},
    'STAIRS': {'width': SIZE, 'depth': SIZE, 'height': SIZE, 'steps': COUNT},
    'WALL': {'width': SIZE, 'height': SIZE, 'thickness': SIZE},
    'DOORWAY': {'width': SIZE, 'height': SIZE, 'thickness': SIZE, 'opening': SIZE},
    'TREE': {'height': SIZE, 'radius': SIZE, 'layers': Field(2, 5, True)},
    'CART': {'length': SIZE, 'width': SIZE, 'height': SIZE},
    'TRAFFIC_CONE': {'height': SIZE, 'radius': SIZE},
}
PALETTE = {'gray': (145, 151, 163), 'brown': (139, 91, 48), 'green': (65, 145, 76),
           'orange': (245, 117, 25), 'white': (238, 238, 238), 'black': (48, 49, 55), 'red': (190, 45, 45), 'blue': (45, 95, 190)}
TRANSFORMS = {key: Field(-100, 100) for key in ('x', 'y', 'z')} | {
    key: Field(-360, 360) for key in ('rx', 'ry', 'rz')}


@dataclass(frozen=True)
class Command:
    kind: str
    parameters: dict[str, float]
    transform: dict[str, float]
    color: str | None = None


def parse_program(source: str) -> list[Command]:
    if len(source) > 4096:
        raise GeometryError('Program exceeds maximum length.')
    lines = source.replace('\n', ';').split(';')
    lines = [line.strip() for line in lines if line.strip()]
    if not 1 <= len(lines) <= 16:
        raise GeometryError('Expected 1–16 commands.')
    commands = []
    for line in lines:
        kind, *tokens = line.split()
        if kind not in SCHEMA:
            raise GeometryError(f'Unknown command: {kind}')
        fields = SCHEMA[kind] | TRANSFORMS
        values = {}
        color = None
        seen = set()
        for token in tokens:
            key, sep, raw = token.partition('=')
            if not sep or key in seen:
                raise GeometryError(f'Invalid or duplicate parameter: {token}')
            seen.add(key)
            if key == 'color':
                if raw not in PALETTE:
                    raise GeometryError(f'Unknown color: {raw}')
                color = raw
                continue
            if key not in fields:
                raise GeometryError(f'Unknown parameter: {key}')
            try:
                value = float(raw)
            except ValueError as exc:
                raise GeometryError(f'Invalid number: {raw}') from exc
            field = fields[key]
            if not math.isfinite(value) or not field.low <= value <= field.high or (field.integer and not value.is_integer()):
                raise GeometryError(f'Out-of-range parameter: {key}={raw}')
            values[key] = value
        missing = SCHEMA[kind].keys() - values.keys()
        if missing:
            raise GeometryError(f'Missing parameters: {sorted(missing)}')
        parameters = {key: values[key] for key in SCHEMA[kind]}
        if kind == 'CAPSULE' and parameters['height'] < 2 * parameters['radius']:
            raise GeometryError('Capsule height must be at least its diameter.')
        if kind == 'DOORWAY' and parameters['opening'] >= parameters['width']:
            raise GeometryError('Doorway opening must be narrower than the wall.')
        commands.append(Command(kind, parameters, {k: values.get(k, 0) for k in TRANSFORMS}, color))
    return commands


def paint(mesh, color):
    mesh.visual.face_colors = (*PALETTE[color], 255)
    return mesh


def box(width, depth, height, center=(0, 0, 0), color='gray'):
    mesh = trimesh.creation.box(extents=(width, depth, height))
    mesh.apply_translation(center)
    return paint(mesh, color)


def center_mesh(mesh):
    mesh.apply_translation(-mesh.bounds.mean(axis=0))
    return mesh


def wedge(length, width, angle):
    height = length * math.tan(math.radians(angle))
    vertices = [(0, 0, 0), (length, 0, 0), (length, 0, height),
                (0, width, 0), (length, width, 0), (length, width, height)]
    faces = [(0, 1, 2), (3, 5, 4), (0, 3, 4), (0, 4, 1), (1, 4, 5), (1, 5, 2), (0, 2, 5), (0, 5, 3)]
    mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
    mesh.fix_normals()
    return center_mesh(mesh)


def frustum(bottom, top, height, sections):
    angles = np.arange(sections) * 2 * np.pi / sections
    vertices = [(r * np.cos(a), r * np.sin(a), z) for r, z in ((bottom, 0), (top, height)) for a in angles]
    vertices += [(0, 0, 0), (0, 0, height)]
    faces = []
    for i in range(sections):
        j = (i + 1) % sections
        faces.extend([(i, j, i + sections), (j, j + sections, i + sections),
                      (2 * sections, j, i), (2 * sections + 1, i + sections, j + sections)])
    return trimesh.Trimesh(vertices=vertices, faces=faces, process=False)


def build(command: Command, sections: int) -> list[trimesh.Trimesh]:
    p = command.parameters
    kind = command.kind
    color = command.color or 'gray'
    if kind == 'BOX':
        return [box(**p, color=color)]
    if kind == 'WALL':
        return [box(p['width'], p['thickness'], p['height'], color=color)]
    if kind == 'WEDGE':
        return [paint(wedge(**p), color)]
    if kind in ('CYLINDER', 'CONE'):
        builder = trimesh.creation.cylinder if kind == 'CYLINDER' else trimesh.creation.cone
        return [paint(center_mesh(builder(**p, sections=sections)), color)]
    if kind == 'SPHERE':
        return [paint(trimesh.creation.icosphere(subdivisions=1 if sections <= 12 else 2, radius=p['radius']), color)]
    if kind == 'CAPSULE':
        radius, height = p['radius'], p['height']
        if math.isclose(height, 2 * radius):
            mesh = trimesh.creation.icosphere(subdivisions=1 if sections <= 12 else 2, radius=radius)
        else:
            mesh = trimesh.creation.capsule(radius=radius, height=height - 2 * radius, count=[sections, sections])
            # Normalize across Trimesh versions: DSL height includes both hemispheres.
            mesh.apply_scale([2 * radius / mesh.extents[0], 2 * radius / mesh.extents[1], height / mesh.extents[2]])
        return [paint(center_mesh(mesh), color)]
    if kind == 'STAIRS':
        n = int(p['steps'])
        d, h = p['depth'] / n, p['height'] / n
        return [box(p['width'], d, h * (i + 1), (0, d * (i + .5), h * (i + 1) / 2), color) for i in range(n)]
    if kind == 'DOORWAY':
        w, h, t, o = (p[k] for k in ('width', 'height', 'thickness', 'opening'))
        side = (w - o) / 2
        return [box(side, t, h, (sign * (o + side) / 2, 0, h / 2), color) for sign in (-1, 1)] + [
            box(o, t, h * .25, (0, 0, h * .875), color)]
    if kind == 'TREE':
        h, r, n = p['height'], p['radius'], int(p['layers'])
        trunk = trimesh.creation.cylinder(radius=r * .16, height=h * .4, sections=sections)
        trunk.apply_translation((0, 0, h * .2))
        parts = [paint(trunk, 'brown')]
        for i in range(n):
            base = h * (.25 + .45 * i / (n - 1))
            mesh = trimesh.creation.cone(radius=r * (1 - .45 * i / (n - 1)), height=h * .3, sections=sections)
            mesh.apply_translation((0, 0, base - mesh.bounds[0, 2]))
            parts.append(paint(mesh, command.color or 'green'))
        return parts
    if kind == 'CART':
        l, w, h = p['length'], p['width'], p['height']
        r, t = min(h * .25, w * .25, l * .2), min(w, l, h) * .08
        c = command.color or 'brown'
        parts = [box(l, w, t, (0, 0, 2 * r + t / 2), c)]
        wall_h = max(h - 2 * r - t, h * .15)
        z = 2 * r + t + wall_h / 2
        parts += [box(l, t, wall_h, (0, s * (w - t) / 2, z), c) for s in (-1, 1)]
        parts += [box(t, w - 2 * t, wall_h, (s * (l - t) / 2, 0, z), c) for s in (-1, 1)]
        for x in (-l * .32, l * .32):
            for y in (-w / 2 - t / 2, w / 2 + t / 2):
                wheel = trimesh.creation.cylinder(radius=r, height=t, sections=sections)
                wheel.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, (1, 0, 0)))
                wheel.apply_translation((x, y, r))
                parts.append(paint(wheel, 'gray'))
        return parts
    if kind == 'TRAFFIC_CONE':
        h, r = p['height'], p['radius']
        parts = [box(2.4 * r, 2.4 * r, .08 * h, (0, 0, .04 * h), 'orange')]
        levels = [0, .34, .45, .65, .76, 1]
        for i, (a, b) in enumerate(zip(levels, levels[1:])):
            mesh = frustum(r * (1 - .85 * a), r * (1 - .85 * b), .92 * h * (b - a), sections)
            mesh.apply_translation((0, 0, h * (.08 + .92 * a)))
            parts.append(paint(mesh, 'white' if i in (1, 3) else 'orange'))
        return parts
    raise GeometryError(f'No builder for {kind}')


def compile_program(source: str, sections: int = 12, ground: bool = True) -> trimesh.Scene:
    if sections not in (8, 12, 16, 24):
        raise GeometryError('Resolution must be 8, 12, 16 or 24.')
    scene = trimesh.Scene()
    for index, command in enumerate(parse_program(source)):
        parts = build(command, sections)
        bounds = np.array([part.bounds for part in parts])
        center = (bounds[:, 0].min(axis=0) + bounds[:, 1].max(axis=0)) / 2
        t = command.transform
        matrix = trimesh.transformations.euler_matrix(*(math.radians(t[k]) for k in ('rx', 'ry', 'rz')), axes='sxyz')
        matrix[:3, 3] = [t[k] for k in ('x', 'y', 'z')]
        for j, mesh in enumerate(parts):
            mesh.apply_translation(-center)
            mesh.apply_transform(matrix)
            if not mesh.is_watertight or not np.isfinite(mesh.vertices).all() or mesh.volume <= 0:
                raise GeometryError(f'Invalid mesh in {command.kind}.')
            scene.add_geometry(mesh, geom_name=f'{index}_{command.kind}_{j}', node_name=f'{index}_{command.kind}_{j}')
    if ground:
        scene.apply_translation((0, 0, -scene.bounds[0, 2]))
    return scene


def mesh_metrics(scene: trimesh.Scene) -> dict:
    meshes = list(scene.geometry.values())
    return {'vertices': sum(len(m.vertices) for m in meshes), 'triangles': sum(len(m.faces) for m in meshes),
            'parts': len(meshes), 'watertight_parts': all(m.is_watertight for m in meshes),
            'extents_m': scene.extents.round(5).tolist()}


def export_asset(scene: trimesh.Scene, folder: Path) -> tuple[Path, Path]:
    folder.mkdir(parents=True, exist_ok=True)
    glb, obj = folder / 'asset.glb', folder / 'asset.obj'
    # glTF is Y-up; keep OBJ in the engine's Z-up convention.
    converted = scene.copy()
    converted.apply_transform(trimesh.transformations.rotation_matrix(-np.pi / 2, (1, 0, 0)))
    glb.write_bytes(converted.export(file_type='glb'))
    meshes = []
    for node in scene.graph.nodes_geometry:
        transform, name = scene.graph[node]
        mesh = scene.geometry[name].copy()
        mesh.apply_transform(transform)
        meshes.append(mesh)
    trimesh.util.concatenate(meshes).export(obj, file_type='obj')
    return glb, obj
