"""Compact semantic plans and deterministic asset construction."""
from dataclasses import dataclass
import math

import numpy as np
import trimesh

from forge3d.geometry import PALETTE, SCHEMA, GeometryError, box, paint, frustum, compile_program, parse_program
from forge3d.dataset_v2 import DEFAULTS, EN, ES, program_for

DEFAULTS = {k: dict(v) for k, v in DEFAULTS.items()}
DEFAULTS.update(CART={'length': 2, 'width': 1, 'height': 1}, HOUSE={'width': 4, 'depth': 3, 'height': 3.6},
                CHEST={'width': 1.2, 'depth': .7, 'height': .8}, BARREL={'radius': .45, 'height': 1.1},
                CHAIR={'width': .55, 'depth': .55, 'height': 1}, FENCE={'width': 3, 'height': 1.2},
                CRATE={'width': 1, 'depth': .8, 'height': .8}, ROCK={'radius': .7},
                LAMP={'radius': .25, 'height': 2.5})
NAMES = {k: (EN[k], ES[k]) for k in EN}
NAMES.update(HOUSE=('medieval house', 'casa medieval'), CHEST=('treasure chest', 'cofre del tesoro'),
             BARREL=('wooden barrel', 'barril de madera'), CHAIR=('wooden chair', 'silla de madera'),
             FENCE=('wooden fence', 'cerca de madera'), CRATE=('wooden crate', 'cajón de madera'),
             ROCK=('rock', 'roca'), LAMP=('street lantern', 'farol de calle'))
ALIASES = {
    'BOX': ('box', 'cube', 'caja', 'cubo'), 'WEDGE': ('ramp', 'inclined platform', 'rampa', 'plataforma inclinada'),
    'CYLINDER': ('cylinder', 'cilindro'), 'CONE': ('cone', 'cono'), 'CAPSULE': ('capsule', 'cápsula', 'capsula'),
    'SPHERE': ('sphere', 'ball', 'esfera', 'bola'), 'STAIRS': ('stairs', 'staircase', 'escalera', 'escalones'),
    'WALL': ('wall', 'muro', 'pared'), 'DOORWAY': ('doorway', 'door opening', 'muro con puerta', 'portal'),
    'TREE': ('pine', 'tree', 'pino', 'árbol', 'arbol'), 'CART': ('cart', 'wagon', 'carrito', 'carreta'),
    'TRAFFIC_CONE': ('traffic cone', 'road cone', 'cono de tráfico', 'cono de trafico', 'cono vial'),
    'TABLE': ('table', 'mesa'), 'BENCH': ('bench', 'banco', 'banca'), 'TOWER': ('tower', 'torre'),
    'BRIDGE': ('bridge', 'puente'), 'HOUSE': ('house', 'cottage', 'cabin', 'casa', 'cabaña'),
    'CHEST': ('chest', 'cofre', 'baúl', 'baul'), 'BARREL': ('barrel', 'barril', 'tonel'),
    'CHAIR': ('chair', 'silla'), 'FENCE': ('fence', 'cerca', 'valla'), 'CRATE': ('crate', 'cajón', 'cajon', 'caja de madera'),
    'ROCK': ('rock', 'boulder', 'roca', 'piedra'), 'LAMP': ('lantern', 'street lamp', 'farol', 'farola', 'lámpara'),
}
PALETTE.update(gold=(210, 160, 52), cream=(224, 207, 168), darkwood=(86, 52, 30), silver=(170, 177, 185))
WOOD = {'CART', 'TABLE', 'BENCH', 'CHAIR', 'FENCE', 'CRATE', 'BARREL', 'CHEST'}
DEFAULT_COLOR = {k: 'brown' if k in WOOD else 'green' if k == 'TREE' else 'cream' if k == 'HOUSE' else 'gray' for k in DEFAULTS}
DEFAULT_COLOR['TRAFFIC_CONE'] = 'orange'


@dataclass(frozen=True)
class Plan:
    kind: str
    parameters: dict
    color: str


def serialize(plan: Plan) -> str:
    return f"{plan.kind} " + ' '.join(f'{k}={v:g}' for k, v in plan.parameters.items()) + f' color={plan.color}'


def parse_plan(text: str) -> Plan:
    if text.strip() == 'UNSUPPORTED':
        raise GeometryError('Unsupported object. Try Shap-E for organic or unfamiliar shapes.')
    if len(text) > 512:
        raise GeometryError('Plan too long.')
    tokens = text.strip().split()
    if not tokens or tokens[0] not in DEFAULTS:
        raise GeometryError('Unknown asset category in plan.')
    kind = tokens[0]
    values = {}
    color = None
    for token in tokens[1:]:
        key, sep, value = token.partition('=')
        if not sep or key in values or (key == 'color' and color is not None):
            raise GeometryError(f'Invalid plan token: {token}')
        if key == 'color':
            if value not in PALETTE:
                raise GeometryError(f'Unknown color: {value}')
            color = value
            continue
        if key not in DEFAULTS[kind]:
            raise GeometryError(f'Unexpected field: {key}')
        try:
            number = float(value)
        except ValueError as exc:
            raise GeometryError(f'Invalid number: {value}') from exc
        if not math.isfinite(number) or not .05 <= number <= 60:
            raise GeometryError(f'Out-of-range field: {key}')
        values[key] = number
    if set(values) != set(DEFAULTS[kind]) or color is None:
        raise GeometryError('Missing required plan fields.')
    if kind in SCHEMA:
        parse_program(program_for(kind, values, color))
    elif any(v > 20 for v in values.values()):
        raise GeometryError('Asset dimensions must not exceed 20 m.')
    return Plan(kind, {k: values[k] for k in DEFAULTS[kind]}, color)


def roof(w, d, h, z, color):
    vertices = [(-w/2, -d/2, z), (w/2, -d/2, z), (0, -d/2, z+h),
                (-w/2, d/2, z), (w/2, d/2, z), (0, d/2, z+h)]
    faces = [(0,2,1),(3,4,5),(0,1,4),(0,4,3),(1,2,5),(1,5,4),(2,0,3),(2,3,5)]
    mesh = trimesh.Trimesh(vertices=vertices, faces=faces)
    mesh.fix_normals()
    return paint(mesh, color)


def cylinder(r, h, z, color, sections, x=0, y=0):
    mesh = trimesh.creation.cylinder(radius=r, height=h, sections=sections)
    mesh.apply_translation((x, y, z))
    return paint(mesh, color)


def shaped_barrel(r, h, sections, color):
    parts = []
    levels = [(0,.82),(.12,.92),(.5,1),(.88,.92),(1,.82)]
    for (a,ra),(b,rb) in zip(levels, levels[1:]):
        mesh = frustum(r*ra,r*rb,h*(b-a),sections)
        mesh.apply_translation((0,0,a*h))
        parts.append(paint(mesh,color))
    for z in (.16,.84):
        parts.append(cylinder(r*.96,h*.055,h*z,'silver',sections))
    parts.append(cylinder(r*.81,h*.035,h*.99,'darkwood',sections))
    return parts


def recipe(plan: Plan, sections: int, detail: int) -> list:
    k,p,c = plan.kind,plan.parameters,plan.color
    parts = []
    def b(w,d,h,x=0,y=0,z=0,color=None):
        parts.append(box(w,d,h,(x,y,z),color or c))
    if k == 'HOUSE':
        w,d,h = p['width'],p['depth'],p['height']
        wall = h*.68
        trim = min(w,d,h)*.045
        b(w,d,wall,z=wall/2)
        parts.append(roof(w*1.1,d*1.1,h-wall,wall,'brown'))
        b(w*1.04,d*1.04,h*.045,z=h*.0225,color='gray')
        b(w*.21,trim,wall*.65,y=-d/2-trim/2,z=wall*.325,color='darkwood')
        b(w*.025,trim*1.4,wall*.045,x=w*.065,y=-d/2-trim,z=wall*.32,color='gold')
        for x in (-w*.32,w*.32):
            b(w*.18,trim,wall*.25,x=x,y=-d/2-trim/2,z=wall*.58,color='darkwood')
            b(w*.145,trim,wall*.19,x=x,y=-d/2-trim,z=wall*.58,color='blue')
            b(w*.018,trim,wall*.19,x=x,y=-d/2-trim*1.5,z=wall*.58,color='cream')
        if detail >= 1:
            for x in (-w/2+trim/2,w/2-trim/2):
                for y in (-d/2,d/2):
                    b(trim,trim*1.2,wall,x,y,wall/2,'darkwood')
            b(w,trim,trim,y=-d/2,z=wall*.82,color='darkwood')
            b(w*.15,d*.15,h*.27,x=w*.28,y=d*.23,z=h*.78,color='gray')
    elif k == 'CHEST':
        w,d,h = (p[x] for x in ('width','depth','height'))
        b(w,d,h*.65,z=h*.325)
        # Faceted arched lid, extruded along width.
        a = np.linspace(0,np.pi,max(5,sections//2)+1)
        profile = [(d/2*math.cos(t),h*.65+h*.35*math.sin(t)) for t in a]
        n=len(profile)
        verts=[(x,y,z) for x in (-w/2,w/2) for y,z in profile]
        faces=[(0,i+1,i) for i in range(1,n-1)]+[(n,n+i,n+i+1) for i in range(1,n-1)]
        for i in range(n):
            j=(i+1)%n
            faces.extend([(i,j,n+j),(i,n+j,n+i)])
        lid=trimesh.Trimesh(vertices=verts,faces=faces)
        lid.fix_normals()
        parts.append(paint(lid,c))
        for x in (-w*.36,w*.36):
            b(w*.055,d*.025,h*.64,x,-d*.51,h*.32,'gold')
            b(w*.055,d*1.015,h*.035,x,0,h*.65,'gold')
            if detail:
                b(w*.055,d*.18,h*.035,x,0,h*.99,'gold')
        b(w*.14,d*.07,h*.15,y=-d*.53,z=h*.6,color='gold')
        b(w*.035,d*.015,h*.055,y=-d*.57,z=h*.6,color='black')
    elif k == 'BARREL':
        parts.extend(shaped_barrel(p['radius'],p['height'],sections,c))
    elif k == 'CHAIR':
        w,d,h = (p[x] for x in ('width','depth','height'))
        t=min(w,d)*.12
        seat=h*.46
        b(w,d,h*.07,z=seat)
        for x in (-w*.39,w*.39):
            for y in (-d*.39,d*.39):
                b(t,t,seat,x,y,seat/2)
            b(t,t,h-seat,x,d*.39,(seat+h)/2)
        b(w,t,h*.24,y=d*.39,z=h*.88)
        if detail:
            b(w*.78,t,h*.08,y=d*.39,z=h*.63)
    elif k == 'FENCE':
        w,h=p['width'],p['height']
        t=min(w*.045,h*.1)
        for x in np.linspace(-w/2+t/2,w/2-t/2,5 if detail else 3):
            b(t,t,h,x,0,h/2)
        for z in (.32,.72):
            b(w,t,h*.12,0,0,h*z)
    elif k == 'CRATE':
        w,d,h=(p[x] for x in ('width','depth','height'))
        t=min(w,d,h)*.075
        b(w,d,h,z=h/2)
        for x in (-w*.44,w*.44):
            for y in (-d/2,d/2):
                b(t,t,h,x,y,h/2,'darkwood')
        for z in (t/2,h-t/2):
            for y in (-d/2,d/2):
                b(w,t,t,0,y,z,'darkwood')
            for x in (-w/2,w/2):
                b(t,d,t,x,0,z,'darkwood')
        if detail:
            brace=box(t,t,math.hypot(w,h)*.85,color='darkwood')
            brace.apply_transform(trimesh.transformations.rotation_matrix(math.atan2(w,h),(0,1,0)))
            brace.apply_translation((0,-d/2-t/2,h/2))
            parts.append(brace)
    elif k == 'ROCK':
        mesh=trimesh.creation.icosphere(subdivisions=1 if detail<2 else 2,radius=p['radius'])
        rng=np.random.default_rng(13)
        mesh.vertices *= rng.uniform(.78,1.18,(len(mesh.vertices),1))
        mesh.apply_scale((1,.8,.65))
        mesh.fix_normals()
        parts.append(paint(mesh,c))
    elif k == 'LAMP':
        r,h=p['radius'],p['height']
        parts.append(cylinder(r*.85,h*.07,h*.035,'gray',sections))
        parts.append(cylinder(r*.17,h*.75,h*.405,'black',sections))
        b(r*1.5,r*1.5,h*.14,z=h*.85,color='gold')
        b(r*1.7,r*1.7,h*.035,z=h*.765,color='black')
        parts.append(roof(r*1.9,r*1.9,h*.1,h*.9,'black'))
        if detail:
            for x in (-r*.72,r*.72):
                for y in (-r*.72,r*.72):
                    b(r*.12,r*.12,h*.14,x,y,h*.85,'black')
    return parts


def compile_plan(plan: Plan, sections: int = 16, detail: int = 1) -> trimesh.Scene:
    if sections not in (8,12,16,24) or detail not in (0,1,2):
        raise GeometryError('Invalid detail or radial resolution.')
    if plan.kind in EN:
        # Existing procedural primitives and four composite recipes.
        scene=compile_program(program_for(plan.kind,plan.parameters,plan.color),sections)
        if plan.kind == 'CART' and detail:
            p=plan.parameters
            l,w,h=p['length'],p['width'],p['height']
            r=min(h*.25,w*.25,l*.2)
            t=min(w,l,h)*.08
            for x in (-l*.32,l*.32):
                for y in (-w/2-t,w/2+t):
                    hub=trimesh.creation.cylinder(radius=r*.35,height=t*.55,sections=sections)
                    hub.apply_transform(trimesh.transformations.rotation_matrix(np.pi/2,(1,0,0)))
                    hub.apply_translation((x,y,r))
                    scene.add_geometry(paint(hub,'darkwood'))
        return scene
    parts=recipe(plan,sections,detail)
    scene=trimesh.Scene()
    for i,mesh in enumerate(parts):
        if not mesh.is_watertight or mesh.volume<=0 or not np.isfinite(mesh.vertices).all():
            raise GeometryError(f'Invalid recipe part {i} for {plan.kind}.')
        scene.add_geometry(mesh,geom_name=f'{plan.kind}_{i}')
    if not parts:
        raise GeometryError('Empty recipe.')
    scene.apply_translation((0,0,-scene.bounds[0,2]))
    return scene
