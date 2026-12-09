import argparse
import json
import random
from pathlib import Path

from forge3d.dataset import ROOT, EXAMPLES, NAMES, sample_parameters
from forge3d.geometry import parse_program

DATA_V2 = ROOT / 'data' / 'synthetic_v2'
ES = dict(zip(NAMES, ['caja', 'rampa', 'cilindro', 'cono', 'cápsula', 'esfera', 'escalera', 'muro', 'muro con puerta', 'pino', 'carrito de madera', 'cono de tráfico']))
EN = NAMES | {'TREE': 'pine tree', 'CART': 'wooden cart'}
EN |= {'TABLE': 'table', 'TOWER': 'tower with a conical roof', 'BRIDGE': 'bridge', 'BENCH': 'bench'}
ES |= {'TABLE': 'mesa de cuatro patas', 'TOWER': 'torre con techo cónico', 'BRIDGE': 'puente', 'BENCH': 'banco'}
LABELS = {'width': 'ancho', 'depth': 'profundidad', 'height': 'altura', 'length': 'largo horizontal', 'radius': 'radio', 'angle': 'inclinación', 'steps': 'escalones', 'layers': 'capas de follaje', 'thickness': 'grosor', 'opening': 'ancho de abertura'}
ALIASES = {'en': {'WEDGE': ['inclined ramp', 'inclined platform'], 'CART': ['wagon', 'wooden wagon'], 'TREE': ['fir tree', 'low-poly pine'], 'STAIRS': ['set of stairs']}, 'es': {'WEDGE': ['plataforma inclinada', 'rampa'], 'CART': ['carreta de madera', 'carrito'], 'TREE': ['árbol', 'árbol de pino'], 'STAIRS': ['escalinata', 'escalera']}}
WORDS = {'en': ['zero','one','two','three','four','five','six','seven','eight','nine','ten','eleven','twelve'], 'es': ['cero','uno','dos','tres','cuatro','cinco','seis','siete','ocho','nueve','diez','once','doce']}
COLORS = {'gray': 'gris', 'brown': 'marrón', 'green': 'verde', 'orange': 'naranja', 'white': 'blanco', 'black': 'negro', 'red': 'rojo', 'blue': 'azul'}
DEFAULTS = {k: parse_program(v)[0].parameters for k,v in EXAMPLES.items()}
DEFAULTS |= {'TABLE': {'width': 1.6, 'depth': .8, 'height': .8}, 'TOWER': {'radius': 1, 'height': 4}, 'BRIDGE': {'length': 4, 'width': 2, 'height': 1}, 'BENCH': {'width': 1.5, 'depth': .5, 'height': .6}}
TEMPLATES = {
    'train': {'en': ['Create a {name}{details}.', 'I need a {name}{details}.', 'Make a {name}{details} for a game.', 'Generate a {name}{details}.'], 'es': ['Genera {name}{details}.', 'Quiero {name}{details}.', 'Crea {name}{details} para un videojuego.', 'Necesito {name}{details}.']},
    'validation': {'en': ['Build a {name}{details}.'], 'es': ['Construye {name}{details}.']},
    'test': {'en': ['Please model a {name}{details}.', 'For my level, design a {name}{details}.'], 'es': ['Diseña {name}{details}.', 'Para mi nivel, modela {name}{details}.']},
}


def command(kind, values, color=None, **transform):
    fields = values | transform
    return kind + ' ' + ' '.join(f'{k}={v:.3f}'.rstrip('0').rstrip('.') for k,v in fields.items()) + (f' color={color}' if color else '')


def program_for(kind, p, color=None):
    if kind in EXAMPLES:
        return command(kind, p, color)
    c = color or ('brown' if kind in ('TABLE', 'BENCH') else 'gray')
    def box(w,d,h,x=0,y=0,z=0):
        return command('BOX', {'width':w,'depth':d,'height':h}, c, x=x,y=y,z=z)
    if kind in ('TABLE','BENCH'):
        w,d,h = (p[k] for k in ('width','depth','height'))
        t = max(.05, min(w,d,h)*.15)
        legs = [box(t,t,h-t,x,y,(h-t)/2) for x in (-(w-t)/2,(w-t)/2) for y in (-(d-t)/2,(d-t)/2)]
        if kind == 'BENCH':
            legs = [box(t,d,h-t,x,0,(h-t)/2) for x in (-(w-t)/2,(w-t)/2)]
        return '; '.join([box(w,d,t,z=h-t/2), *legs])
    if kind == 'TOWER':
        r,h = p['radius'],p['height']
        return '; '.join([command('CYLINDER', {'radius':r,'height':h*.75}, c,z=h*.375), command('CONE', {'radius':r*1.15,'height':h*.25}, 'brown',z=h*.875)])
    l,w,h = (p[k] for k in ('length','width','height'))
    t = max(.05,h*.2)
    return '; '.join([box(l,w,t,z=h-t/2), *[box(l*.15,w,h-t,x=x,z=(h-t)/2) for x in (-l*.35,l*.35)]])


def parameters(kind, rng, profile):
    p = DEFAULTS[kind].copy()
    if profile == 'explicit':
        if kind in EXAMPLES:
            p = sample_parameters(kind, rng)
            if kind == 'CART':
                l = rng.randint(12,36)/10
                p = {'length':l,'width':round(l*rng.uniform(.4,.65),2),'height':round(l*rng.uniform(.35,.55),2)}
            if kind == 'TRAFFIC_CONE':
                p = {'height':rng.randint(40,100)/100,'radius':rng.randint(15,35)/100}
            if kind == 'SPHERE':
                p['radius'] = rng.randint(20,600)/100
        else:
            p = {k:round(v*rng.uniform(.75,1.8),2) for k,v in p.items()}
    elif profile in ('small','large','tall','wide'):
        keys = {'tall': {'height'}, 'wide': {'width','radius'}}.get(profile, set(p)-{'angle','steps','layers'})
        factor = .6 if profile == 'small' else 1.5
        p = {k:round(v*factor,2) if k in keys else v for k,v in p.items()}
    if kind == 'CAPSULE':
        p['height'] = max(p['height'], round(2*p['radius'],2))
    if kind == 'DOORWAY':
        p['opening'] = min(p['opening'], round(p['width']*.6,2))
    return p


def generate_v2(folder=DATA_V2, count=10000, seed=42):
    if count < 160:
        raise ValueError('Use at least 160 records.')
    rng = random.Random(seed)
    folder.mkdir(parents=True, exist_ok=True)
    sizes = {'train':count*8//10,'validation':count//10,'test':count-count*8//10-count//10}
    owners = {}
    for split,size in sizes.items():
        rows = []
        for i in range(size):
            kind = list(DEFAULTS)[i % len(DEFAULTS)]
            lang = ('en','es')[(i//len(DEFAULTS))%2]
            profile = rng.choice(['explicit']*6 + ['partial']*2 + ['default','small','large','tall','wide'])
            if profile == 'tall' and 'height' not in DEFAULTS[kind] or profile == 'wide' and not {'width','radius'} & DEFAULTS[kind].keys():
                profile = 'small'
            color = rng.choice(list(COLORS)) if rng.random()<.25 and kind not in ('TRAFFIC_CONE',) else None
            # Open prompts have a shared canonical default by design; numeric examples are split by target.
            for _ in range(5000):
                p = parameters(kind,rng,profile)
                if profile == 'partial':
                    key = rng.choice([k for k in p if k not in ('steps','layers','opening')])
                    p[key] = parameters(kind,rng,'explicit')[key]
                    if kind == 'CAPSULE' and p['height'] < 2*p['radius'] or kind == 'DOORWAY' and p['opening'] >= p['width']:
                        continue
                target = program_for(kind,p,color)
                try:
                    parse_program(target)
                except ValueError:
                    continue
                group = (kind, tuple(sorted(p.items())))
                if profile != 'explicit' or owners.get(group,split)==split:
                    break
            else:
                raise RuntimeError(f'Unable to sample {kind}')
            if profile == 'explicit':
                owners[group] = split
            name = (EN if lang=='en' else ES)[kind]
            if kind in ALIASES[lang] and rng.random() < .3:
                name = rng.choice(ALIASES[lang][kind])
            if profile in ('small','large','tall','wide'):
                adj = {'small':'pequeño','large':'grande','tall':'alto','wide':'ancho'}[profile] if lang=='es' else profile
                if lang=='es':
                    if kind in ('BOX','WEDGE','CAPSULE','SPHERE','STAIRS','TABLE','TOWER') and adj.endswith('o'):
                        adj = adj[:-1]+'a'
                    name += ' '+adj
                else:
                    name = adj+' '+name
            if color:
                name = name+' de color '+COLORS[color] if lang=='es' else color+' '+name
            fields = list(p.items()) if profile=='explicit' else [(key,p[key])] if profile=='partial' else []
            rng.shuffle(fields)
            def phrase(k,v):
                unit = (' grados' if k=='angle' else '' if k in ('steps','layers') else ' m') if lang=='es' else (' degrees' if k=='angle' else '' if k in ('steps','layers') else ' m')
                label = LABELS[k] if lang=='es' else ('horizontal length' if k=='length' and kind=='WEDGE' else k)
                number = WORDS[lang][int(v)] if float(v).is_integer() and 0 <= v <= 12 and rng.random() < .3 else f'{v:g}'
                if lang == 'es' and rng.random() < .25:
                    number = number.replace('.', ',')
                return f'{label} {number}{unit}'
            details = (' con ' if lang=='es' else ' with ')+', '.join(phrase(k,v) for k,v in fields) if fields else ''
            if lang=='es':
                name = ('una ' if kind in ('BOX','WEDGE','CAPSULE','SPHERE','STAIRS','TABLE','TOWER') else 'un ')+name
            templates = TEMPLATES[split][lang]
            idx = rng.randrange(len(templates))
            prompt = templates[idx].format(name=name,details=details)
            rows.append({'id':f'v2_{split}_{i:05}','category':kind,'prompt':prompt,'target':target,'language':lang,'profile':profile,'template_id':f'{split}_{lang}_{idx}','parameters':p})
        rng.shuffle(rows)
        (folder/f'{split}.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows),encoding='utf-8')
    (folder/'metadata.json').write_text(json.dumps({'version':2,'seed':seed,'sizes':sizes,'split_policy':'Explicit parameter tuples grouped across splits; default/partial targets may overlap intentionally. Templates held out; not an unseen-object test.'},indent=2),encoding='utf-8')
    return sizes


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--count',type=int,default=10000)
    parser.add_argument('--seed',type=int,default=42)
    args=parser.parse_args()
    print(generate_v2(count=args.count,seed=args.seed))
