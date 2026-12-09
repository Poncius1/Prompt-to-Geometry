"""Bilingual semantic-plan dataset. All targets are deterministic and auditable."""
import argparse
import json
import hashlib
import random
from collections import Counter
from pathlib import Path

from forge3d.dataset import ROOT, sample_parameters
from forge3d.geometry import SCHEMA, GeometryError
from forge3d.plans import ALIASES, DEFAULTS, DEFAULT_COLOR, NAMES, Plan, parse_plan, serialize

DATA_V3 = ROOT / 'data' / 'synthetic_v3'
PREFIX_V3 = 'Generate a Pons3D asset plan: '
LABELS = {'width': ('width','ancho'), 'depth': ('depth','profundidad'), 'height': ('height','altura'),
          'length': ('length','largo'), 'radius': ('radius','radio'), 'angle': ('angle','inclinación'),
          'steps': ('steps','escalones'), 'layers': ('foliage layers','capas de follaje'),
          'thickness': ('thickness','grosor'), 'opening': ('opening width','ancho de abertura')}
COLORS = {'red':'rojo','blue':'azul','green':'verde','gray':'gris','brown':'marrón','white':'blanco','black':'negro'}
TEMPLATES = {
    'train': [('Create a {name}{details}.','Crea {name}{details}.'),('I need a {name}{details} for a game.','Necesito {name}{details} para un juego.'),
              ('Make a {name}{details}.','Hazme {name}{details}.'),('A low-poly {name}{details}.','Un modelo low-poly de {name}{details}.'),
              ('Generate a {name}{details}.','Genera {name}{details}.'),('Could you build a {name}{details}?','¿Puedes hacer {name}{details}?'),
              ('For my level I want a {name}{details}.','Quiero {name}{details} para mi nivel.'),('{name}{details}, please.','{name}{details}, por favor.')],
    'validation': [('Please design a {name}{details}.','Diseña {name}{details}.')],
    'test': [('Model a {name}{details} as an asset.','Modela {name}{details} como asset.'),('Give me a {name}{details}.','Me gustaría tener {name}{details}.')],
}
NEGATIVES = [('fantasy dragon','dragón de fantasía'),('realistic human','persona realista'),('sports car','automóvil deportivo'),
             ('cat','gato'),('dog','perro'),('airplane','avión'),('octopus','pulpo'),('spaceship','nave espacial'),
             ('horse','caballo'),('motorcycle','motocicleta'),('robot','robot'),('sword','espada'),('skull','cráneo'),
             ('bird','pájaro'),('guitar','guitarra'),('flower','flor'),('ship','barco'),('dinosaur','dinosaurio')]
HELD_OUT = {'validation':[('elephant','elefante'),('unicorn','unicornio'),('whale','ballena'),('spider','araña')],
            'test':[('butterfly','mariposa'),('dolphin','delfín'),('crocodile','cocodrilo'),('kangaroo','canguro')]}
WORDS = [('zero','cero'),('one','uno'),('two','dos'),('three','tres'),('four','cuatro'),('five','cinco'),('six','seis'),
         ('seven','siete'),('eight','ocho'),('nine','nueve'),('ten','diez'),('eleven','once'),('twelve','doce')]
FEMININE = {'BOX','WEDGE','CAPSULE','SPHERE','STAIRS','TABLE','TOWER','HOUSE','CHAIR','FENCE','ROCK'}
NO_COLOR = {'TRAFFIC_CONE','LAMP'}
COUNTS = {'steps','layers'}


def scaled(kind, profile):
    p = DEFAULTS[kind].copy()
    factor = {'small':.6,'large':1.5,'tall':1.5,'wide':1.5}.get(profile,1)
    keys = {'tall':{'height'},'wide':{'width','radius'}}.get(profile,set(p)-{'angle',*COUNTS})
    for k in keys & p.keys():
        p[k] = round(p[k]*factor, 2)
    if kind=='CAPSULE':
        p['height']=max(p['height'],2*p['radius'])
    if kind=='DOORWAY':
        p['opening']=min(p['opening'],round(p['width']*.6,2))
    return p


def explicit(kind, rng):
    if kind in SCHEMA and kind not in ('CART','TREE','TRAFFIC_CONE'):
        p = sample_parameters(kind,rng)
        if kind=='SPHERE':
            p['radius']=rng.randint(20,600)/100
        return p
    p = {k:round(v*rng.uniform(.65,1.7),3) if k not in COUNTS else rng.randint(2,5) for k,v in DEFAULTS[kind].items()}
    return p


def number(v, lang, rng):
    if float(v).is_integer() and 0<=v<=12 and rng.random()<.4:
        return WORDS[int(v)][lang]
    s=f'{v:g}'
    return s.replace('.',',') if lang and rng.random()<.5 else s


def describe_fields(fields, lang, rng):
    fields=list(fields)
    rng.shuffle(fields)
    phrases=[]
    for key,value in fields:
        n=number(value,lang,rng)
        label=LABELS[key][lang]
        unit='' if key in COUNTS else (' grados' if lang else ' degrees') if key=='angle' else ' m'
        if rng.random()<.5 and key not in COUNTS:
            phrases.append(f'{label} {n}{unit}')
        elif key in COUNTS:
            phrases.append(f'{n} {label}')
        else:
            phrases.append(f'{n}{unit} de {label}' if lang else f'{n}{unit} {label}')
    return (' con ' if lang else ' with ')+(', '.join(phrases)) if phrases else ''


def generate_v3(folder=DATA_V3, count=24000, seed=42):
    if count<480:
        raise ValueError('At least 480 samples required.')
    rng=random.Random(seed)
    folder=Path(folder)
    folder.mkdir(parents=True,exist_ok=True)
    sizes={'train':count*8//10,'validation':count//10,'test':count-count*8//10-count//10}
    seen_prompts={}
    summaries={}
    kinds=list(DEFAULTS)
    for split,size in sizes.items():
        rows=[]
        for i in range(size):
            lang=(i//len(kinds))%2
            language=('en','es')[lang]
            kind=kinds[i%len(kinds)]
            negative=(i%11==0)
            profile=rng.choice(['explicit']*4+['partial']*2+['default']*3+['small','large','tall','wide'])
            if profile=='wide' and not {'width','radius'} & DEFAULTS[kind].keys() or profile=='tall' and 'height' not in DEFAULTS[kind]:
                profile='default'
            color=DEFAULT_COLOR[kind] if kind in NO_COLOR or rng.random()<.7 else rng.choice(list(COLORS))
            for attempt in range(1000):
                if negative:
                    pool=NEGATIVES if split=='train' else HELD_OUT[split]
                    name=rng.choice(pool)[lang]
                    target='UNSUPPORTED'
                    p={}
                    category='UNSUPPORTED'
                    fields=[]
                    profile='unsupported'
                    if rng.random()<.7:
                        adjective=rng.choice(('small','low-poly','detailed','cute','stylized') if not lang else ('de estilo low-poly','para un juego','de fantasía','estilizado','con detalles'))
                        name=f'{name} {adjective}' if lang else f'{adjective} {name}'
                else:
                    category=kind
                    p=scaled(kind,profile)
                    fields=[]
                    if profile=='explicit':
                        p=explicit(kind,rng)
                        fields=list(p.items())
                    elif profile=='partial':
                        key=rng.choice(list(p))
                        p[key]=explicit(kind,rng)[key]
                        fields=[(key,p[key])]
                    try:
                        target=serialize(parse_plan(serialize(Plan(kind,p,color))))
                    except GeometryError:
                        continue
                    if profile in ('explicit','partial'):
                        group=(kind,tuple(sorted(p.items())))
                        bucket=int(hashlib.sha256(repr((kind,tuple((k,format(v,'.9g')) for k,v in sorted(p.items())))).encode()).hexdigest()[:8],16)%10
                        owner='train' if bucket<8 else 'validation' if bucket==8 else 'test'
                        if owner!=split:
                            continue
                    name=NAMES[kind][lang]
                    # Aliases are intentionally shared between partitions; held-out templates test phrasing, not unknown vocabulary.
                    if rng.random()<.35:
                        options=ALIASES[kind]
                        subset=options[len(options)//2:] if lang else options[:len(options)//2]
                        if kind=='HOUSE':
                            subset=('casa','cabaña') if lang else ('house','cottage','cabin')
                        if kind=='BOX':
                            subset=('caja',) if lang else ('box',)
                        # Use curated bilingual display names for ambiguous alias lists.
                        name=rng.choice(subset) if subset and kind not in ('DOORWAY','TRAFFIC_CONE','LAMP','CRATE','SPHERE','CHEST') else name
                    if profile in ('small','large','tall','wide'):
                        adj={'small':'pequeño','large':'grande','tall':'alto','wide':'ancho'}[profile] if lang else profile
                        if lang and kind in FEMININE and adj.endswith('o'):
                            adj=adj[:-1]+'a'
                        name=f'{name} {adj}' if lang else f'{adj} {name}'
                    if color!=DEFAULT_COLOR[kind]:
                        name=f'{name} de color {COLORS[color]}' if lang else f'{color} {name}'
                if lang:
                    feminine = any(name.startswith(word) for word in ('persona','nave','motocicleta','espada','guitarra','flor','ballena','araña','mariposa')) if negative else kind in FEMININE
                    article='una' if feminine else 'un'
                    name=f'{article} {name}'
                detail=describe_fields(fields,lang,rng)
                features={
                    'HOUSE':('with a pitched roof and timber door','con techo a dos aguas y puerta de madera'),
                    'CHEST':('with brass-colored fittings','con herrajes dorados'),
                    'CHAIR':('with a backrest and four legs','con respaldo y cuatro patas'),
                    'BARREL':('with metal hoops','con aros metálicos'),
                    'TABLE':('with four legs','para un comedor'),
                    'CART':('with four wheels','con cuatro ruedas'),
                    'LAMP':('with a glowing-looking lantern housing','con una linterna decorativa'),
                }
                if not negative and not fields and kind in features and rng.random()<.4:
                    detail=' '+features[kind][lang]
                template_index=rng.randrange(len(TEMPLATES[split]))
                prompt=TEMPLATES[split][template_index][lang].format(name=name,details=detail)
                if not lang:
                    prompt=prompt.replace(' a inclined',' an inclined').replace(' a airplane',' an airplane').replace(' a octopus',' an octopus').replace(' a elephant',' an elephant')
                normalized=prompt.casefold()
                if normalized in seen_prompts and seen_prompts[normalized]!=target:
                    continue
                break
            else:
                raise RuntimeError(f'Unable to sample {split}/{kind}/{profile}')
            seen_prompts[normalized]=target
            rows.append({'id':f'v3_{split}_{i:05}','category':category,'language':language,'profile':profile,'prompt':prompt,'target':target,'parameters':p})
        rng.shuffle(rows)
        (folder/f'{split}.jsonl').write_text(''.join(json.dumps(row,ensure_ascii=False)+'\n' for row in rows),encoding='utf-8')
        summaries[split]={'count':len(rows),'languages':dict(Counter(r['language'] for r in rows)), 'categories':dict(Counter(r['category'] for r in rows)), 'profiles':dict(Counter(r['profile'] for r in rows)), 'unique_prompts':len({r['prompt'] for r in rows})}
    (folder/'metadata.json').write_text(json.dumps({'version':3,'seed':seed,'splits':summaries,'limitations':'Synthetic templates; canonical defaults and some paraphrases overlap. Explicit and partial numeric tuples grouped by split. Not a test of unseen object families.'},indent=2),encoding='utf-8')
    return sizes


def challenge_rows():
    cases=[('en','HOUSE','A small medieval cottage with a triangular roof and wooden door.','small'),('es','HOUSE','Quiero una casa medieval pequeña con techo triangular y puerta de madera.','small'),
           ('en','CHEST','A treasure chest with golden decorations.','default'),('es','CHEST','Hazme un cofre del tesoro con adornos dorados.','default'),
           ('en','CART','A small wooden wagon for my RPG.','small'),('es','CART','Necesito una carreta de madera pequeña.','small'),
           ('en','TABLE','A table with four legs.','default'),('es','TABLE','Una mesa de cuatro patas para mi juego.','default'),
           ('en','TREE','A tall pine for a forest scene.','tall'),('es','TREE','Un pino alto para el bosque.','tall'),
           ('en','BARREL','A wooden barrel for a tavern.','default'),('es','BARREL','Un barril de madera para una taberna.','default'),
           ('en','CHAIR','A wooden chair for a cabin.','default'),('es','CHAIR','Una silla de madera para una cabaña.','default'),
           ('en','UNSUPPORTED','A cute low-poly fantasy dragon.','unsupported'),('es','UNSUPPORTED','Un dragón de fantasía adorable.','unsupported'),
           ('en','UNSUPPORTED','A swimming dolphin.','unsupported'),('es','UNSUPPORTED','Una mariposa de colores.','unsupported')]
    return [{'id':f'challenge_{i:02}','language':lang,'category':kind,'profile':profile,'prompt':prompt,
             'target':'UNSUPPORTED' if kind=='UNSUPPORTED' else serialize(Plan(kind,scaled(kind,profile),DEFAULT_COLOR[kind]))}
            for i,(lang,kind,prompt,profile) in enumerate(cases)]


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--count',type=int,default=24000)
    parser.add_argument('--seed',type=int,default=42)
    args=parser.parse_args()
    print(generate_v3(count=args.count,seed=args.seed))
