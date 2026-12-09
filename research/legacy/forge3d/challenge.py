from forge3d.dataset_v2 import DEFAULTS, program_for


def challenge_rows():
    cases = [
        ('en','CART','Create a small wooden cart.', {'length':1.2,'width':.6,'height':.6}),
        ('es','CART','Quiero un carrito de madera pequeño.', {'length':1.2,'width':.6,'height':.6}),
        ('es','WEDGE','Necesito una rampa de cuatro metros de largo horizontal, dos de ancho y 30 grados de inclinación.', DEFAULTS['WEDGE']),
        ('en','WEDGE','Make an inclined platform 4 meters long, 2 meters wide, at 30 degrees.', DEFAULTS['WEDGE']),
        ('es','TREE','Hazme un pino pequeño para el bosque.', {'height':1.8,'radius':.6,'layers':3}),
        ('en','TREE','A small pine tree for a forest.', {'height':1.8,'radius':.6,'layers':3}),
        ('es','TABLE','Una mesa de cuatro patas para mi juego.', DEFAULTS['TABLE']),
        ('en','TABLE','A table with four legs for my game.', DEFAULTS['TABLE']),
        ('es','TOWER','Genera una torre con techo cónico.', DEFAULTS['TOWER']),
        ('en','TOWER','Make a tower with a cone-shaped roof.', DEFAULTS['TOWER']),
        ('es','CAPSULE','Una cápsula de radio 0,3 m y altura 1,8 m.', DEFAULTS['CAPSULE']),
        ('en','CAPSULE','A capsule 1.8 meters high with a 0.3 meter radius.', DEFAULTS['CAPSULE']),
    ]
    return [{'id':f'challenge_{i:02}','language':lang,'category':kind,'profile':'challenge','prompt':prompt,'target':program_for(kind,p)} for i,(lang,kind,prompt,p) in enumerate(cases)]
