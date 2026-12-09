import json
import random

import numpy as np
import pytest
import trimesh

from forge3d.backends import known_categories, validate_intent
from forge3d.dataset import read_split
from forge3d.dataset_v3 import generate_v3, challenge_rows
from forge3d.geometry import GeometryError, mesh_metrics
from forge3d.plans import DEFAULTS, DEFAULT_COLOR, Plan, parse_plan, serialize, compile_plan


@pytest.mark.parametrize('kind', list(DEFAULTS))
def test_recipe(kind):
    plan=Plan(kind,DEFAULTS[kind],DEFAULT_COLOR[kind])
    parsed=parse_plan(serialize(plan))
    assert parsed==plan
    scene=compile_plan(parsed,16,1)
    assert mesh_metrics(scene)['watertight_parts']
    assert mesh_metrics(scene)['triangles']>0
    assert abs(scene.bounds[0,2])<1e-6


@pytest.mark.parametrize('program', ['UNSUPPORTED','DRAGON radius=2 color=green','HOUSE width=3 depth=2 color=gray',
                                    'TABLE width=nan depth=2 height=1 color=brown','BOX width=1 width=1 depth=1 height=1 color=red',
                                    'CAPSULE radius=2 height=1 color=gray','BOX width=1 depth=1 height=1 color=purple'])
def test_invalid_plan(program):
    with pytest.raises(GeometryError):
        parse_plan(program)


def test_intent_guard():
    plan=Plan('BENCH',DEFAULTS['BENCH'],'brown')
    assert known_categories('Create a red traffic cone.')=={'TRAFFIC_CONE'}
    assert known_categories('Quiero una caja de madera pequeña.')=={'CRATE'}
    with pytest.raises(GeometryError):
        validate_intent('A cute fantasy dragon.',plan)
    with pytest.raises(GeometryError):
        validate_intent('Genera un cofre del tesoro.',plan)
    assert validate_intent('A wooden bench.',plan)==plan


def test_dataset_v3(tmp_path):
    assert generate_v3(tmp_path,count=960)=={'train':768,'validation':96,'test':96}
    prompts={}
    owner={}
    for split in ('train','validation','test'):
        rows=read_split(tmp_path,split)
        assert {r['language'] for r in rows}=={'en','es'}
        assert any(r['target']=='UNSUPPORTED' for r in rows)
        for row in rows:
            assert prompts.setdefault(row['prompt'].casefold(),row['target'])==row['target']
            if row['target']=='UNSUPPORTED':
                continue
            plan=parse_plan(row['target'])
            if row['profile'] in ('explicit','partial'):
                key=(plan.kind,tuple(sorted(plan.parameters.items())))
                assert owner.setdefault(key,split)==split
        for row in random.Random(42).sample(rows,min(40,len(rows))):
            if row['target']!='UNSUPPORTED':
                assert mesh_metrics(compile_plan(parse_plan(row['target'])))['triangles']>0
    assert json.loads((tmp_path/'metadata.json').read_text())['version']==3


def test_challenge():
    rows=challenge_rows()
    assert len(rows)==18
    for row in rows:
        if row['target']!='UNSUPPORTED':
            compile_plan(parse_plan(row['target']))


def test_color_transfer(tmp_path,monkeypatch):
    import forge3d.pipeline as pipeline
    monkeypatch.setattr(pipeline,'ROOT',tmp_path)
    mesh=trimesh.creation.icosphere(subdivisions=2)
    mesh.visual.vertex_colors=np.tile([230,35,40,255],(len(mesh.vertices),1))
    def simplified(self,face_count):
        return trimesh.creation.icosphere(subdivisions=1)
    monkeypatch.setattr(trimesh.Trimesh,'simplify_quadric_decimation',simplified)
    result=pipeline.build_neural_asset(mesh,'red rock',1,42,32,12,80)
    assert result.metrics['triangles']<result.metrics['original_triangles']
    assert result.metrics['vertex_colors_preserved']
    loaded=trimesh.load(result.glb,force='mesh')
    assert np.all(loaded.visual.vertex_colors[:,:3]==[230,35,40])


def test_evaluation_counts_invalid_as_failure():
    from evaluate import evaluate_row,summarize
    class Fake:
        def generate(self,*args,**kwargs):
            return 'WRONG'
    row=challenge_rows()[0]
    result=evaluate_row(Fake(),'v3',row)
    summary=summarize([result],'v3')
    assert summary['supported_category_accuracy']==0
    assert summary['supported_compile_rate']==0
