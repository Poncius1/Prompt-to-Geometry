"""Pons3D — minimal presentation interface; no changes to trained weights."""
import json
from pathlib import Path
from time import perf_counter
from uuid import uuid4

import gradio as gr
from forge3d.neural import NeuralStudio, QUALITY, export_candidate, ROOT
from forge3d.preview import preview_asset, ORIENTATIONS

CSS = """
.gradio-container {max-width: 1920px !important; margin: auto; padding: 12px 20px !important;}
#prompt textarea, #legacy-prompt textarea {font-size: 20px !important; line-height: 1.45;}
#main-view, #legacy-view {min-height: 620px;}
#summary textarea, #legacy-summary textarea {font-size: 15px;}
footer {display: none !important;}
"""


def historical_asset(prompt, version):
    from forge3d.model import MODEL_DIR, MODEL_V2, MODEL_V3, TextGenerator
    from forge3d.dataset_v3 import PREFIX_V3
    from forge3d.geometry import compile_program, export_asset, mesh_metrics
    from forge3d.plans import parse_plan, compile_plan
    paths = {'T5 v1': MODEL_DIR, 'T5 v2': MODEL_V2, 'T5 v3': MODEL_V3}
    path = paths[version]
    if not (path / 'config.json').is_file():
        raise FileNotFoundError(f'Checkpoint no disponible: {path}')
    options = {'prefix': PREFIX_V3} if version == 'T5 v3' else {}
    model = TextGenerator(path, device='cpu', **options)
    start = perf_counter()
    raw = model.generate(prompt, max_new_tokens=96 if version == 'T5 v3' else 512)
    elapsed = perf_counter() - start
    folder = ROOT / 'artifacts' / 'historical_demo' / uuid4().hex
    folder.mkdir(parents=True)
    metadata = {'prompt': prompt, 'model': version, 'prediction': raw, 'inference_seconds': elapsed, 'device': 'cpu'}
    try:
        scene = compile_plan(parse_plan(raw)) if version == 'T5 v3' else compile_program(raw)
        glb, obj = export_asset(scene, folder)
        metadata.update(success=True, metrics=mesh_metrics(scene))
        status = f"{version} · {metadata['metrics']['triangles']:,} triángulos · {elapsed:.2f} s (CPU)"
        return str(glb), status, raw, [str(glb), str(obj), str(folder / 'metadata.json')]
    except Exception as exc:
        metadata.update(success=False, error=str(exc))
        return None, f'{version} · No se pudo compilar: {exc}', raw, [str(folder / 'metadata.json')]
    finally:
        (folder / 'metadata.json').write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding='utf-8')


def create_app(studio=None):
    studio = studio or NeuralStudio()

    def display(folder, budget, view, orientation, grid):
        if not folder:
            return None, 'Genera un modelo primero.', [], {}
        output = Path(folder) / f'optimized_{int(budget)}_0'
        if all((output / name).is_file() for name in ('asset.glb', 'asset.obj', 'metadata.json')):
            m = json.loads((output / 'metadata.json').read_text(encoding='utf-8'))
        else:
            output, m = export_candidate(folder, int(budget), False)
        original = Path(folder) / 'original.glb'
        optimized = output / 'asset.glb'
        status = (f"Seed {m['seed']}  |  {m['original']['triangles']:,} → {m['optimized']['triangles']:,} triángulos"
                  f"  |  {m['steps']} pasos · Guidance {m['guidance']:g}  |  Inferencia {m['inference_seconds']:.2f} s")
        return preview_asset(original if view == 'Original' else optimized, orientation, grid), status, [str(optimized), str(output/'asset.obj'), str(original), str(output/'metadata.json')], m

    def generate(prompt, language, seed, quality, guidance, budget, orientation, grid):
        try:
            folder = studio.sample(prompt, language, seed, QUALITY[quality], guidance, 1)[0]
            return folder, 'Optimizado', *display(folder, budget, 'Optimizado', orientation, grid)
        except Exception as exc:
            return None, 'Optimizado', None, f'{type(exc).__name__}: {exc}', [], {}

    def redisplay(folder, budget, view, orientation, grid):
        try:
            return display(folder, budget, view, orientation, grid)
        except Exception as exc:
            return None, f'{type(exc).__name__}: {exc}', [], {}

    def legacy(prompt, version, orientation, grid):
        try:
            source, status, raw, files = historical_asset(prompt, version)
            return preview_asset(source, orientation, grid) if source else None, status, raw, files, source
        except Exception as exc:
            return None, f'{type(exc).__name__}: {exc}', '', [], None

    def legacy_preview(source, orientation, grid):
        return preview_asset(source, orientation, grid) if source else None

    viewer_options = dict(height='76vh', clear_color=(.20, .23, .28, 1),
                          camera_position=(45, 65, None), zoom_speed=.8,
                          pan_speed=1, interactive=False, show_label=False)
    event_options = dict(concurrency_id='generation', concurrency_limit=1, show_progress='hidden')
    with gr.Blocks(title='Pons3D', theme=gr.themes.Soft(primary_hue='indigo', neutral_hue='slate'), css=CSS) as demo:
        gr.Markdown('# Pons3D Studio\nText-to-3D · Local asset generation')
        folder = gr.State(None)
        old_source = gr.State(None)
        with gr.Tab('Neural · Shap-E'):
            with gr.Row(equal_height=False):
                with gr.Column(scale=2, min_width=285):
                    prompt = gr.Textbox(label='Prompt', lines=7, elem_id='prompt', value='A red vintage sports car with black windows.')
                    language = gr.Radio([('English','en'),('Español','es')], value='en', label='Idioma')
                    run = gr.Button('Generar modelo', variant='primary')
                    with gr.Accordion('Ajustes', open=False):
                        seed = gr.Number(value=42, precision=0, label='Seed', minimum=0, maximum=4294967295)
                        quality = gr.Radio(list(QUALITY), value='Balanced', label='Calidad')
                        guidance = gr.Slider(3,15,value=8,step=.5,label='Guidance')
                        budget = gr.Radio([('5K',5000),('10K',10000),('20K',20000),('Sin límite',0)],value=10000,label='Triángulos')
                        orientation = gr.Dropdown(list(ORIENTATIONS), value='Normal', label='Orientación del visor')
                    with gr.Accordion('Exportar archivos', open=False):
                        files = gr.File(label='GLB / OBJ / JSON (sin cuadrícula)', file_count='multiple', interactive=False)
                        metadata = gr.JSON(label='Datos experimentales')
                with gr.Column(scale=7, min_width=420):
                    with gr.Row():
                        view = gr.Radio(['Optimizado','Original'], value='Optimizado', label='Malla')
                        grid = gr.Checkbox(value=True, label='Cuadrícula')
                    viewer = gr.Model3D(elem_id='main-view', **viewer_options)
                    status = gr.Textbox(label='Resultado', interactive=False, elem_id='summary')
                    gr.Markdown('Arrastra para orbitar · rueda para zoom · clic derecho para desplazar. La cuadrícula y orientación son solo del visor.')
            outputs = [viewer,status,files,metadata]
            run.click(generate,[prompt,language,seed,quality,guidance,budget,orientation,grid],[folder,view,*outputs],**{**event_options,'show_progress':'minimal','show_progress_on':viewer})
            for control in (view,budget,orientation,grid):
                control.input(redisplay,[folder,budget,view,orientation,grid],outputs,**event_options)
        with gr.Tab('Investigación · T5'):
            with gr.Row(equal_height=False):
                with gr.Column(scale=2,min_width=285):
                    old_prompt = gr.Textbox(label='Prompt', lines=7, elem_id='legacy-prompt',value='Create a small wooden cart.')
                    version = gr.Radio(['T5 v1','T5 v2','T5 v3'],value='T5 v3',label='Checkpoint entrenado')
                    old_run = gr.Button('Generar modelo',variant='primary')
                    with gr.Accordion('Ajustes',open=False):
                        old_orientation = gr.Dropdown(list(ORIENTATIONS),value='Normal',label='Orientación del visor')
                    with gr.Accordion('Salida del Transformer',open=False):
                        prediction = gr.Textbox(label='DSL / plan',lines=6,interactive=False)
                        old_files = gr.File(label='Archivos (sin cuadrícula)',file_count='multiple',interactive=False)
                    gr.Markdown('Fine-tuning de T5 → DSL o plan → compilación procedural. Requiere pesos locales.')
                with gr.Column(scale=7,min_width=420):
                    old_grid = gr.Checkbox(value=True,label='Cuadrícula')
                    old_view = gr.Model3D(elem_id='legacy-view', **viewer_options)
                    old_status = gr.Textbox(label='Resultado',interactive=False,elem_id='legacy-summary')
            old_run.click(legacy,[old_prompt,version,old_orientation,old_grid],[old_view,old_status,prediction,old_files,old_source],**{**event_options,'show_progress':'minimal','show_progress_on':old_view})
            for control in (old_grid,old_orientation):
                control.input(legacy_preview,[old_source,old_orientation,old_grid],old_view,**event_options)
    return demo


if __name__ == '__main__':
    create_app().queue(default_concurrency_limit=1).launch(server_name='127.0.0.1',share=False)
