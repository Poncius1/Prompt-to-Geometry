"""Pons3D Studio: one hybrid text-to-3D workflow."""
import gradio as gr

from forge3d.hybrid import HybridGenerator

CSS = '''
.gradio-container {max-width: 1440px !important; margin: auto !important; padding: 24px !important;}
#brand {padding: 12px 0 20px; border-bottom: 1px solid var(--border-color-primary); margin-bottom: 16px;}
#brand h1 {font-size: 36px; line-height: 1.2; font-weight: 700; letter-spacing: -1px; margin: 0;}
#brand p {font-size: 15px; margin: 6px 0 0; color: var(--body-text-color-subdued);}
#prompt textarea {font-size: 16px; line-height: 1.5;}
#generate {min-height: 52px; font-size: 16px; font-weight: 650;}
#summary {font-size: 15px;}
'''


def create_app():
    engine = HybridGenerator()

    def prepare(prompt, language, plan, style, seed, temperature, top_p):
        return engine.prepare(prompt, language, plan, style, int(seed), float(temperature), float(top_p))

    def inspect(prompt, language, plan, style, seed, temperature, top_p):
        try:
            c = prepare(prompt, language, plan, style, seed, temperature, top_p)
            return c.effective, c.raw_plan, c.plan_status
        except Exception as exc:
            return '', '', f'{type(exc).__name__}: {exc}'

    def generate(prompt, language, plan, style, seed, temperature, top_p, steps, guidance, budget,
                 renderer, reference, extent, suggested, octree, override, fragments, progress=gr.Progress()):
        effective = raw = plan_status = ''
        try:
            progress(0.1, desc='Interpretando el prompt')
            c = prepare(prompt, language, plan, style, seed, temperature, top_p)
            effective, raw, plan_status = c.effective, c.raw_plan, c.plan_status
            progress(0.35, desc='Generando geometría neuronal')
            folder, metadata = engine.generate(c, int(seed), int(steps), float(guidance), int(budget), renderer,
                                               reference if renderer == 'hunyuan' else None, float(extent or 0), suggested, int(octree), override, fragments)
            m = metadata['metrics']
            effective = metadata['actual_prompt']
            summary = (f"### {m['triangles']:,} triángulos · {m['glb_bytes']/1024:.1f} KiB\n"
                       f"Original: {m['original_triangles']:,} triángulos · Generación: {m['inference_seconds']:.2f} s · "
                       f"Procesamiento: {m['geometry_seconds']:.2f} s\n\n"
                       f"Partes cerradas: {'sí' if m['watertight_parts'] else 'no'} · "
                       f"Escala: {'normalizada en metros' if m['scale_target_max_extent_m'] else 'unidades del modelo'}")
            files = [str(folder / x) for x in ('asset.glb', 'asset.obj', 'metadata.json')]
            ref = folder / 'reference.png'
            if ref.exists():
                files.append(str(ref))
            status = 'Malla exportada. Revisa forma, color y topología. ' + ' '.join(metadata['warnings'])
            return str(folder / 'asset.glb'), str(ref) if ref.exists() else None, summary, status, files, effective, raw, plan_status, metadata
        except Exception as exc:
            if 'out of memory' in str(exc).lower():
                engine.release_gpu()
            return None, None, 'No se exportó un asset.', f'{type(exc).__name__}: {exc}', [], effective, raw, plan_status, {}

    theme = gr.themes.Soft(primary_hue='indigo', neutral_hue='slate', font=['Inter', 'Arial', 'sans-serif'])
    with gr.Blocks(title='Pons3D Studio', theme=theme, css=CSS) as demo:
        gr.HTML('<div id="brand"><h1>Pons3D Studio</h1><p>Generación neuronal de assets 3D · Local · English / Español</p></div>')
        with gr.Row(equal_height=False):
            with gr.Column(scale=4, min_width=300):
                gr.Markdown('### Describe tu objeto')
                prompt = gr.Textbox(label='Descripción', value='Un pequeño cofre de madera con herrajes dorados.', lines=4, elem_id='prompt')
                with gr.Row():
                    language = gr.Radio([('Español', 'es'), ('English', 'en')], value='es', label='Idioma del prompt')
                    style = gr.Checkbox(value=True, label='Estilo low-poly', info='Añade una instrucción de estilo; no garantiza topología low-poly.')
                gr.Markdown('### Control creativo')
                seed = gr.Number(value=42, precision=0, label='Semilla', info='Controla el ruido inicial; misma configuración favorece la reproducibilidad.')
                steps = gr.Slider(16, 64, value=32, step=8, label='Pasos de difusión', info='Más pasos pueden mejorar la forma, pero no siempre.')
                guidance = gr.Slider(1, 20, value=10, step=.5, label='Fuerza del condicionamiento', info='Influencia del texto en Shap-E o de la imagen en Hunyuan; valores altos pueden introducir artefactos.')
                budget = gr.Radio([('Original', 0), ('5K', 5000), ('10K', 10000), ('20K', 20000), ('40K', 40000)], value=10000, label='Triángulos objetivo', info='QEM reduce la malla después de generarla. Original conserva la resolución nativa.')
                run = gr.Button('Generar asset', variant='primary', elem_id='generate')
                with gr.Accordion('Configuración avanzada', open=False):
                    plan = gr.Checkbox(value=True, label='Usar Pons3D-T5 v3', info='Añade una pista de categoría si es consistente; nunca reemplaza el objeto solicitado.')
                    temperature = gr.Slider(0, 1.3, value=0, step=.05, label='Temperatura de T5', info='Diversidad de la predicción del plan. 0 = greedy. No afecta directamente a la difusión.')
                    top_p = gr.Slider(.1, 1, value=.9, step=.05, label='Top-p de T5', info='Solo se utiliza si la temperatura es mayor a cero.')
                    suggested = gr.Checkbox(value=False, label='Aplicar escala sugerida por T5', info='Escala uniforme por dimensión máxima estimada; no garantiza cada medida.')
                    extent = gr.Number(value=0, label='Dimensión máxima manual (m)', info='0 = sin escala manual. Un valor positivo tiene prioridad sobre T5.')
                    fragments = gr.Checkbox(value=False, label='Eliminar fragmentos pequeños', info='Puede eliminar piezas legítimas. Desactivado por defecto.')
                    renderer = gr.Radio([('Shap-E · verificado en v3', 'shap-e'), ('Hunyuan3D-2mini · experimental', 'hunyuan')], value='shap-e', label='Motor neuronal', info='Hunyuan requiere un entorno separado; genera forma, no textura.')
                    with gr.Group(visible=False) as image_controls:
                        reference = gr.Image(type='filepath', label='Referencia opcional', sources=['upload'])
                        octree = gr.Radio([128, 256, 380], value=256, label='Resolución de extracción Hunyuan', info='Mayor resolución aumenta memoria y detalle potencial.')
                        gr.Markdown('Sin referencia se genera una imagen local con SD-Turbo. La preparación inicial puede descargar varios GB.')
                    renderer.change(lambda r: (gr.update(visible=r=='hunyuan'), gr.update(value=5 if r=='hunyuan' else 10)), renderer, [image_controls, guidance])
                    override = gr.Textbox(label='Prompt inglés manual (opcional)', info='Si se completa, sustituye el condicionamiento textual preparado; la escala sigue siendo independiente.', lines=2)
                    inspect_button = gr.Button('Inspeccionar condicionamiento')
            with gr.Column(scale=7, min_width=340):
                gr.Markdown('### Resultado 3D')
                viewer = gr.Model3D(label='Vista 3D', height=480)
                summary = gr.Markdown('Describe un objeto y genera una propuesta.', elem_id='summary')
                status = gr.Textbox(label='Estado', interactive=False, lines=2)
                files = gr.File(label='Exportación · GLB / OBJ / metadatos', file_count='multiple')
                with gr.Accordion('Trazabilidad y diagnóstico', open=False):
                    effective = gr.Textbox(label='Prompt efectivo en inglés', interactive=False, lines=3)
                    raw = gr.Textbox(label='Plan T5 original', interactive=False)
                    plan_status = gr.Textbox(label='Estado del plan', interactive=False)
                    ref_view = gr.Image(label='Referencia utilizada por Hunyuan', interactive=False)
                    metadata = gr.JSON(label='Metadatos del experimento')
        inputs = [prompt, language, plan, style, seed, temperature, top_p]
        inspect_button.click(inspect, inputs, [effective, raw, plan_status], concurrency_id='gpu', concurrency_limit=1)
        run.click(generate, [*inputs, steps, guidance, budget, renderer, reference, extent, suggested, octree, override, fragments],
                  [viewer, ref_view, summary, status, files, effective, raw, plan_status, metadata], concurrency_id='gpu', concurrency_limit=1)
        gr.Markdown('Prototipo de investigación. Las formas neuronales no garantizan escala física, topología cerrada ni calidad artística final.')
    return demo


if __name__ == '__main__':
    create_app().queue(default_concurrency_limit=1).launch(server_name='127.0.0.1', share=False)
