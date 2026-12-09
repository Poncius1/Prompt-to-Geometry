"""Model adapters. Optional diffusion libraries are loaded only on demand."""
import gc
import os
import re
from pathlib import Path
from tempfile import TemporaryDirectory

from forge3d.plans import ALIASES, DEFAULTS, DEFAULT_COLOR, Plan, parse_plan, serialize
from forge3d.geometry import PALETTE, GeometryError


def release_models(cache):
    cache.clear()
    gc.collect()
    import torch
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def known_categories(prompt):
    text = prompt.casefold()
    matches = [(len(alias), kind, match.span()) for kind, aliases in ALIASES.items() for alias in aliases
               for match in re.finditer(r'(?<!\w)' + re.escape(alias) + r'(?!\w)', text)]
    selected = []
    for _, kind, span in sorted(matches, reverse=True):
        if not any(span[0] < end and span[1] > start for _, (start, end) in selected):
            selected.append((kind, span))
    return {kind for kind, _ in selected}


def validate_intent(prompt, plan):
    """Conservative lexical guard, not a semantic similarity score."""
    categories = known_categories(prompt)
    if not categories:
        raise GeometryError('No supported asset family recognized. Try Shap-E for free-form objects.')
    if plan.kind not in categories:
        raise GeometryError(f'Model predicted {plan.kind}, which does not match a recognized object in the prompt. Try another seed or backend.')
    return plan


class QwenGenerator:
    def __init__(self):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.model_id = os.environ.get('PONS3D_QWEN_MODEL', 'Qwen/Qwen2.5-1.5B-Instruct')
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_id)
        dtype = torch.float16 if self.device == 'cuda' else torch.float32
        self.model = AutoModelForCausalLM.from_pretrained(self.model_id, torch_dtype=dtype).to(self.device).eval()
        examples = '\n'.join(serialize(Plan(k,p,DEFAULT_COLOR[k])) for k,p in DEFAULTS.items())
        self.instructions = ('Interpret a single English or Spanish request for a game asset. Return exactly one line from the schema below, with all required fields. '
                             'Use meters, degrees and numeric values, keep explicit dimensions, use the listed defaults otherwise. Small=0.6 times defaults; large=1.5 times. '
                             'For unsupported objects return UNSUPPORTED. Do not invent categories. Do not add explanations, quotes or markdown. '
                             f'Colors: {", ".join(PALETTE)}. Default plans and allowed schema:\n{examples}')

    def generate(self, prompt, seed=42, temperature=0, top_p=.9, repair=True):
        messages = [{'role':'system','content':self.instructions},{'role':'user','content':prompt}]
        self.torch.manual_seed(int(seed))
        for attempt in range(2 if repair else 1):
            text = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            inputs = self.tokenizer(text, return_tensors='pt').to(self.device)
            options = {'max_new_tokens':96, 'do_sample':temperature>0 and attempt==0, 'pad_token_id':self.tokenizer.eos_token_id}
            if options['do_sample']:
                options.update(temperature=float(temperature),top_p=float(top_p))
            with self.torch.inference_mode():
                output=self.model.generate(**inputs,**options)
            raw=self.tokenizer.decode(output[0,inputs.input_ids.shape[1]:],skip_special_tokens=True).strip()
            if raw == 'UNSUPPORTED':
                return raw
            try:
                return serialize(parse_plan(raw))
            except GeometryError as exc:
                if not repair or attempt:
                    return raw
                messages += [{'role':'assistant','content':raw},{'role':'user','content':f'Invalid plan: {exc}. Correct the format. Return exactly one valid plan or UNSUPPORTED.'}]
        return raw


class NeuralGenerator:
    MODEL_ID = 'openai/shap-e'

    def __init__(self):
        import torch
        from diffusers import ShapEPipeline
        from transformers import CLIPTextConfig, CLIPTextModelWithProjection
        from huggingface_hub import hf_hub_download
        from safetensors.torch import load_file

        if not torch.cuda.is_available():
            raise RuntimeError('Shap-E requires CUDA in this prototype.')
        self.torch = torch
        config_path = hf_hub_download(self.MODEL_ID, filename='text_encoder/config.json')
        config = CLIPTextConfig.from_json_file(config_path)
        config.hidden_size = 768
        config.intermediate_size = 3072
        config.num_attention_heads = 12
        config.num_hidden_layers = 12
        config.projection_dim = 768
        weights_path = hf_hub_download(self.MODEL_ID, filename='text_encoder/model.fp16.safetensors')
        encoder = CLIPTextModelWithProjection(config)
        state = load_file(weights_path, device='cpu')
        state.pop('text_model.embeddings.position_ids', None)
        encoder.load_state_dict(state, strict=True)
        encoder = encoder.to(dtype=torch.float16).eval()
        del state
        self.pipe = ShapEPipeline.from_pretrained(self.MODEL_ID, text_encoder=encoder, torch_dtype=torch.float16)
        self.pipe.enable_model_cpu_offload()

    def generate(self, prompt, seed=42, steps=32, guidance=15):
        import trimesh
        from diffusers.utils import export_to_ply

        generator = self.torch.Generator(device='cpu').manual_seed(int(seed))
        with self.torch.inference_mode():
            result=self.pipe(prompt=prompt, generator=generator, num_inference_steps=int(steps), guidance_scale=float(guidance), output_type='mesh')
        with TemporaryDirectory() as folder:
            path=Path(folder)/'mesh.ply'
            export_to_ply(result.images[0],str(path))
            mesh=trimesh.load(path,force='mesh')
        if mesh.is_empty:
            raise GeometryError('Shap-E returned an empty mesh.')
        return mesh
