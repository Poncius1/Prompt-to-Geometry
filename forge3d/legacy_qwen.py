import gc
from pathlib import Path
from tempfile import TemporaryDirectory

from forge3d.geometry import SCHEMA, PALETTE, parse_program
from forge3d.dataset import EXAMPLES


class QwenGenerator:
    def __init__(self):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        name = 'Qwen/Qwen2.5-1.5B-Instruct'
        self.tokenizer = AutoTokenizer.from_pretrained(name)
        self.model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=torch.float16 if self.device == 'cuda' else torch.float32).to(self.device).eval()

    def generate(self, prompt, seed=42, temperature=0):
        schema = '\n'.join(f'{kind}: '+', '.join(fields) for kind,fields in SCHEMA.items())
        examples = '\n'.join(EXAMPLES.values())
        instructions = f'''Translate English or Spanish requests to ForgeDSL. Output only commands, separated by semicolons. Never output Python, Markdown or explanations. Use meters and degrees. Each command needs all required fields. Coordinates x,y,z are local bounding-box center; rx,ry,rz are optional rotations in degrees. Up is Z. Max 16 commands. Optional color from {', '.join(PALETTE)}. Use physically plausible dimensions; small wooden carts about 1.2 m long, 0.6 m wide, 0.6 m high. Compose unknown objects with primitives. Do not invent commands. Required fields:\n{schema}\nExamples of valid commands:\n{examples}\nExample table: BOX width=1.6 depth=0.8 height=0.1 z=0.75; BOX width=0.1 depth=0.1 height=0.7 x=-0.7 y=-0.3 z=0.35; BOX width=0.1 depth=0.1 height=0.7 x=0.7 y=-0.3 z=0.35; BOX width=0.1 depth=0.1 height=0.7 x=-0.7 y=0.3 z=0.35; BOX width=0.1 depth=0.1 height=0.7 x=0.7 y=0.3 z=0.35'''
        messages = [{'role':'system','content':instructions},{'role':'user','content':prompt}]
        text = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.tokenizer(text, return_tensors='pt').to(self.device)
        self.torch.manual_seed(seed)
        options = {'max_new_tokens':512,'do_sample':temperature>0}
        if temperature>0:
            options.update(temperature=temperature,top_p=.9)
        with self.torch.inference_mode():
            output = self.model.generate(**inputs, **options)
        return self.tokenizer.decode(output[0,inputs.input_ids.shape[1]:], skip_special_tokens=True).strip()


