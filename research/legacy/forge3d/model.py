from pathlib import Path

from forge3d.dataset import PREFIX, ROOT

BASE_MODEL = 'google/flan-t5-small'
MODEL_DIR = ROOT / 'artifacts' / 'models' / 'forge3d-t5'


MODEL_V2 = ROOT / 'artifacts' / 'models' / 'forge3d-t5-v2'
MODEL_V3 = ROOT / 'artifacts' / 'models' / 'pons3d-t5-v3'


class TextGenerator:
    def __init__(self, model_path: str | Path = MODEL_DIR, device: str | None = None, prefix: str = PREFIX):
        import torch
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

        self.torch = torch
        self.prefix = prefix
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.tokenizer = AutoTokenizer.from_pretrained(str(model_path))
        self.model = AutoModelForSeq2SeqLM.from_pretrained(str(model_path)).to(self.device).eval()

    def generate(self, prompt: str, seed: int = 42, temperature: float = 0, max_new_tokens: int = 512, top_p: float = .9) -> str:
        if not prompt.strip() or len(prompt) > 500:
            raise ValueError('Prompt must contain 1–500 characters.')
        torch = self.torch
        torch.manual_seed(seed)
        inputs = self.tokenizer(self.prefix + prompt, return_tensors='pt', truncation=True, max_length=256).to(self.device)
        options = {'do_sample': temperature > 0, 'max_new_tokens': max_new_tokens}
        if temperature > 0:
            options.update(temperature=temperature, top_p=top_p)
        with torch.inference_mode():
            output = self.model.generate(**inputs, **options)
        return self.tokenizer.decode(output[0], skip_special_tokens=True).strip()
