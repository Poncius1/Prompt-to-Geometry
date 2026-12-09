# Pons3D Studio — Neural hybrid (checkpoint 04)

Local creative-support research prototype for text-conditioned 3D generation. This is an **incremental patch for checkpoint 03**, not a standalone distribution. Run it over the existing project. No pretrained weights are bundled.

## Quick start (existing Windows environment)

Close Gradio/training, extract the checkpoint outside the project and execute `Install-Patch.ps1` as explained in `INSTALL.txt`. From the existing project root:

```powershell
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-hybrid.txt
python -m pip check
python -m pytest -q
python app.py
```

Open the local URL printed by Gradio. No new fine-tuning required. The previously trained `artifacts/models/pons3d-t5-v3` is reused from CPU; the Shap-E backend and its tested CLIP compatibility fixes remain unchanged. The first Spanish prompt downloads Helsinki-NLP/opus-mt-es-en (~hundreds of MB) for local translation. English needs no translation. Choose the actual language in the UI. No paid API, no server upload. Model downloads require network access and sufficient storage.

## One workflow, two interchangeable neural renderers

1. T5 v3 predicts a semantic asset plan from the original user text. No lexical match, conflicting prediction, unsupported response or unavailable model never prevents free-form neural generation. A recognized, unambiguous category is appended as a hint; the original translated prompt and material adjectives remain intact. T5's procedural reference bounds provide an optional **estimated maximum dimension** (uniform scaling only). No claim that T5 generates geometry or can translate arbitrary text. Translation is a separate pretrained Marian model. The conditioning panel exposes the exact text and raw plan; an explicit override can replace the prepared English text. The category hint may be redundant or incorrect; it is an experimental contribution, not proof of improved fidelity.
2. Shap-E (default): text-conditioned latent diffusion, direct mesh extraction, optionally with vertex colors. If it fails, the app exposes the error, not a fabricated mesh. This backend ran on the user's RTX 2060 in v3; the new conditioning chain still needs testing.
3. Hunyuan3D-2mini (optional): an uploaded reference image or an image generated locally with SD-Turbo → background removal → image-conditioned flow-matching diffusion Transformer → mesh. This branch is **shape only**, not Hunyuan3D-Paint. Its image stage does not guarantee exact text alignment. It is not benchmarked on the user's GPU. It may improve shape quality but no comparative claim is made.
4. Postprocessing removes duplicate/degenerate faces, optionally filters small components (off by default), optionally simplifies via QEM and transfers nearest original vertex colors, optionally scales uniformly to user maximum dimension or T5 estimate, adjusts normals, grounds and exports GLB/OBJ and JSON metadata. It does not perform retopology, UV unwrapping, rigging, learned texture synthesis, or guarantee watertightness. Native neural coordinates are not physical meters. GLB output uses Y-up and OBJ uses Z-up as in v3; inspect orientation before engine import.

## Controls

Seed, diffusion steps, guidance, triangle budget (Original or 5K/10K/20K/40K), low-poly conditioning. Advanced: T5 on/off, temperature and top-p (sampling only), scale, fragment filter, renderer and reference image. Hunyuan octree resolution 128/256/380 controls native extraction sampling; triangle budget is postprocessing only. Higher steps/resolution/guidance are not guarantees of better quality. The manual English override persists until cleared. The app exposes errors, exact conditioning, and metadata. T5 temperature affects the semantic plan, not Shap-E diffusion.

## Optional Hunyuan3D-2mini installation

Do NOT modify the working Pons3D virtual environment. Follow the official [Hunyuan3D-2 setup](https://github.com/Tencent-Hunyuan/Hunyuan3D-2) and [mini model card](https://huggingface.co/tencent/Hunyuan3D-2mini) for shape generation. Create a separate Python environment (Python 3.10/3.11 recommended if required by upstream dependencies; install separately if absent), with compatible CUDA PyTorch/torchvision and the upstream requirements. Windows native wheels/dependencies may require troubleshooting; this optional integration is not validated on Windows. Do not compile texture rasterizers for this shape-only experiment. Example, from a separate directory, after installing a supported Python version:

```powershell
git clone https://github.com/Tencent-Hunyuan/Hunyuan3D-2.git
cd Hunyuan3D-2
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu118
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -c "import torch; from hy3dgen.shapegen import Hunyuan3DDiTFlowMatchingPipeline; print(torch.cuda.is_available())"
```

These are starting commands, not a tested Windows lockfile. If upstream versions conflict, keep the main environment intact and use upstream documentation. Record the upstream commit with `git rev-parse HEAD` when it works. Then in the **main project terminal** before launching Gradio (replace paths):

```powershell
$env:PONS3D_HUNYUAN_REPO = 'D:\Python_Projects\Hunyuan3D-2'
$env:PONS3D_HUNYUAN_PYTHON = 'D:\Python_Projects\Hunyuan3D-2\.venv\Scripts\python.exe'
python app.py
```

Select Hunyuan in Advanced settings, start with 16 steps, guidance 5, octree 128 or 256, and upload a single centered reference object with a simple background; this avoids downloading SD-Turbo first. Without an uploaded image, SD-Turbo is loaded on demand in the main venv (FP16; 512x512, 4 steps, guidance 0), then released before the isolated worker starts. Shap-E is released before switching. The upstream authors report around 6 GB VRAM for shape generation and 16 GB for shape plus texture; these are reported requirements, not measurements on the RTX 2060. CPU RAM and dependency constraints remain. Models use their own licenses: check Tencent Hunyuan community license and Stability AI license before redistribution or commercial use; do not bundle weights. No guarantee of better assets than Shap-E without measured comparisons.

## Evaluation and presentation

The provided `reports/v3/` contains the user's original CSV and nine plots. The v3 challenge has 14 supported and 4 unsupported prompts. V3 exact plan 100% vs Qwen 28.6% on supported challenge prompts; 86.7% on 181 supported synthetic test cases. These are plan metrics, not open-domain mesh quality. The shared-family signature metric uses six challenge prompts; never label it general fidelity. Preserve old `train.py`, `evaluate.py`, `report.py`, datasets and tests to reproduce earlier results. The old standalone three-backend comparison is archived as `python -m research.compare_neural_v3`.

New paired benchmark (same translated prompt, style, seed, diffusion settings; T5 hint enabled/disabled, no automatic scale):

```powershell
python benchmark_hybrid.py --limit 2 --steps 32 --budget 10000
python benchmark_hybrid.py --limit 6 --steps 32 --budget 10000
```

Outputs unique folders under `artifacts/hybrid_benchmarks/`: results.json, metrics.csv, visual_review.csv (blank human ratings), comparison.png. Warm-up is attempted; alternating order reduces systematic warm-cache bias. Compare only matched successful pairs for rigorous analysis; plots report successful means with sample counts. For unsupported objects the conditioning may be identical, so this is a negative control, not evidence of improved performance. Hunyuan timings include reference generation and worker startup, unlike cached Shap-E; report separately. No new results are fabricated. For human review, score fidelity and visual quality 1–5 and inspect all views. A separate ablation of mesh budgets and seeds can use Gradio. Report the measured benefit or absence of benefit honestly. Save original outputs to compare simplification.

## Files

- `app.py`: simplified Gradio workflow; no procedural generation mode or standalone Qwen UI.
- `forge3d/hybrid.py`: conditioning, model lifecycle, mesh processing, export.
- `forge3d/hunyuan_worker.py`: optional isolated image-to-shape worker.
- `benchmark_hybrid.py`: paired text-conditioning experiment.
- `tests/test_hybrid.py`: offline conditioning and mesh tests.
- Existing v1–v3 files remain for research reproduction and T5 semantic-plan validation.

## References

- FLAN-T5: https://huggingface.co/google/flan-t5-small
- Shap-E: https://arxiv.org/abs/2305.02463 ; https://huggingface.co/openai/shap-e
- Marian translation: https://huggingface.co/Helsinki-NLP/opus-mt-es-en
- Hunyuan3D 2.0: https://arxiv.org/abs/2501.12202 ; https://huggingface.co/tencent/Hunyuan3D-2mini
- SD-Turbo: https://huggingface.co/stabilityai/sd-turbo
- Quadric error metrics: Garland and Heckbert, Surface Simplification Using Quadric Error Metrics (SIGGRAPH 1997).
