# Pons3D Studio

Local creative text-to-3D prototype for game asset exploration. Two independent demonstrations: neural mesh generation with pretrained Shap-E and historical fine-tuned FLAN-T5 models that produce procedural geometry instructions.

## Quick start (Windows / NVIDIA CUDA)

Requires Python 3.12, Git, a compatible NVIDIA driver, internet for the initial model download, and sufficient disk space. Tested previously on an RTX 2060 12 GB; other hardware is not guaranteed. Enable Windows Developer Mode if the Hugging Face cache reports symlink permission errors.

```powershell
 git clone https://github.com/YOUR_USERNAME/Pons3D.git
 cd Pons3D
 powershell -NoProfile -ExecutionPolicy Bypass -File .\setup.ps1 -Install
 .\.venv\Scripts\Activate.ps1
 python app.py
```

Replace `YOUR_USERNAME` with the repository owner's GitHub username. If you already have the source and a working `.venv`, simply activate it and run `python app.py`. Open the local URL printed by Gradio (normally http://127.0.0.1:7860). No paid API or account is required for the public model downloads. Shap-E uses the CLIP compatibility loader and model CPU offload. Use only trusted official weights.

## Neural tab

English text is passed directly to Shap-E; Spanish text is translated locally using MarianMT. CLIP conditions the pretrained latent diffusion model, which decodes an implicit representation into a colored mesh. Pons3D retains the original mesh and performs optional triangle-budget QEM simplification and normal correction. The original Shap-E weights are not fine-tuned.

The default configuration is seed 42, 32 steps, guidance 8 and a 10,000 triangle budget. Adjust these under **Ajustes**. Results show inference time and triangle counts after completion. Original/optimized switching does not rerun diffusion.

The viewport centers and scales a separate preview and optionally adds a floor grid. Orbit with drag, zoom with the wheel, and pan with the right mouse button. Use the orientation selector to correct the preview if an object is tilted. These changes do not alter the exported assets or metrics. Download the clean GLB/OBJ and metadata from **Exportar archivos**, not from the viewport (whose file may include grid geometry). The grid is not a physical scale reference.

## Research tab

Three historical fine-tuned FLAN-T5 checkpoints are supported. v1/v2 predict a geometry DSL; v3 predicts a structured plan. A procedural compiler builds the mesh; this is not neural mesh diffusion. The trained weights are not shipped in Git. Restore them locally using these exact directories:

```
artifacts/models/forge3d-t5/
artifacts/models/forge3d-t5-v2/
artifacts/models/pons3d-t5-v3/
```

Each must include its configuration, weights and tokenizer. Run `python check_recovery.py` to inspect availability. Without the weights, the Neural tab still works; the Research tab reports the missing checkpoint. Training and evaluation scripts and synthetic datasets are included for reproducibility. Review script options (`--help`) before training, and never overwrite saved checkpoints without backups.

## Experiments

```powershell
python -m pytest -q
python neural_experiments.py --steps 32 --budget 10000
python final_report.py
```

Outputs are local in `artifacts/`. Historical plots, evaluation tables and selected screenshots are stored in `reports/`. Historical exact-match metrics measure DSL/plan prediction, not neural mesh visual quality. Visual quality ratings must be manually evaluated. No guarantee of watertight geometry, physical dimensions or production-ready topology.

## Project map

- `app.py`: presentation UI and historical model demonstration.
- `forge3d/backends.py`: pretrained Shap-E loader and inference.
- `forge3d/neural.py`: translation, generation and mesh processing.
- `forge3d/preview.py`: display-only framing, grid and orientation.
- `data/`, `train*.py`, `evaluate*.py`: synthetic datasets and historical training/evaluation.
- `research/`, `reports/`: historical experiments and evidence.

## Models and attribution

- Shap-E: https://huggingface.co/openai/shap-e
- FLAN-T5 Small: https://huggingface.co/google/flan-t5-small
- MarianMT: https://huggingface.co/Helsinki-NLP/opus-mt-es-en

Third-party models and dependencies retain their respective licenses. Review those terms and the rights to screenshots/data before publishing or redistributing weights. No project-wide license is selected here; the repository owner should choose one if desired.
