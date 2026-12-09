"""Run in the isolated official Hunyuan3D-2 environment, not the Pons3D venv."""
import argparse
import sys


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--repo', required=True)
    parser.add_argument('--image', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--steps', type=int, default=32)
    parser.add_argument('--guidance', type=float, default=5)
    parser.add_argument('--octree', type=int, default=256)
    args = parser.parse_args()
    sys.path.insert(0, args.repo)
    import torch
    from PIL import Image
    from hy3dgen.rembg import BackgroundRemover
    from hy3dgen.shapegen import Hunyuan3DDiTFlowMatchingPipeline

    image = Image.open(args.image).convert('RGBA')
    if image.getchannel('A').getextrema() == (255, 255):
        remover = BackgroundRemover()
        image = remover(image.convert('RGB'))
        del remover
        torch.cuda.empty_cache()
    pipe = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained(
        'tencent/Hunyuan3D-2mini', subfolder='hunyuan3d-dit-v2-mini', use_safetensors=True,
        variant='fp16', device='cuda')
    mesh = pipe(image=image, num_inference_steps=args.steps, guidance_scale=args.guidance,
                octree_resolution=args.octree, num_chunks=8000, generator=torch.manual_seed(args.seed), output_type='trimesh')[0]
    mesh.export(args.output)


if __name__ == '__main__':
    main()
