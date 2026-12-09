from forge3d.dataset import EXAMPLES
from forge3d.pipeline import build_asset


if __name__ == '__main__':
    for name, program in EXAMPLES.items():
        result = build_asset(program)
        print(f'{name:14} {result.metrics["triangles"]:5} triangles | {result.metrics["glb_bytes"]:6} bytes | {result.glb}')
