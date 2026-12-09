import torch

if not torch.cuda.is_available():
    raise SystemExit('CUDA unavailable. Check NVIDIA driver and PyTorch CUDA installation.')
print('PyTorch:', torch.__version__)
print('GPU:', torch.cuda.get_device_name(0))
print('VRAM GiB:', round(torch.cuda.get_device_properties(0).total_memory / 1024**3, 2))
print('CUDA tensor:', torch.ones(1, device='cuda'))
