"""Build script that bypasses CUDA version check (nvcc 13.0 vs PyTorch cu128)."""
import sys
import torch.utils.cpp_extension
torch.utils.cpp_extension._check_cuda_version = lambda *a, **k: None

# Now run the real setup
sys.argv = ['setup.py', 'build_ext', '--inplace']
exec(compile(open('setup.py').read(), 'setup.py', 'exec'))
