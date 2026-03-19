"""Install Q8-Kernels bypassing CUDA version check."""
import sys
import torch.utils.cpp_extension
torch.utils.cpp_extension._check_cuda_version = lambda *a, **k: None
sys.argv = ['setup.py', 'install']
exec(compile(open('setup.py').read(), 'setup.py', 'exec'), {'__file__': 'setup.py', '__name__': '__main__'})
