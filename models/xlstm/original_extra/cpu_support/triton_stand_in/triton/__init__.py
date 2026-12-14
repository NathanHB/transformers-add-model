"""Import-only stand-in for `triton` on CPU (triton isn't installed in /opt/original/venv: CPU-only torch).

mlstm_kernels imports its Triton kernels at module level (`mlstm_kernels.torch.chunkwise/recurrent/parallel`
registries, `mlstm_kernels.torch.utils`) even when only its native PyTorch backends are selected. This package only
lets those modules import: decorators keep the decorated function, `Config` records its arguments, and every
`triton.language` attribute is an inert placeholder. Launching a Triton kernel raises. The xLSTM-large forward on CPU
uses mlstm_kernels' native backends (chunkwise--native_autograd, native_sequence__native, native step), which are
plain PyTorch and never touch this package: see run_original.py.
"""

import math

__version__ = "3.3.0"


class _NotAvailable(RuntimeError):
    pass


class _Kernel:
    """What `@triton.jit` / `@triton.autotune` return: the function, not launchable."""

    def __init__(self, fn):
        self.fn = fn
        self.__name__ = getattr(fn, "__name__", "kernel")
        self.__doc__ = getattr(fn, "__doc__", None)

    def __getitem__(self, grid):
        raise _NotAvailable(f"Triton kernel {self.__name__} can't run on CPU: use mlstm_kernels' native backends")

    def __call__(self, *args, **kwargs):
        raise _NotAvailable(f"Triton kernel {self.__name__} can't run on CPU: use mlstm_kernels' native backends")


def jit(fn=None, **kwargs):
    if fn is None:
        return lambda f: _Kernel(f)
    return _Kernel(fn)


def autotune(configs=None, key=None, **kwargs):
    return lambda f: f if isinstance(f, _Kernel) else _Kernel(f)


def heuristics(values=None, **kwargs):
    return lambda f: f if isinstance(f, _Kernel) else _Kernel(f)


class Config:
    def __init__(self, kwargs=None, num_warps=4, num_stages=2, num_ctas=1, **extra):
        self.kwargs = dict(kwargs or {})
        self.num_warps, self.num_stages, self.num_ctas = num_warps, num_stages, num_ctas
        self.__dict__.update(extra)


def cdiv(x, y):
    return (x + y - 1) // y


def next_power_of_2(n):
    return 1 if n <= 1 else 2 ** math.ceil(math.log2(n))


from . import language  # noqa: E402,F401
