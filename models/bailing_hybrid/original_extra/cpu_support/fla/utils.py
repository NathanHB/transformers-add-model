"""`fla.utils.tensor_cache`, as in fla-core 0.5.2: caches the most recent call (same argument objects -> same result)."""

import functools
from typing import Any, Callable


def tensor_cache(fn: Callable) -> Callable:
    last_args, last_kwargs, last_result = None, None, None

    @functools.wraps(fn)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        nonlocal last_args, last_kwargs, last_result
        if last_args is not None and last_kwargs is not None:
            if len(args) == len(last_args) and len(kwargs) == len(last_kwargs):
                if all(a is b for a, b in zip(args, last_args)) and \
                        all(k in last_kwargs and v is last_kwargs[k] for k, v in kwargs.items()):
                    return last_result
        result = fn(*args, **kwargs)
        last_args, last_kwargs, last_result = args, kwargs, result
        return result

    return wrapper


def compute_dtype(x):
    """The kernels compute in float32. The CPU stand-in does too, except that float64 inputs stay float64 (the Triton
    kernels don't take float64; this only exists so a whole model can be compared in strict float64)."""
    import torch

    return torch.float64 if x.dtype == torch.float64 else torch.float32
