"""Import-only stand-in for `triton.language` (see ../__init__.py): every attribute is an inert placeholder, enough
for annotations like `x: tl.constexpr` and dtype tables like `{torch.float32: tl.float32}` at import time."""


class _Placeholder:
    def __init__(self, name):
        self._name = name

    def __repr__(self):
        return f"triton.language.{self._name} (CPU stand-in)"

    def __getattr__(self, attr):
        if attr.startswith("__"):
            raise AttributeError(attr)
        return _Placeholder(f"{self._name}.{attr}")

    def __call__(self, *args, **kwargs):
        raise RuntimeError(f"triton.language.{self._name} can't run on CPU (stand-in)")


def __getattr__(name):
    if name.startswith("__"):
        raise AttributeError(name)
    value = _Placeholder(name)
    globals()[name] = value
    return value
