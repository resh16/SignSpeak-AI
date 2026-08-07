"""
Local stub for Hugging Face Spaces ZeroGPU helpers.

On Hugging Face Spaces, `import spaces` provides `@spaces.GPU`, which
schedules work onto a temporary GPU. Locally we do not need that — we
just run the decorated function normally on whatever device PyTorch uses.

This file shadows the optional `spaces` pip package so the original
`app.py` can keep `import spaces` and `@spaces.GPU` unchanged.
"""


def GPU(fn=None, duration=60, **kwargs):
    """No-op decorator compatible with `@spaces.GPU` and `@spaces.GPU(...)`."""

    def decorator(f):
        return f

    # @spaces.GPU  (no parentheses) — Python passes the function as fn
    if callable(fn):
        return fn

    # @spaces.GPU() or @spaces.GPU(duration=120)
    return decorator
