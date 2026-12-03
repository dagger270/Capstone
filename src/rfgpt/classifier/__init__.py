"""Fast-path RF classifier: 1D-ResNet on IQ frames.

Submodules are imported lazily so that the inference stub, the MCP tools, and the
preprocessing can run without PyTorch installed. Import the model explicitly with
`from rfgpt.classifier.model import build_model` when you need training/inference
with torch.
"""

__all__ = ["ResNet1D", "build_model"]


def __getattr__(name):  # PEP 562 lazy attribute access
    if name in ("ResNet1D", "build_model"):
        from . import model

        return getattr(model, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
