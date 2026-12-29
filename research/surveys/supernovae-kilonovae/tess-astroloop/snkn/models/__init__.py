"""Modern Looped Differential Transformer architectures for TESS transient discovery."""

from .blocks import (
    ContinuousRoPE1D,
    DifferentialAttention,
    InputInjectionAdapter,
    LoopTransformerBlock,
    OuroExitGate,
    RMSNorm,
    SpatialRoPE2D,
    SwiGLU,
)
from .loop_1d import AstroLoop1D, Loop1DOutput
from .loop_cube import AstroLoopCube, LoopCubeOutput

__all__ = [
    "RMSNorm",
    "SwiGLU",
    "ContinuousRoPE1D",
    "SpatialRoPE2D",
    "DifferentialAttention",
    "LoopTransformerBlock",
    "InputInjectionAdapter",
    "OuroExitGate",
    "AstroLoop1D",
    "Loop1DOutput",
    "AstroLoopCube",
    "LoopCubeOutput",
]
