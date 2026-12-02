"""Common utilities: device selection, deterministic seeding, and bounded parameter transforms."""
from __future__ import annotations

import math
import random
from dataclasses import dataclass

import numpy as np
import torch


def get_device(prefer: str = "auto") -> torch.device:
    """Select compute device (CUDA on Colab/Linux, MPS on Apple Silicon, or CPU)."""
    if prefer != "auto":
        return torch.device(prefer)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def set_seed(seed: int = 42) -> None:
    """Set deterministic seeds across Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@dataclass(frozen=True)
class ParamSpec:
    """Specification for a physical parameter with optional log-scale reparameterization."""

    name: str
    lo: float
    hi: float
    log_scale: bool = False
    unit: str = ""

    def to_physical(self, z: torch.Tensor) -> torch.Tensor:
        """Map unconstrained real tensor z -> physically bounded value in (lo, hi)."""
        s = torch.sigmoid(z)
        if self.log_scale:
            log_lo = math.log(self.lo)
            log_hi = math.log(self.hi)
            return torch.exp(log_lo + s * (log_hi - log_lo))
        return self.lo + s * (self.hi - self.lo)

    def to_unconstrained(self, x: float | torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
        """Inverse map from physical value x in (lo, hi) -> unconstrained logit z."""
        x_t = torch.as_tensor(x, dtype=torch.float64)
        if self.log_scale:
            u = (torch.log(x_t) - math.log(self.lo)) / (math.log(self.hi) - math.log(self.lo))
        else:
            u = (x_t - self.lo) / (self.hi - self.lo)
        u = torch.clamp(u, eps, 1.0 - eps)
        return torch.log(u / (1.0 - u))
