"""Differentiable electrochemistry physics kernels (Corrosion & Battery)."""

from .battery_eis import BatteryEISModel, BatteryEISParams
from .corrosion_bv import CorrosionBVModel, CorrosionParams, solve_mixed_potential
from .reentrant_mech import (
    FEATURE_NAMES,
    TARGET_NAMES,
    high_fidelity_reentrant_oracle,
    reentrant_prior_physics,
)

__all__ = [
    "FEATURE_NAMES",
    "TARGET_NAMES",
    "BatteryEISModel",
    "BatteryEISParams",
    "CorrosionBVModel",
    "CorrosionParams",
    "high_fidelity_reentrant_oracle",
    "reentrant_prior_physics",
    "solve_mixed_potential",
]
