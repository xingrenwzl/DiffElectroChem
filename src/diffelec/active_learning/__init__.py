"""Uncertainty-guided Active Learning loop and pluggable multiphysics Oracles."""

from .loop import ActiveLearningHistory, ActiveLearningStep, run_active_learning
from .oracles import (
    BaseOracle,
    BatteryElectrochemOracle,
    ComsolMPhOracle,
    CorrosionMultiphysicsOracle,
    PyBaMMBatteryOracle,
)

__all__ = [
    "ActiveLearningHistory",
    "ActiveLearningStep",
    "BaseOracle",
    "BatteryElectrochemOracle",
    "ComsolMPhOracle",
    "CorrosionMultiphysicsOracle",
    "PyBaMMBatteryOracle",
    "run_active_learning",
]
