"""Unit tests for pluggable Oracles (including real PyBaMM & COMSOL bridge) and Active Learning."""
from __future__ import annotations

from pathlib import Path

import pytest
import torch

from diffelec.active_learning import (
    BatteryElectrochemOracle,
    ComsolMPhOracle,
    CorrosionMultiphysicsOracle,
    PyBaMMBatteryOracle,
    run_active_learning,
)
from diffelec.physics import high_fidelity_reentrant_oracle
from diffelec.surrogate import PhysicsInformedSurrogate


def _sample_x(n: int, d_lo: float, d_hi: float, p_lo: float, p_hi: float, seed: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    u = torch.rand((n, 7), generator=g, dtype=torch.float32)
    d = torch.pow(
        10.0,
        torch.log10(torch.tensor(d_lo))
        + u[:, 0] * (torch.log10(torch.tensor(d_hi)) - torch.log10(torch.tensor(d_lo))),
    )
    psi = 45.0 + u[:, 1] * 60.0
    h = d * (1.0 + u[:, 2] * 4.0)
    f = 0.10 + u[:, 3] * 0.40
    cap_t = d * (0.3 + u[:, 4] * 1.0)
    P = p_lo + u[:, 5] * (p_hi - p_lo)
    theta_Y = 105.0 + u[:, 6] * 15.0
    return torch.stack([d, psi, h, f, cap_t, P, theta_Y], dim=-1)


def test_battery_and_corrosion_oracles_budget_and_shapes():
    """Verify Corrosion and Battery oracles return finite physical outputs and track budget."""
    c_oracle = CorrosionMultiphysicsOracle(noise_std=0.0)
    x_c = _sample_x(8, 0.02, 0.5, 1.0, 30.0, seed=1)
    y_c = c_oracle.query(x_c)
    assert y_c.shape == (8, 3)
    assert torch.isfinite(y_c).all()
    assert c_oracle.total_queries == 8

    b_oracle = BatteryElectrochemOracle(noise_std=0.0)
    x_b = torch.tensor(
        [[15.0, 40.0, 20.0, 0.82, 25.0], [15.0, 40.0, 20.0, 0.82, 0.0]],
        dtype=torch.float64,
    )
    y_b = b_oracle.query(x_b)
    assert y_b.shape == (2, 3)
    assert torch.isfinite(y_b).all()
    assert y_b[1, 1] > y_b[0, 1]


def test_real_pybamm_spm_and_dfn_oracles():
    """Verify real independent PyBaMM SPM & DFN PDE solvers return physical discharge capacities."""
    pytest.importorskip("pybamm")
    spm = PyBaMMBatteryOracle(model_name="SPM", parameter_set="Chen2020")
    dfn = PyBaMMBatteryOracle(model_name="DFN", parameter_set="Chen2020")

    # [c_rate, temp_C, pos_thickness_um, pos_porosity]
    x = torch.tensor([[1.0, 25.0, 75.6, 0.335], [3.0, 25.0, 75.6, 0.335]], dtype=torch.float32)
    y_spm = spm.query(x)
    y_dfn = dfn.query(x)

    assert y_spm.shape == (2, 3) and y_dfn.shape == (2, 3)
    assert torch.isfinite(y_spm).all() and torch.isfinite(y_dfn).all()
    # Physical truth: 3C discharge delivers less usable capacity & lower mean voltage than 1C in DFN
    assert y_dfn[1, 0] < y_dfn[0, 0]
    assert y_dfn[1, 1] < y_dfn[0, 1]
    # Non-zero structural gap between SPM and DFN at 3C (real cross-fidelity physics, zero inverse crime!)
    assert abs(float(y_dfn[1, 0] - y_spm[1, 0])) > 0.05


def test_comsol_mph_oracle_contract_against_real_bridge():
    """Regression test for P0-4: verify ComsolMPhOracle matches actual comsol_bridge.py methods."""
    local_bridge = Path(
        "/Volumes/2TB/Zhengli Wu/.zcode/workspace/80012fb5-3544-43e8-878a-2f9efe3d66d9/mic-workflow/comsol_bridge.py"
    )
    if not local_bridge.exists():
        pytest.skip("Local mic-workflow bridge not present on CI runner")
    oracle = ComsolMPhOracle(local_bridge, require_real_comsol=False)
    x = _sample_x(4, 0.02, 0.2, 10.0, 30.0, seed=5)
    y = oracle.query(x)
    assert y.shape == (4, 3)
    assert torch.isfinite(y).all()
    assert oracle.total_queries == 4


def test_active_learning_loop_runs_and_improves_discovery():
    """Physics-guided UCB active learning must track exact query budget and discover feasible designs."""
    x_init = _sample_x(16, 0.06, 0.8, 0.1, 15.0, seed=3)
    y_init = high_fidelity_reentrant_oracle(x_init, noise_std=0.01)
    x_pool = _sample_x(200, 0.01, 0.8, 0.1, 40.0, seed=4)
    x_ood = _sample_x(60, 0.01, 0.05, 20.0, 40.0, seed=5)
    y_ood = high_fidelity_reentrant_oracle(x_ood, noise_std=0.0)

    oracle = CorrosionMultiphysicsOracle(noise_std=0.01)
    hist = run_active_learning(
        oracle=oracle,
        model_factory=lambda: PhysicsInformedSurrogate(hidden_dim=32, depth=2),
        n_members=3,
        x_init=x_init,
        y_init=y_init,
        x_pool=x_pool,
        x_ood_test=x_ood,
        y_ood_test=y_ood,
        x_colloc=x_pool[:64],
        strategy="physics_guided_ucb",
        n_rounds=3,
        batch_size=6,
        epochs_per_round=60,
        seed=9,
    )

    assert len(hist.steps) == 4
    assert oracle.total_queries == 18
    assert hist.steps[0].n_labeled == 16
    assert hist.steps[-1].n_labeled == 34
    assert hist.steps[-1].best_feasible_objective >= hist.steps[0].best_feasible_objective
    assert hist.steps[-1].ood_mape_pb_pct < 12.0
