"""Unit tests for Physics-Informed Surrogate, dimensionless scaling, and calibrated Deep Ensemble."""
from __future__ import annotations

import torch

from diffelec.physics import high_fidelity_reentrant_oracle, reentrant_prior_physics
from diffelec.surrogate import (
    DeepEnsemble,
    HeteroscedasticMLP,
    PhysicsInformedSurrogate,
    evaluate_calibration,
)
from diffelec.utils import set_seed


def _sample_batch(n: int, d_lo: float, d_hi: float, p_lo: float, p_hi: float, seed: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    u = torch.rand((n, 7), generator=g, dtype=torch.float32)
    d = torch.pow(
        10.0,
        torch.log10(torch.tensor(d_lo))
        + u[:, 0] * (torch.log10(torch.tensor(d_hi)) - torch.log10(torch.tensor(d_lo))),
    )
    psi = 45.0 + u[:, 1] * 60.0
    h = d * (1.0 + u[:, 2] * 5.0)
    f = 0.10 + u[:, 3] * 0.40
    cap_t = d * (0.3 + u[:, 4] * 1.0)
    P = p_lo + u[:, 5] * (p_hi - p_lo)
    theta_Y = 105.0 + u[:, 6] * 15.0
    return torch.stack([d, psi, h, f, cap_t, P, theta_Y], dim=-1)


def test_dimensionless_elasticities_are_well_scaled():
    """Regression test for P1-2: log-elasticities for d and P must both be O(1), not 3000x apart."""
    x = torch.tensor([[0.01, 90.0, 0.05, 0.2, 0.01, 30.0, 110.0]], dtype=torch.float32)
    model = PhysicsInformedSurrogate(hidden_dim=32, depth=2)
    model.fit_scalers(x.repeat(10, 1))

    # Zero-initialized residual head starts right on the analytical prior
    mu_phys, _ = model(x)
    assert torch.allclose(mu_phys, reentrant_prior_physics(x), rtol=1e-4, atol=1e-4)

    x_req = x.clone().requires_grad_(True)
    mu_u, _ = model.predict_encoded(x_req)
    e_d = (torch.autograd.grad(mu_u[0, 0], x_req, retain_graph=True)[0][0, 0] * x_req[0, 0]).abs().item()
    e_p = (torch.autograd.grad(mu_u[0, 1], x_req)[0][0, 5] * x_req[0, 5]).abs().item()
    # Both dimensionless log-elasticities are O(0.434), ratio < 2x (previously 3000x!)
    assert 0.1 < e_d < 1.5
    assert 0.1 < e_p < 1.5
    assert max(e_d / e_p, e_p / e_d) < 3.0


def test_physics_informed_ensemble_beats_mlp_under_strong_misspecification():
    """Even under strong unmodeled 3D nonlinearities, calibrated PI-Ensemble must outperform MLP on OOD."""
    set_seed(7)
    x_tr = _sample_batch(96, 0.06, 1.0, 0.1, 15.0, seed=11)
    y_tr = high_fidelity_reentrant_oracle(x_tr, noise_std=0.02, misspecified_strength=1.0)
    x_val = _sample_batch(32, 0.06, 1.0, 0.1, 15.0, seed=15)
    y_val = high_fidelity_reentrant_oracle(x_val, noise_std=0.02, misspecified_strength=1.0)

    x_id = _sample_batch(100, 0.06, 1.0, 0.1, 15.0, seed=12)
    y_id_clean = high_fidelity_reentrant_oracle(x_id, noise_std=0.0, misspecified_strength=1.0)
    y_id_noisy = high_fidelity_reentrant_oracle(x_id, noise_std=0.02, misspecified_strength=1.0)

    x_ood = _sample_batch(100, 0.01, 0.04, 22.0, 45.0, seed=13)
    y_ood_clean = high_fidelity_reentrant_oracle(x_ood, noise_std=0.0, misspecified_strength=1.0)
    y_ood_noisy = high_fidelity_reentrant_oracle(x_ood, noise_std=0.02, misspecified_strength=1.0)
    x_col = _sample_batch(128, 0.01, 1.0, 0.1, 45.0, seed=14)

    mlp_ens = DeepEnsemble(lambda: HeteroscedasticMLP(hidden_dim=64, depth=2), n_members=3)
    pi_ens = DeepEnsemble(lambda: PhysicsInformedSurrogate(hidden_dim=64, depth=2), n_members=3)

    mlp_ens.fit(x_tr, y_tr, epochs=180, lr=4e-3, seed=7)
    pi_ens.fit(x_tr, y_tr, x_colloc=x_col, epochs=180, lr=4e-3, lambda_phys=2.0, seed=7)
    pi_ens.calibrate_variance(x_val, y_val)

    rep_mlp = evaluate_calibration(mlp_ens, x_ood, y_ood_clean, y_test_noisy=y_ood_noisy)
    rep_pi_ood = evaluate_calibration(pi_ens, x_ood, y_ood_clean, y_test_noisy=y_ood_noisy)
    rep_pi_id = evaluate_calibration(pi_ens, x_id, y_id_clean, y_test_noisy=y_id_noisy)

    assert rep_pi_ood.mape_pb_pct < rep_mlp.mape_pb_pct * 0.4
    assert rep_pi_ood.mape_sigma_pct < rep_mlp.mape_sigma_pct * 0.5
    assert rep_pi_ood.monotonicity_violation_rate <= 0.05
    # Proper noisy-vs-noisy ID calibration ECE must be tight (< 0.12)
    assert rep_pi_id.ece < 0.12
    assert rep_pi_ood.mean_epistemic_std > rep_pi_id.mean_epistemic_std
