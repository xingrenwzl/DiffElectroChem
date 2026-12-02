"""Comprehensive physics, gradcheck, and P0 regression tests for diffelec.physics & inverse."""
from __future__ import annotations

import torch

from diffelec.inverse import fisher_identifiability
from diffelec.physics import (
    BatteryEISModel,
    CorrosionBVModel,
    reentrant_prior_physics,
    solve_mixed_potential,
)


def test_implicit_mixed_potential_and_ir_drop_gradcheck():
    """Verify IFT gradients for both mixed potential (custom Eeq) and ohmic IR-corrected polarization."""
    P = torch.tensor([0.1, 15.0, 30.0], dtype=torch.float64)
    bio = torch.tensor([0.0, 1.0, 1.0], dtype=torch.float64)

    i0_Fe = torch.tensor(2.0e-2, dtype=torch.float64, requires_grad=True)
    beta_a = torch.tensor(0.09, dtype=torch.float64, requires_grad=True)
    beta_c = torch.tensor(0.18, dtype=torch.float64, requires_grad=True)
    i0_O2 = torch.tensor(1.5e-5, dtype=torch.float64, requires_grad=True)
    bio_k = torch.tensor(5.0, dtype=torch.float64, requires_grad=True)
    bio_dE = torch.tensor(-0.04, dtype=torch.float64, requires_grad=True)
    k_Pa = torch.tensor(0.02, dtype=torch.float64, requires_grad=True)

    def fn_mixed(a, b, c, d, e, f, g):
        return solve_mixed_potential(P, bio, a, b, c, d, e, f, g, Eeq_Fe=-0.65, Eeq_O2=0.40)

    assert torch.autograd.gradcheck(
        fn_mixed, (i0_Fe, beta_a, beta_c, i0_O2, bio_k, bio_dE, k_Pa), eps=1e-8, atol=1e-6, rtol=1e-4
    )

    # Also gradcheck implicit IR-corrected polarization curve
    model_ir = CorrosionBVModel(Eeq_Fe=-0.86, Eeq_O2=0.20, R_s_ohm_m2=1.5e-3)
    E_app = torch.tensor([-0.85, -0.72, -0.60], dtype=torch.float64)
    R_s = torch.tensor(1.5e-3, dtype=torch.float64, requires_grad=True)

    def fn_pol(a, b, c, d, rs):
        p = {"i0_Fe": a, "beta_a": b, "beta_c": c, "i0_O2": d, "R_s_ohm_m2": rs}
        return model_ir.polarization_log10_abs_i(E_app, P, torch.zeros_like(P), p)

    assert torch.autograd.gradcheck(
        fn_pol, (i0_Fe, beta_a, beta_c, i0_O2, R_s), eps=1e-8, atol=1e-6, rtol=1e-4
    )


def test_custom_reference_electrode_faraday_conservation():
    """Regression test for P0-2: arbitrary (Eeq_Fe, Eeq_O2) must maintain Faraday closure < 1e-10."""
    for Eeq_Fe, Eeq_O2 in [(-0.86, 0.20), (-0.65, 0.40), (-0.44, 0.81)]:
        model = CorrosionBVModel(Eeq_Fe=Eeq_Fe, Eeq_O2=Eeq_O2, R_s_ohm_m2=1e-3)
        P = torch.tensor([0.1, 15.0, 30.0], dtype=torch.float64)
        bio_s = torch.zeros_like(P)
        bio_b = torch.ones_like(P)
        params = {
            "i0_Fe": torch.tensor(2.0e-2, dtype=torch.float64),
            "beta_a": torch.tensor(0.085, dtype=torch.float64),
            "beta_c": torch.tensor(0.18, dtype=torch.float64),
            "i0_O2": torch.tensor(1.0e-5, dtype=torch.float64),
            "bio_k": torch.tensor(6.0, dtype=torch.float64),
            "bio_dE": torch.tensor(-0.04, dtype=torch.float64),
            "k_Pa": torch.tensor(0.02, dtype=torch.float64),
        }
        res_s = model.mixed_potential_and_lpr(P, bio_s, params)
        res_b = model.mixed_potential_and_lpr(P, bio_b, params)

        assert float(res_s["faraday_closure_err"].max()) < 1e-10
        assert float(res_b["faraday_closure_err"].max()) < 1e-10
        assert res_s["i_corr_A_m2"][2] > res_s["i_corr_A_m2"][0]
        assert res_s["Rp_specific_ohm_m2"][2] < res_s["Rp_specific_ohm_m2"][0]
        assert torch.all(res_b["E_corr_V"] < res_s["E_corr_V"])


def test_reentrant_capillary_pinning_physics():
    """Regression test for P0-1: re-entrant overhang psi=90 deg must beat vertical pillar psi=0 deg."""
    x_vert = torch.tensor([[0.05, 0.0, 0.10, 0.20, 0.03, 15.0, 110.0]], dtype=torch.float64)
    x_mid = torch.tensor([[0.05, 30.0, 0.10, 0.20, 0.03, 15.0, 110.0]], dtype=torch.float64)
    x_tcap = torch.tensor([[0.05, 90.0, 0.10, 0.20, 0.03, 15.0, 110.0]], dtype=torch.float64)
    x_hydrophilic_tcap = torch.tensor([[0.05, 90.0, 0.10, 0.20, 0.03, 15.0, 60.0]], dtype=torch.float64)

    pb_vert = float(reentrant_prior_physics(x_vert)[0, 0])
    pb_mid = float(reentrant_prior_physics(x_mid)[0, 0])
    pb_tcap = float(reentrant_prior_physics(x_tcap)[0, 0])
    pb_hydro = float(reentrant_prior_physics(x_hydrophilic_tcap)[0, 0])

    # Exact ratio at theta_Y=110: -cos(180) / -cos(110) = 1.0 / 0.3420 = 2.924x
    assert pb_vert < pb_mid < pb_tcap
    assert abs((pb_tcap / pb_vert) - (1.0 / 0.34202014)) < 1e-3
    # Doubly re-entrant / T-cap repels even hydrophilic liquid (theta_Y=60 deg)
    assert pb_hydro > 2.0


def test_battery_eis_spherical_vs_planar_and_gradcheck():
    """Regression test for P0-5: verify spherical (R_w/5) vs planar (R_w/3) DC limits and gradcheck."""
    freqs = torch.logspace(-2, 5, 16, dtype=torch.float64)
    names = ["R0", "R_sei", "Q_sei", "alpha_sei", "R_ct", "Q_dl", "alpha_dl", "R_w", "tau_w", "L_stray"]
    vals = [0.025, 0.015, 0.02, 0.85, 0.040, 0.15, 0.82, 0.060, 25.0, 2.0e-7]
    tensors = tuple(torch.tensor(v, dtype=torch.float64, requires_grad=True) for v in vals)

    m_sph = BatteryEISModel(geometry="spherical")
    m_pln = BatteryEISModel(geometry="planar")

    def fn_sph(*xs):
        zr, zi = m_sph.nyquist_components(freqs, dict(zip(names, xs)))
        return torch.cat([zr, zi])

    assert torch.autograd.gradcheck(fn_sph, tensors, eps=1e-7, atol=1e-6, rtol=1e-4)

    # Exact low-frequency DC real limit check with ideal capacitors (alpha=1) and tiny Q_dl
    with torch.no_grad():
        p_dc = {
            "R0": torch.tensor(0.025, dtype=torch.float64),
            "R_sei": torch.tensor(0.015, dtype=torch.float64),
            "Q_sei": torch.tensor(1e-6, dtype=torch.float64),
            "alpha_sei": torch.tensor(1.0, dtype=torch.float64),
            "R_ct": torch.tensor(0.040, dtype=torch.float64),
            "Q_dl": torch.tensor(1e-6, dtype=torch.float64),
            "alpha_dl": torch.tensor(1.0, dtype=torch.float64),
            "R_w": torch.tensor(0.060, dtype=torch.float64),
            "tau_w": torch.tensor(10.0, dtype=torch.float64),
        }
        f_dc = torch.tensor([1e-5], dtype=torch.float64)
        re_sph = float(m_sph(f_dc, p_dc).real.item())
        re_pln = float(m_pln(f_dc, p_dc).real.item())
        # R0 + R_sei + R_ct = 0.080; + R_w/5 = 0.092 (spherical) | + R_w/3 = 0.100 (planar)
        assert abs(re_sph - 0.092) < 1e-4
        assert abs(re_pln - 0.100) < 1e-4


def test_fisher_identifiability_detects_single_pressure_degeneracy():
    """FIM must flag rank deficiency for single-pressure data and recover conditioning with 3 pressures."""
    model = CorrosionBVModel()
    E_grid = torch.linspace(-0.90, -0.55, 15, dtype=torch.float64)
    truth = {"i0_Fe": 2.5e-2, "beta_a": 0.09, "beta_c": 0.18, "i0_O2": 1.2e-5, "k_Pa": 0.025}

    def make_res_fn(pressures: list[float]):
        P = torch.tensor(pressures, dtype=torch.float64).unsqueeze(-1)
        bio = torch.zeros_like(P)

        def res_fn(p_dict):
            pol = model.polarization_log10_abs_i(E_grid.unsqueeze(0), P, bio, p_dict)
            ocp = model.mixed_potential_and_lpr(P.squeeze(-1), bio.squeeze(-1), p_dict)["E_corr_V"]
            return torch.cat([pol.reshape(-1), ocp * 20.0])

        return res_fn

    rep_1p = fisher_identifiability(
        make_res_fn([15.0]), truth, log_param_names={"i0_Fe", "i0_O2", "k_Pa"}, noise_sigma=0.03
    )
    rep_3p = fisher_identifiability(
        make_res_fn([0.1, 15.0, 30.0]), truth, log_param_names={"i0_Fe", "i0_O2", "k_Pa"}, noise_sigma=0.03
    )
    assert rep_1p.is_rank_deficient
    assert rep_3p.condition_number < rep_1p.condition_number * 1e-3
    assert rep_3p.relative_std_crlb["k_Pa"] < rep_1p.relative_std_crlb["k_Pa"] * 0.05
