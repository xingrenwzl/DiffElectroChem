"""Benchmark 01: Multi-Condition High-Pressure Corrosion Inversion (IR-Corrected + TRF Baseline).

Peer-review hardening upgrades:
  - Realistic uncompensated solution resistance R_s = 1.2e-3 ohm*m^2 (12 ohm*cm^2) and
    realistic potentiodynamic window E in [-0.96, -0.56] V keeping |i| <= 300 A/m^2 (30 mA/cm^2).
  - Fair apples-to-apples comparison including industry-standard `SciPy TRF least_squares`.
  - Publication-grade 2-panel figure with external zero-occlusion legends.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from diffelec.inverse import (
    fisher_identifiability,
    solve_inverse_gradient,
    solve_inverse_least_squares,
    solve_inverse_scipy,
)
from diffelec.physics import CorrosionBVModel
from diffelec.utils import ParamSpec, set_seed

OUT_DIR = Path(__file__).resolve().parents[1] / "outputs"


def main() -> None:
    set_seed(42)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    # Realistic 3.5% NaCl uncompensated solution resistance R_s = 1.2e-3 ohm*m^2 (12 ohm*cm^2)
    model = CorrosionBVModel(R_s_ohm_m2=1.2e-3)

    P_cond = torch.tensor([0.1, 15.0, 30.0, 0.1, 15.0, 30.0], dtype=torch.float64)
    bio_cond = torch.tensor([0.0, 0.0, 0.0, 1.0, 1.0, 1.0], dtype=torch.float64)
    # Realistic potentiodynamic window around E_corr (-0.96 to -0.56 V -> max current ~25 mA/cm^2)
    E_grid = torch.linspace(-0.96, -0.56, 25, dtype=torch.float64)

    truth = {
        "i0_Fe": 2.5e-2,
        "beta_a": 0.095,
        "beta_c": 0.180,
        "i0_O2": 1.2e-5,
        "bio_k": 8.0,
        "bio_dE": -0.045,
        "k_Pa": 0.025,
    }
    truth_t = {k: torch.tensor(v, dtype=torch.float64) for k, v in truth.items()}

    with torch.no_grad():
        y_pol_clean = model.polarization_log10_abs_i(
            E_grid.unsqueeze(0), P_cond.unsqueeze(-1), bio_cond.unsqueeze(-1), truth_t
        )
        m_clean = model.mixed_potential_and_lpr(P_cond, bio_cond, truth_t)
        max_j_mA_cm2 = float(10.0 ** y_pol_clean.max().item()) * 0.1
        y_pol_obs = y_pol_clean + 0.03 * torch.randn_like(y_pol_clean)
        y_ocp_obs = m_clean["E_corr_V"] + 0.006 * torch.randn_like(m_clean["E_corr_V"])
        y_rp_obs = torch.log10(m_clean["Rp_specific_ohm_m2"]) + 0.02 * torch.randn_like(
            m_clean["Rp_specific_ohm_m2"]
        )

    specs = [
        ParamSpec("i0_Fe", 1e-4, 1.0, log_scale=True, unit="A/m^2"),
        ParamSpec("beta_a", 0.04, 0.18, log_scale=False, unit="V/dec"),
        ParamSpec("beta_c", 0.09, 0.30, log_scale=False, unit="V/dec"),
        ParamSpec("i0_O2", 1e-7, 1e-3, log_scale=True, unit="A/m^2"),
        ParamSpec("bio_k", 0.1, 30.0, log_scale=True, unit="-"),
        ParamSpec("bio_dE", -0.12, -0.002, log_scale=False, unit="V"),
        ParamSpec("k_Pa", 1e-4, 0.15, log_scale=True, unit="1/MPa"),
    ]

    def whitened_res(p: dict[str, torch.Tensor]) -> torch.Tensor:
        pol = model.polarization_log10_abs_i(
            E_grid.unsqueeze(0), P_cond.unsqueeze(-1), bio_cond.unsqueeze(-1), p
        )
        m = model.mixed_potential_and_lpr(P_cond, bio_cond, p)
        return torch.cat([
            (pol - y_pol_obs).reshape(-1) / 0.03,
            (m["E_corr_V"] - y_ocp_obs).reshape(-1) / 0.006,
            (torch.log10(m["Rp_specific_ohm_m2"]) - y_rp_obs).reshape(-1) / 0.02,
        ])

    def loss_fn(p: dict[str, torch.Tensor]) -> torch.Tensor:
        pol = model.polarization_log10_abs_i(
            E_grid.unsqueeze(0), P_cond.unsqueeze(-1), bio_cond.unsqueeze(-1), p
        )
        m = model.mixed_potential_and_lpr(P_cond, bio_cond, p)
        l_pol = torch.mean((pol - y_pol_obs) ** 2) / (0.03**2)
        l_ocp = torch.mean((m["E_corr_V"] - y_ocp_obs) ** 2) / (0.006**2)
        l_rp = torch.mean((torch.log10(m["Rp_specific_ohm_m2"]) - y_rp_obs) ** 2) / (0.02**2)
        return (l_pol + l_ocp + l_rp) / 3.0

    res_pt = solve_inverse_gradient(loss_fn, specs, n_restarts=4, adam_steps=160, lbfgs_steps=40, seed=42)
    res_trf = solve_inverse_least_squares(whitened_res, loss_fn, specs, n_restarts=4, max_nfev=120, seed=42)
    res_nm = solve_inverse_scipy(loss_fn, specs, method="Nelder-Mead", n_restarts=4, maxiter=500, seed=42)
    res_pw = solve_inverse_scipy(loss_fn, specs, method="Powell", n_restarts=4, maxiter=150, seed=42)

    ident_keys = ("i0_Fe", "beta_a", "k_Pa")

    def ident_rel_err(est: dict[str, float]) -> float:
        return float(np.mean([abs(est[k] - truth[k]) / abs(truth[k]) for k in ident_keys]) * 100.0)

    print(f"\n=== Benchmark 01: IR-Corrected Corrosion Inversion (max |i| = {max_j_mA_cm2:.1f} mA/cm^2) ===")
    print(f"{'Solver':<28} | {'Final Loss':>10} | {'Ident. Err (%)':>14} | {'Evals':>7} | {'Time (s)':>8}")
    print("-" * 78)
    for r in (res_pt, res_trf, res_nm, res_pw):
        print(f"{r.method:<28} | {r.loss:>10.4f} | {ident_rel_err(r.params):>13.2f}% | {r.n_evals:>7d} | {r.elapsed_s:>8.2f}")

    fim_rep = fisher_identifiability(
        whitened_res,
        res_pt.params,
        log_param_names={"i0_Fe", "i0_O2", "bio_k", "k_Pa"},
        noise_sigma=1.0,
    )
    print(f"\nFisher Identifiability: rank_deficient={fim_rep.is_rank_deficient}, cond(FIM)={fim_rep.condition_number:.2e}")
    for k, v_true in truth.items():
        est = res_pt.params[k]
        err = abs(est - v_true) / abs(v_true) * 100.0
        crlb = fim_rep.relative_std_crlb[k] * 100.0
        flag = "IDENTIFIABLE" if crlb < 25.0 else "DEGENERATE/MASKED"
        print(f"  {k:<8s}: truth={v_true:>9.4g} | est={est:>9.4g} | err={err:>6.2f}% | CRLB={crlb:>9.2f}% [{flag}]")

    # Publication-grade 2-panel figure with ZERO-OCCLUSION external top legends
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 5.2), dpi=200)
    est_t = {k: torch.tensor(v, dtype=torch.float64) for k, v in res_pt.params.items()}
    with torch.no_grad():
        y_pred = model.polarization_log10_abs_i(
            E_grid.unsqueeze(0), P_cond.unsqueeze(-1), bio_cond.unsqueeze(-1), est_t
        ).numpy()
    y_obs_np = y_pol_obs.numpy()
    E_np = E_grid.numpy()

    colors = ["#1D4ED8", "#0F766E", "#6D28D9", "#DC2626", "#D97706", "#9F1239"]
    labels = ["0.1 MPa sterile", "15 MPa sterile", "30 MPa sterile", "0.1 MPa bio", "15 MPa bio", "30 MPa bio"]
    for idx in range(6):
        axes[0].scatter(y_obs_np[idx], E_np, s=16, alpha=0.65, color=colors[idx], zorder=3)
        axes[0].plot(y_pred[idx], E_np, lw=1.8, color=colors[idx], label=labels[idx], zorder=4)
    axes[0].set_xlabel(r"$\log_{10}|i|\ (\mathrm{A\,m^{-2}})$", fontsize=10)
    axes[0].set_ylabel("Applied Potential $E_{\\mathrm{app}}$ (V vs Ref)", fontsize=10)
    axes[0].set_title("(a) IR-Corrected Polarization Fit ($R_s = 12\\ \\Omega\\cdot\\mathrm{cm}^2$)", fontsize=10.5, pad=36)
    axes[0].legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=3, fontsize=7.8, frameon=True)
    axes[0].grid(alpha=0.25)

    solver_styles = [
        (res_pt, "#1D4ED8", "-"),
        (res_trf, "#0F766E", "-."),
        (res_nm, "#D97706", "--"),
        (res_pw, "#64748B", ":"),
    ]
    for r, col, ls in solver_styles:
        axes[1].semilogy(
            np.minimum.accumulate(r.history), lw=1.9, color=col, ls=ls, label=f"{r.method} ({r.loss:.2f})"
        )
    axes[1].set_xlabel("Evaluation Step (Best Restart)", fontsize=10)
    axes[1].set_ylabel("Normalized Chi-Squared Loss", fontsize=10)
    axes[1].set_title("(b) Convergence vs. SciPy TRF & Derivative-Free Baselines", fontsize=10.5, pad=36)
    axes[1].legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, fontsize=7.8, frameon=True)
    axes[1].grid(alpha=0.25)

    fig.tight_layout()
    out_png = OUT_DIR / "bench_01_corrosion_inversion.png"
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved figure -> {out_png}")


if __name__ == "__main__":
    main()
