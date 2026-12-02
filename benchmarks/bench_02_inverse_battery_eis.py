"""Benchmark 02: Li-Ion Battery EIS 10-Parameter Spherical-Warburg + Stray-L Inversion.

Peer-review hardening upgrades:
  - Uses exact Song & Bazant (J. Electrochem. Soc. 2013) spherical solid-phase diffusion
    impedance (DC limit R_w/5) plus realistic high-frequency stray inductance L_stray.
  - Compares PyTorch Complex Autograd (Adam + L-BFGS) directly against industry-standard
    `SciPy TRF least_squares` (used by `impedance.py`), Nelder-Mead, and Powell.
  - External zero-occlusion legends & Nyquist residual inset-free clean 2-panel layout.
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
from diffelec.physics import BatteryEISModel
from diffelec.utils import ParamSpec, set_seed

OUT_DIR = Path(__file__).resolve().parents[1] / "outputs"


def main() -> None:
    set_seed(42)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    model = BatteryEISModel(geometry="spherical")

    freqs = torch.logspace(-2, 5, 60, dtype=torch.float64)
    truth = {
        "R0": 0.028,
        "R_sei": 0.018,
        "Q_sei": 0.015,
        "alpha_sei": 0.86,
        "R_ct": 0.045,
        "Q_dl": 0.180,
        "alpha_dl": 0.82,
        "R_w": 0.065,
        "tau_w": 22.0,
        "L_stray": 1.5e-7,
    }
    truth_t = {k: torch.tensor(v, dtype=torch.float64) for k, v in truth.items()}

    with torch.no_grad():
        z_re_clean, z_im_clean = model.nyquist_components(freqs, truth_t)
        z_mag = torch.sqrt(z_re_clean**2 + z_im_clean**2)
        sigma = 0.015 * z_mag
        z_re_obs = z_re_clean + sigma * torch.randn_like(z_re_clean)
        z_im_obs = z_im_clean + sigma * torch.randn_like(z_im_clean)

    specs = [
        ParamSpec("R0", 0.005, 0.20, log_scale=True, unit="Ohm"),
        ParamSpec("R_sei", 0.002, 0.20, log_scale=True, unit="Ohm"),
        ParamSpec("Q_sei", 1e-4, 0.20, log_scale=True, unit="F*s^(a-1)"),
        ParamSpec("alpha_sei", 0.55, 0.99, log_scale=False, unit="-"),
        ParamSpec("R_ct", 0.005, 0.30, log_scale=True, unit="Ohm"),
        ParamSpec("Q_dl", 5e-3, 2.0, log_scale=True, unit="F*s^(a-1)"),
        ParamSpec("alpha_dl", 0.55, 0.99, log_scale=False, unit="-"),
        ParamSpec("R_w", 0.005, 0.50, log_scale=True, unit="Ohm"),
        ParamSpec("tau_w", 1.0, 200.0, log_scale=True, unit="s"),
        ParamSpec("L_stray", 1e-8, 2e-6, log_scale=True, unit="H"),
    ]

    def whitened_res(p: dict[str, torch.Tensor]) -> torch.Tensor:
        zr, zi = model.nyquist_components(freqs, p)
        return torch.cat([(zr - z_re_obs) / sigma, (zi - z_im_obs) / sigma])

    def loss_fn(p: dict[str, torch.Tensor]) -> torch.Tensor:
        zr, zi = model.nyquist_components(freqs, p)
        return 0.5 * (torch.mean(((zr - z_re_obs) / sigma) ** 2) + torch.mean(((zi - z_im_obs) / sigma) ** 2))

    res_pt = solve_inverse_gradient(loss_fn, specs, n_restarts=5, adam_steps=220, lbfgs_steps=60, lr=0.07, seed=42)
    res_trf = solve_inverse_least_squares(whitened_res, loss_fn, specs, n_restarts=5, max_nfev=150, seed=42)
    res_nm = solve_inverse_scipy(loss_fn, specs, method="Nelder-Mead", n_restarts=5, maxiter=700, seed=42)
    res_pw = solve_inverse_scipy(loss_fn, specs, method="Powell", n_restarts=5, maxiter=200, seed=42)

    def mean_rel_err(est: dict[str, float]) -> float:
        return float(np.mean([abs(est[k] - v) / abs(v) for k, v in truth.items()]) * 100.0)

    print("\n=== Benchmark 02: Li-Ion Battery Spherical-Warburg EIS 10-Parameter Inversion ===")
    print(f"{'Solver':<28} | {'Final Loss':>10} | {'Mean Rel Err (%)':>16} | {'Evals':>7} | {'Time (s)':>8}")
    print("-" * 80)
    for r in (res_pt, res_trf, res_nm, res_pw):
        print(f"{r.method:<28} | {r.loss:>10.4f} | {mean_rel_err(r.params):>15.2f}% | {r.n_evals:>7d} | {r.elapsed_s:>8.2f}")

    fim_rep = fisher_identifiability(
        whitened_res,
        res_pt.params,
        log_param_names={"R0", "R_sei", "Q_sei", "R_ct", "Q_dl", "R_w", "tau_w", "L_stray"},
        noise_sigma=1.0,
    )
    print(f"\nFisher Identifiability (Spherical EIS, 10 params): cond(FIM) = {fim_rep.condition_number:.1f}")
    for k, v_true in truth.items():
        est = res_pt.params[k]
        err = abs(est - v_true) / abs(v_true) * 100.0
        crlb = fim_rep.relative_std_crlb[k] * 100.0
        print(f"  {k:<10s}: truth={v_true:>8.4g} | est={est:>8.4g} | err={err:>5.2f}% | CRLB_1sig={crlb:>5.2f}%")

    # Publication-grade 2-panel figure with external top legends (zero occlusion)
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 5.2), dpi=200)
    est_t = {k: torch.tensor(v, dtype=torch.float64) for k, v in res_pt.params.items()}
    with torch.no_grad():
        zr_fit, zi_fit = model.nyquist_components(freqs, est_t)

    axes[0].axhline(0.0, color="#94A3B8", lw=0.9, ls=":")
    axes[0].scatter(z_re_obs.numpy() * 1e3, z_im_obs.numpy() * 1e3, s=20, color="#0F172A", alpha=0.65, label="Noisy EIS (1.5% rel)")
    axes[0].plot(z_re_clean.numpy() * 1e3, z_im_clean.numpy() * 1e3, ls="--", lw=1.6, color="#64748B", label="Ground Truth")
    axes[0].plot(zr_fit.numpy() * 1e3, zi_fit.numpy() * 1e3, lw=2.2, color="#1D4ED8", label="PyTorch Complex Autograd")
    axes[0].set_xlabel(r"$Z'(\omega)\ (\mathrm{m}\Omega)$", fontsize=10)
    axes[0].set_ylabel(r"$-Z''(\omega)\ (\mathrm{m}\Omega)$", fontsize=10)
    axes[0].set_title("(a) Spherical-Warburg + Stray-$L$ Nyquist Fit", fontsize=10.5, pad=36)
    axes[0].legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, fontsize=8.0, frameon=True)
    axes[0].grid(alpha=0.25)

    for r, col, ls in [
        (res_pt, "#1D4ED8", "-"),
        (res_trf, "#0F766E", "-."),
        (res_nm, "#D97706", "--"),
        (res_pw, "#64748B", ":"),
    ]:
        axes[1].semilogy(
            np.minimum.accumulate(r.history), lw=1.9, color=col, ls=ls, label=f"{r.method} ({r.loss:.2f})"
        )
    axes[1].set_xlabel("Evaluation Step (Best Restart)", fontsize=10)
    axes[1].set_ylabel("Weighted Chi-Squared Loss", fontsize=10)
    axes[1].set_title("(b) 10-Parameter Complex EIS Convergence", fontsize=10.5, pad=36)
    axes[1].legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, fontsize=7.8, frameon=True)
    axes[1].grid(alpha=0.25)

    fig.tight_layout()
    out_png = OUT_DIR / "bench_02_battery_eis_inversion.png"
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved figure -> {out_png}")


if __name__ == "__main__":
    main()
