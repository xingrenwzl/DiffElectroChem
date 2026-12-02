"""Benchmark 03: Multi-Seed OOD Deep-Sea Extrapolation (Strong Prior Misspecification).

Peer-review hardening upgrades:
  - Fixed P0-1 exact re-entrant capillary pinning (-cos(min(theta_Y + psi, pi))).
  - Strong unmodeled 3D/buckling/Cassie-Wenzel nonlinear deviations (`misspecified_strength=1.0`),
    explicitly reporting the untrained 0-data prior baseline so readers see the real residual gap!
  - Multi-seed evaluation (default 5 seeds, reporting mean +/- std).
  - Statistically proper noisy-vs-noisy predictive calibration + validation variance scaling.
  - External top/bottom legends with ZERO curve/bar occlusion.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from diffelec.physics import high_fidelity_reentrant_oracle, reentrant_prior_physics
from diffelec.surrogate import (
    DeepEnsemble,
    HeteroscedasticMLP,
    PhysicsInformedSurrogate,
    evaluate_calibration,
)
from diffelec.utils import get_device, set_seed

OUT_DIR = Path(__file__).resolve().parents[1] / "outputs"


def sample_domain(
    n: int,
    *,
    d_range: tuple[float, float],
    p_range: tuple[float, float],
    seed: int,
    device: torch.device,
) -> torch.Tensor:
    g = torch.Generator(device="cpu").manual_seed(seed)
    u = torch.rand((n, 7), generator=g, dtype=torch.float32)
    d = torch.pow(10.0, np.log10(d_range[0]) + u[:, 0] * (np.log10(d_range[1]) - np.log10(d_range[0])))
    psi = 20.0 + u[:, 1] * 85.0
    aspect = torch.pow(10.0, np.log10(0.5) + u[:, 2] * (np.log10(8.0) - np.log10(0.5)))
    h = d * aspect
    f = 0.08 + u[:, 3] * 0.45
    cap_t = d * (0.2 + u[:, 4] * 1.2)
    P = p_range[0] + u[:, 5] * (p_range[1] - p_range[0])
    theta_Y = 102.0 + u[:, 6] * 18.0
    return torch.stack([d, psi, h, f, cap_t, P, theta_Y], dim=-1).to(device)


def run_benchmark(
    n_train: int = 120,
    n_seeds: int = 5,
    epochs: int = 240,
    device_pref: str = "cpu",
) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = get_device(device_pref)

    model_names = [
        "Vanilla MLP Ensemble (M=5)",
        "Physics-Informed Net (M=1)",
        "Physics-Informed Ensemble (M=5)",
    ]
    agg: dict[str, dict[str, list]] = {
        m: {k: [] for k in ("id_pb", "ood_pb", "ood_sig", "ood_th", "ood_nll", "ood_cov95", "ood_ece", "id_epi", "ood_epi", "viol")}
        for m in model_names
    }
    prior_ood_pb, prior_ood_sig = [], []

    # Save seed-0 artifacts for diagnostic scatter / calibration / histogram figure
    vis_cache: dict = {}

    for s_idx in range(n_seeds):
        seed = 42 + 100 * s_idx
        set_seed(seed)

        x_tr = sample_domain(n_train, d_range=(0.05, 1.0), p_range=(0.1, 15.0), seed=seed, device=device)
        y_tr = high_fidelity_reentrant_oracle(x_tr, noise_std=0.02, misspecified_strength=1.0)
        x_val = sample_domain(40, d_range=(0.05, 1.0), p_range=(0.1, 15.0), seed=seed + 5, device=device)
        y_val = high_fidelity_reentrant_oracle(x_val, noise_std=0.02, misspecified_strength=1.0)

        x_id = sample_domain(300, d_range=(0.05, 1.0), p_range=(0.1, 15.0), seed=seed + 10, device=device)
        y_id_clean = high_fidelity_reentrant_oracle(x_id, noise_std=0.0, misspecified_strength=1.0)
        y_id_noisy = high_fidelity_reentrant_oracle(x_id, noise_std=0.02, misspecified_strength=1.0)

        x_ood = sample_domain(300, d_range=(0.01, 0.05), p_range=(20.0, 45.0), seed=seed + 20, device=device)
        y_ood_clean = high_fidelity_reentrant_oracle(x_ood, noise_std=0.0, misspecified_strength=1.0)
        y_ood_noisy = high_fidelity_reentrant_oracle(x_ood, noise_std=0.02, misspecified_strength=1.0)
        x_col = sample_domain(256, d_range=(0.01, 1.0), p_range=(0.1, 45.0), seed=seed + 30, device=device)

        with torch.no_grad():
            y_pr = reentrant_prior_physics(x_ood)
            prior_ood_pb.append(float((torch.abs(y_pr[:, 0] - y_ood_clean[:, 0]) / y_ood_clean[:, 0]).mean().item() * 100.0))
            prior_ood_sig.append(float((torch.abs(y_pr[:, 1] - y_ood_clean[:, 1]) / y_ood_clean[:, 1]).mean().item() * 100.0))

        models = {
            "Vanilla MLP Ensemble (M=5)": DeepEnsemble(lambda: HeteroscedasticMLP(hidden_dim=96, depth=3).to(device), n_members=5),
            "Physics-Informed Net (M=1)": DeepEnsemble(lambda: PhysicsInformedSurrogate(hidden_dim=96, depth=3).to(device), n_members=1),
            "Physics-Informed Ensemble (M=5)": DeepEnsemble(lambda: PhysicsInformedSurrogate(hidden_dim=96, depth=3).to(device), n_members=5),
        }

        for name, ens in models.items():
            ens.fit(x_tr, y_tr, x_colloc=x_col, epochs=epochs, lr=3e-3, lambda_phys=2.0, bootstrap=False, seed=seed)
            ens.calibrate_variance(x_val, y_val)
            rep_id = evaluate_calibration(ens, x_id, y_id_clean, y_test_noisy=y_id_noisy)
            rep_ood = evaluate_calibration(ens, x_ood, y_ood_clean, y_test_noisy=y_ood_noisy)

            agg[name]["id_pb"].append(rep_id.mape_pb_pct)
            agg[name]["ood_pb"].append(rep_ood.mape_pb_pct)
            agg[name]["ood_sig"].append(rep_ood.mape_sigma_pct)
            agg[name]["ood_th"].append(rep_ood.mae_theta_deg)
            agg[name]["ood_nll"].append(rep_ood.gaussian_nll)
            agg[name]["ood_cov95"].append(rep_ood.coverage_95 * 100.0)
            agg[name]["ood_ece"].append(rep_ood.ece)
            agg[name]["id_epi"].append(rep_id.mean_epistemic_std)
            agg[name]["ood_epi"].append(rep_ood.mean_epistemic_std)
            agg[name]["viol"].append(rep_ood.monotonicity_violation_rate * 100.0)

        if s_idx == 0:
            vis_cache = {
                "x_id": x_id,
                "x_ood": x_ood,
                "y_ood_clean": y_ood_clean,
                "y_ood_noisy": y_ood_noisy,
                "models": models,
            }

    print(f"\n=== Benchmark 03: Multi-Seed Deep-Sea OOD Extrapolation ({n_seeds} seeds, N_train={n_train}) ===")
    print(
        f"Untrained 0-Data Analytical Prior OOD MAPE: "
        f"P_b = {np.mean(prior_ood_pb):.2f} +/- {np.std(prior_ood_pb):.2f}%, "
        f"sigma = {np.mean(prior_ood_sig):.2f} +/- {np.std(prior_ood_sig):.2f}%\n"
    )
    hdr = f"{'Model':<32} | {'OOD P_b MAPE':>15} | {'OOD Sig MAPE':>15} | {'OOD NLL':>13} | {'Cov95%':>11} | {'ECE':>10} | {'OOD/ID Epi':>10}"
    print(hdr)
    print("-" * len(hdr))
    for name in model_names:
        a = agg[name]
        epi_ratio = np.mean(a["ood_epi"]) / max(np.mean(a["id_epi"]), 1e-8) if np.mean(a["id_epi"]) > 1e-8 else 0.0
        print(
            f"{name:<32} | {np.mean(a['ood_pb']):>6.2f}+/-{np.std(a['ood_pb']):<5.2f}% | "
            f"{np.mean(a['ood_sig']):>6.2f}+/-{np.std(a['ood_sig']):<5.2f}% | "
            f"{np.mean(a['ood_nll']):>6.2f}+/-{np.std(a['ood_nll']):<4.2f} | "
            f"{np.mean(a['ood_cov95']):>5.1f}+/-{np.std(a['ood_cov95']):<3.1f} | "
            f"{np.mean(a['ood_ece']):>4.2f}+/-{np.std(a['ood_ece']):<4.2f} | "
            f"{epi_ratio:>9.2f}x"
        )

    # 3-Panel Publication Figure with ZERO-OCCLUSION external top legends
    fig, axes = plt.subplots(1, 3, figsize=(15.4, 5.2), dpi=200)
    models0 = vis_cache["models"]
    x_ood0, y_ood0 = vis_cache["x_ood"], vis_cache["y_ood_clean"]
    y_ood_n0 = vis_cache["y_ood_noisy"]
    y_ood_np = y_ood0.cpu().numpy()

    mlp_ood = models0["Vanilla MLP Ensemble (M=5)"].predict_physical(x_ood0)["mu"].cpu().numpy()
    pi_ood_out = models0["Physics-Informed Ensemble (M=5)"].predict_physical(x_ood0)
    pi_ood = pi_ood_out["mu"].cpu().numpy()

    axes[0].scatter(y_ood_np[:, 0], mlp_ood[:, 0], s=14, alpha=0.45, color="#DC2626", label=f"Vanilla MLP ({np.mean(agg['Vanilla MLP Ensemble (M=5)']['ood_pb']):.1f}%)")
    axes[0].scatter(y_ood_np[:, 0], pi_ood[:, 0], s=14, alpha=0.65, color="#1D4ED8", label=f"PI-Ensemble ({np.mean(agg['Physics-Informed Ensemble (M=5)']['ood_pb']):.1f}%)")
    lo, hi = float(y_ood_np[:, 0].min()) * 0.8, float(y_ood_np[:, 0].max()) * 1.15
    axes[0].plot([lo, hi], [lo, hi], "k--", lw=1.3, label="Ideal $y=x$")
    axes[0].set_xscale("log")
    axes[0].set_yscale("log")
    axes[0].set_xlabel(r"True OOD $P_b$ (MPa)", fontsize=10)
    axes[0].set_ylabel(r"Predicted OOD $P_b$ (MPa)", fontsize=10)
    axes[0].set_title("(a) Deep-Sea OOD Extrapolation", fontsize=10.5, pad=36)
    axes[0].legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, fontsize=7.6, frameon=True)
    axes[0].grid(alpha=0.25)

    nominal = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95])
    z_crit = np.array([0.1257, 0.2533, 0.3853, 0.5244, 0.6745, 0.8416, 1.0364, 1.2816, 1.6449, 1.9600])
    u_true_n = HeteroscedasticMLP.encode_targets(y_ood_n0).cpu().numpy()

    axes[1].plot([0, 1], [0, 1], "k--", lw=1.2, label="Ideal Calibration")
    for name, col in [
        ("Vanilla MLP Ensemble (M=5)", "#DC2626"),
        ("Physics-Informed Net (M=1)", "#D97706"),
        ("Physics-Informed Ensemble (M=5)", "#1D4ED8"),
    ]:
        st = models0[name].predict_encoded_stats(x_ood0)
        z = np.abs(u_true_n - st["mu_u"].cpu().numpy()) / np.maximum(st["std_tot_u"].cpu().numpy(), 1e-6)
        emp = np.array([(z <= c).mean() for c in z_crit])
        short = name.replace("Physics-Informed", "PI").replace(" Ensemble", "-Ens")
        axes[1].plot(nominal, emp, marker="o", ms=4, lw=1.8, color=col, label=f"{short} (ECE {np.mean(agg[name]['ood_ece']):.2f})")
    axes[1].set_xlabel("Nominal Confidence Level", fontsize=10)
    axes[1].set_ylabel("Empirical OOD Coverage (Noisy Obs.)", fontsize=10)
    axes[1].set_title("(b) Predictive Calibration Curve", fontsize=10.5, pad=36)
    axes[1].legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, fontsize=7.4, frameon=True)
    axes[1].grid(alpha=0.25)

    pi_id_epi = models0["Physics-Informed Ensemble (M=5)"].predict_encoded_stats(vis_cache["x_id"])["std_epi_u"].mean(dim=-1).cpu().numpy()
    pi_ood_epi = pi_ood_out["std_epi_u"].mean(dim=-1).cpu().numpy()
    ratio = float(np.mean(agg["Physics-Informed Ensemble (M=5)"]["ood_epi"]) / max(np.mean(agg["Physics-Informed Ensemble (M=5)"]["id_epi"]), 1e-8))
    axes[2].hist(pi_id_epi, bins=22, alpha=0.65, color="#0F766E", density=True, label=f"ID Shallow ({pi_id_epi.mean():.4f})")
    axes[2].hist(pi_ood_epi, bins=22, alpha=0.60, color="#6D28D9", density=True, label=f"OOD Deep ({pi_ood_epi.mean():.4f})")
    axes[2].set_xlabel("Mean Epistemic Std (Encoded)", fontsize=10)
    axes[2].set_ylabel("Density", fontsize=10)
    axes[2].set_title(f"(c) Epistemic UQ Shift (OOD/ID = {ratio:.2f}x)", fontsize=10.5, pad=36)
    axes[2].legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, fontsize=7.8, frameon=True)
    axes[2].grid(alpha=0.25)

    fig.tight_layout()
    out_png = OUT_DIR / "bench_03_surrogate_ood.png"
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved figure -> {out_png}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-train", type=int, default=120)
    parser.add_argument("--n-seeds", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=240)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    run_benchmark(n_train=args.n_train, n_seeds=args.n_seeds, epochs=args.epochs, device_pref=args.device)
