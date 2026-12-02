"""Benchmark 04: 5-Seed Active Learning Budget Efficiency with Shaded Error Bands.

Peer-review hardening upgrades:
  - Runs 5 independent random seeds (`mean +/- 1 std` shaded confidence bands).
  - Uses corrected P0-1 re-entrant physics + strong nonlinear misspecification (`misspecified_strength=1.0`).
  - Shared external bottom legend across both panels -> guaranteed ZERO curve occlusion.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from diffelec.active_learning import CorrosionMultiphysicsOracle, run_active_learning
from diffelec.physics import high_fidelity_reentrant_oracle
from diffelec.surrogate import HeteroscedasticMLP, PhysicsInformedSurrogate
from diffelec.utils import get_device, set_seed

OUT_DIR = Path(__file__).resolve().parents[1] / "outputs"


def _sample_space(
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
    n_init: int = 20,
    n_rounds: int = 8,
    batch_size: int = 8,
    n_seeds: int = 5,
    epochs: int = 140,
    device_pref: str = "cpu",
) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = get_device(device_pref)

    configs = [
        ("Random + Vanilla MLP (M=5)", lambda: HeteroscedasticMLP(hidden_dim=64, depth=3).to(device), "random", "#DC2626", "--"),
        ("Random + PI-Ensemble (M=5)", lambda: PhysicsInformedSurrogate(hidden_dim=64, depth=3).to(device), "random", "#D97706", "-."),
        ("Max-Variance AL + PI-Ens (M=5)", lambda: PhysicsInformedSurrogate(hidden_dim=64, depth=3).to(device), "max_variance", "#0F766E", "-"),
        ("Physics-Guided UCB AL + PI-Ens (M=5)", lambda: PhysicsInformedSurrogate(hidden_dim=64, depth=3).to(device), "physics_guided_ucb", "#1D4ED8", "-"),
    ]

    # Store [n_seeds, n_rounds + 1] arrays per pipeline
    err_pb_all: dict[str, list[list[float]]] = {c[0]: [] for c in configs}
    best_pb_all: dict[str, list[list[float]]] = {c[0]: [] for c in configs}
    feas_cnt_final: dict[str, list[int]] = {c[0]: [] for c in configs}
    ceilings: list[float] = []
    xs_budget: list[int] = []

    for s_idx in range(n_seeds):
        seed = 42 + 100 * s_idx
        set_seed(seed)

        x_init = _sample_space(n_init, d_range=(0.05, 1.0), p_range=(0.1, 15.0), seed=seed, device=device)
        y_init = high_fidelity_reentrant_oracle(x_init, noise_std=0.015, misspecified_strength=1.0)
        x_pool = _sample_space(1200, d_range=(0.01, 1.0), p_range=(0.1, 45.0), seed=seed + 100, device=device)
        x_ood = _sample_space(300, d_range=(0.01, 0.05), p_range=(20.0, 45.0), seed=seed + 200, device=device)
        y_ood = high_fidelity_reentrant_oracle(x_ood, noise_std=0.0, misspecified_strength=1.0)
        y_ood_noisy = high_fidelity_reentrant_oracle(x_ood, noise_std=0.015, misspecified_strength=1.0)
        x_col = _sample_space(200, d_range=(0.01, 1.0), p_range=(0.1, 45.0), seed=seed + 300, device=device)

        with torch.no_grad():
            y_pool_true = high_fidelity_reentrant_oracle(x_pool, noise_std=0.0, misspecified_strength=1.0)
            pool_feas = (y_pool_true[:, 2] >= 150.0) & (y_pool_true[:, 1] <= 117.5)
            ceilings.append(float(y_pool_true[pool_feas, 0].max().item()))

        for label, factory, strat, _, _ in configs:
            oracle = CorrosionMultiphysicsOracle(noise_std=0.015, misspecified_strength=1.0)
            hist = run_active_learning(
                oracle=oracle,
                model_factory=factory,
                n_members=5,
                x_init=x_init,
                y_init=y_init,
                x_pool=x_pool,
                x_ood_test=x_ood,
                y_ood_test=y_ood,
                y_ood_test_noisy=y_ood_noisy,
                x_colloc=x_col,
                strategy=strat,
                model_label=label,
                n_rounds=n_rounds,
                batch_size=batch_size,
                epochs_per_round=epochs,
                seed=seed,
            )
            xs_budget = [st.n_labeled for st in hist.steps]
            err_pb_all[label].append([st.ood_mape_pb_pct for st in hist.steps])
            best_pb_all[label].append([st.best_feasible_objective for st in hist.steps])
            feas_cnt_final[label].append(hist.steps[-1].n_feasible_discovered)

    mean_ceil = float(np.mean(ceilings))
    print(f"\n=== Benchmark 04: {n_seeds}-Seed Active Learning (20 -> {xs_budget[-1]} Queries, Mean Ceiling = {mean_ceil:.2f} MPa) ===")
    hdr = f"{'Pipeline':<38} | {'Final OOD P_b MAPE':>18} | {'Best Feasible P_b':>18} | {'Feas Found':>13}"
    print(hdr)
    print("-" * len(hdr))
    for label, _, _, _, _ in configs:
        e_fin = np.array(err_pb_all[label])[:, -1]
        b_fin = np.array(best_pb_all[label])[:, -1]
        f_fin = np.array(feas_cnt_final[label])
        print(
            f"{label:<38} | {e_fin.mean():>7.2f} +/- {e_fin.std():<5.2f}% | "
            f"{b_fin.mean():>6.2f} +/- {b_fin.std():<4.2f} MPa | "
            f"{f_fin.mean():>5.1f} +/- {f_fin.std():<4.1f}"
        )

    # 2-Panel Publication Learning Curves with shaded +/- 1 std bands & ZERO-OCCLUSION shared legend
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 5.2), dpi=200)
    xs_arr = np.array(xs_budget)

    for label, _, _, col, ls in configs:
        e_mat = np.array(err_pb_all[label])
        b_mat = np.array(best_pb_all[label])
        e_mu, e_sd = e_mat.mean(axis=0), e_mat.std(axis=0)
        b_mu, b_sd = b_mat.mean(axis=0), b_mat.std(axis=0)

        axes[0].plot(xs_arr, e_mu, marker="o", ms=4.5, lw=2.0, color=col, ls=ls, label=label)
        axes[0].fill_between(xs_arr, np.maximum(e_mu - e_sd, 0.2), e_mu + e_sd, color=col, alpha=0.14)

        axes[1].plot(xs_arr, b_mu, marker="s", ms=4.5, lw=2.0, color=col, ls=ls)
        axes[1].fill_between(xs_arr, np.maximum(b_mu - b_sd, 0.0), b_mu + b_sd, color=col, alpha=0.14)

    axes[0].set_yscale("log")
    axes[0].set_xlabel("Cumulative High-Fidelity Oracle Queries", fontsize=10)
    axes[0].set_ylabel(r"Deep-Sea OOD $P_b$ MAPE (%)", fontsize=10)
    axes[0].set_title(f"(a) Surrogate OOD Error ({n_seeds}-Seed Mean ± 1 SD)", fontsize=10.5)
    axes[0].grid(alpha=0.25)

    ceil_line = axes[1].axhline(mean_ceil, color="#0F172A", ls=":", lw=1.6, label=f"Pool Feasible Ceiling ({mean_ceil:.1f} MPa)")
    axes[1].set_ylim(0.0, mean_ceil * 1.15)
    axes[1].set_xlabel("Cumulative High-Fidelity Oracle Queries", fontsize=10)
    axes[1].set_ylabel(r"Best Discovered Feasible $P_b$ (MPa)", fontsize=10)
    axes[1].set_title(r"(b) Feasible Design Discovery ($\theta^*\geq 150^\circ,\ \sigma\leq \sigma_y/2$)", fontsize=10.5)
    axes[1].grid(alpha=0.25)

    # Single shared legend strictly below both axes — impossible to occlude ANY curve!
    handles, labels_leg = axes[0].get_legend_handles_labels()
    handles.append(ceil_line)
    labels_leg.append(f"Pool Optimal Ceiling ({mean_ceil:.1f} MPa)")
    fig.legend(
        handles,
        labels_leg,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.01),
        ncol=3,
        fontsize=8.5,
        frameon=True,
    )
    fig.tight_layout()
    out_png = OUT_DIR / "bench_04_active_learning.png"
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved figure -> {out_png}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-init", type=int, default=20)
    parser.add_argument("--n-rounds", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--n-seeds", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=140)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    run_benchmark(
        n_init=args.n_init,
        n_rounds=args.n_rounds,
        batch_size=args.batch_size,
        n_seeds=args.n_seeds,
        epochs=args.epochs,
        device_pref=args.device,
    )
