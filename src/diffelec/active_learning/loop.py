"""Domain-agnostic Uncertainty-Guided Active Learning loop for COMSOL / PyBaMM Oracles.

Supports pluggable feasibility & objective callbacks so the exact same loop works for:
  - Corrosion coating design (maximize P_b subject to theta* >= 150 deg, sigma <= sy/2)
  - Battery electrode design (maximize discharge capacity subject to overpotential limit)
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import torch
from torch import nn

from diffelec.active_learning.oracles import BaseOracle
from diffelec.surrogate import DeepEnsemble, evaluate_calibration


@dataclass
class ActiveLearningStep:
    """Metrics logged after each Active Learning acquisition round."""

    round_idx: int
    n_labeled: int
    ood_mape_pb_pct: float
    ood_mape_sigma_pct: float
    ood_nll: float
    best_feasible_objective: float
    n_feasible_discovered: int


@dataclass
class ActiveLearningHistory:
    """Complete trajectory of an Active Learning experiment."""

    strategy: str
    model_label: str
    steps: list[ActiveLearningStep] = field(default_factory=list)


def _normal_cdf(z: torch.Tensor) -> torch.Tensor:
    return 0.5 * (1.0 + torch.erf(z / 1.4142135623730951))


def default_corrosion_feasibility(y_phys: torch.Tensor) -> torch.Tensor:
    """Default re-entrant feasibility: theta* >= 150 deg and sigma_vM <= 117.5 MPa."""
    return (y_phys[..., 2] >= 150.0) & (y_phys[..., 1] <= 117.5)


def default_corrosion_feas_prob(pred: dict[str, torch.Tensor]) -> torch.Tensor:
    """Smooth probability of satisfying both re-entrant engineering constraints."""
    mu_phys = pred["mu"]
    std_tot = torch.clamp(pred["std_tot"], min=1e-4)
    p_theta = _normal_cdf((mu_phys[:, 2] - 150.0) / std_tot[:, 2])
    p_sigma = _normal_cdf((117.5 - mu_phys[:, 1]) / std_tot[:, 1])
    return torch.clamp(p_theta * p_sigma, min=1e-3)


@torch.no_grad()
def _score_acquisition(
    ensemble: DeepEnsemble,
    x_pool: torch.Tensor,
    strategy: str,
    *,
    beta: float = 2.0,
    feas_prob_fn: Callable[[dict[str, torch.Tensor]], torch.Tensor],
    rng: torch.Generator,
) -> torch.Tensor:
    n_pool = x_pool.shape[0]
    if strategy == "random":
        return torch.rand(n_pool, generator=rng).to(x_pool.device)

    out = ensemble.predict_physical(x_pool)
    std_epi_u = out["std_epi_u"]

    if strategy == "max_variance":
        return torch.norm(std_epi_u, dim=-1)

    if strategy == "physics_guided_ucb":
        p_feas = feas_prob_fn(out)
        ucb_obj = out["mu_u"][:, 0] + beta * std_epi_u[:, 0]
        ucb_pos = ucb_obj - ucb_obj.min() + 0.1
        return p_feas * ucb_pos

    raise ValueError(f"Unknown acquisition strategy: {strategy!r}")


def run_active_learning(
    *,
    oracle: BaseOracle,
    model_factory: Callable[[], nn.Module],
    n_members: int,
    x_init: torch.Tensor,
    y_init: torch.Tensor,
    x_pool: torch.Tensor,
    x_ood_test: torch.Tensor,
    y_ood_test: torch.Tensor,
    y_ood_test_noisy: torch.Tensor | None = None,
    x_colloc: torch.Tensor | None = None,
    strategy: str = "max_variance",
    model_label: str = "Physics-Informed Ensemble",
    feasibility_fn: Callable[[torch.Tensor], torch.Tensor] = default_corrosion_feasibility,
    feas_prob_fn: Callable[[dict[str, torch.Tensor]], torch.Tensor] = default_corrosion_feas_prob,
    objective_col: int = 0,
    n_rounds: int = 8,
    batch_size: int = 8,
    epochs_per_round: int = 160,
    lr: float = 3e-3,
    lambda_phys: float = 2.0,
    seed: int = 42,
) -> ActiveLearningHistory:
    """Execute a closed-loop pool-based Active Learning run with domain-agnostic callbacks."""
    rng = torch.Generator(device="cpu").manual_seed(seed)
    x_obs = x_init.clone()
    y_obs = y_init.clone()
    avail = torch.ones(x_pool.shape[0], dtype=torch.bool, device=x_pool.device)

    history = ActiveLearningHistory(strategy=strategy, model_label=model_label)

    for r in range(n_rounds + 1):
        ens = DeepEnsemble(model_factory, n_members=n_members)
        ens.fit(
            x_obs,
            y_obs,
            x_colloc=x_colloc,
            epochs=epochs_per_round,
            batch_size=128,
            lr=lr,
            lambda_phys=lambda_phys,
            bootstrap=False,
            seed=seed + 17 * r,
        )

        cal = evaluate_calibration(ens, x_ood_test, y_ood_test, y_test_noisy=y_ood_test_noisy)
        feas_mask = feasibility_fn(y_obs)
        n_feas = int(feas_mask.sum().item())
        best_obj = float(y_obs[feas_mask, objective_col].max().item()) if n_feas > 0 else 0.0

        history.steps.append(
            ActiveLearningStep(
                round_idx=r,
                n_labeled=int(x_obs.shape[0]),
                ood_mape_pb_pct=cal.mape_pb_pct,
                ood_mape_sigma_pct=cal.mape_sigma_pct,
                ood_nll=cal.gaussian_nll,
                best_feasible_objective=best_obj,
                n_feasible_discovered=n_feas,
            )
        )

        if r == n_rounds:
            break

        avail_idx = torch.nonzero(avail, as_tuple=False).squeeze(-1)
        if avail_idx.numel() == 0:
            break
        k = min(batch_size, int(avail_idx.numel()))
        scores = _score_acquisition(
            ens,
            x_pool[avail_idx],
            strategy=strategy,
            feas_prob_fn=feas_prob_fn,
            rng=rng,
        )

        chosen_local = torch.topk(scores, k=min(k * 3, int(avail_idx.numel()))).indices
        if strategy == "random" or k == 1:
            pick_local = chosen_local[:k]
        else:
            cand_x = x_pool[avail_idx[chosen_local]]
            cand_x_norm = (cand_x - cand_x.mean(0, keepdim=True)) / (cand_x.std(0, keepdim=True) + 1e-6)
            picked = [0]
            while len(picked) < k and len(picked) < cand_x.shape[0]:
                sel = cand_x_norm[picked]
                dists = torch.cdist(cand_x_norm, sel).min(dim=-1).values
                dists[picked] = -1.0
                acq_norm = scores[chosen_local] / (scores[chosen_local].max() + 1e-8)
                div_norm = dists / (dists.max() + 1e-8)
                combo = 0.65 * acq_norm + 0.35 * div_norm
                combo[picked] = -1e9
                picked.append(int(torch.argmax(combo).item()))
            pick_local = chosen_local[torch.tensor(picked, device=x_pool.device)]

        selected_pool_idx = avail_idx[pick_local]
        avail[selected_pool_idx] = False

        x_new = x_pool[selected_pool_idx]
        y_new = oracle.query(x_new)
        x_obs = torch.cat([x_obs, x_new], dim=0)
        y_obs = torch.cat([y_obs, y_new], dim=0)

    return history
