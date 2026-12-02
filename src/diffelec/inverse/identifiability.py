"""Autograd Fisher Information Matrix & Cramér-Rao identifiability diagnostics.

Given a differentiable residual vector r(theta) in R^M (scaled by measurement std sigma),
the Gauss-Newton Fisher Information Matrix is:
    FIM = J^T J,    where J = dr / d(theta_scaled)
Its eigenvalues & condition number directly reveal which electrochemical parameters
are practically identifiable vs. collinear/degenerate (e.g., i0_Fe vs. i0_O2 without OCP,
or k_Pa at a single hydrostatic pressure).
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import torch


@dataclass
class IdentifiabilityReport:
    """Quantitative identifiability diagnostics via the Fisher Information Matrix."""

    param_names: list[str]
    condition_number: float
    min_eigenvalue: float
    max_eigenvalue: float
    is_rank_deficient: bool
    relative_std_crlb: dict[str, float]   # 1-sigma Cramér-Rao relative uncertainty
    correlation_matrix: np.ndarray
    degenerate_pairs: list[tuple[str, str, float]]


def fisher_identifiability(
    residual_fn: Callable[[dict[str, torch.Tensor]], torch.Tensor],
    params: dict[str, float],
    *,
    log_param_names: set[str] | None = None,
    noise_sigma: float = 1.0,
) -> IdentifiabilityReport:
    """Compute FIM, condition number, CRLB relative uncertainties, and collinear parameter pairs.

    Parameters
    ----------
    residual_fn:
        Maps `params` dict -> 1D residual tensor `y_pred(theta) - y_obs` (or `y_pred(theta)`).
    params:
        Parameter point estimate around which local identifiability is evaluated.
    log_param_names:
        Parameters parameterized in log-space (so sensitivity is d(r)/d(ln theta) = relative std).
    noise_sigma:
        Observation noise std (used if `residual_fn` is not already whitened by 1/sigma).
    """
    names = list(params.keys())
    log_set = log_param_names or set()

    # Build normalized coordinate u so du=1 corresponds to 100% relative change for positive/log params
    u0_list = []
    scales = []
    for k in names:
        val = float(params[k])
        if k in log_set:
            u0_list.append(float(np.log(max(abs(val), 1e-30))))
            scales.append(1.0)
        else:
            sc = max(abs(val), 1e-2)
            u0_list.append(val / sc)
            scales.append(sc)

    u0 = torch.tensor(u0_list, dtype=torch.float64, requires_grad=True)

    def vec_residual(u: torch.Tensor) -> torch.Tensor:
        p_dict = {}
        for i, k in enumerate(names):
            if k in log_set:
                p_dict[k] = torch.exp(u[i])
            else:
                p_dict[k] = u[i] * scales[i]
        return residual_fn(p_dict).reshape(-1) / noise_sigma

    J = torch.autograd.functional.jacobian(vec_residual, u0).detach().cpu().numpy()
    fim = J.T @ J
    eigvals = np.linalg.eigvalsh(fim)
    min_eig = float(max(eigvals[0], 0.0))
    max_eig = float(max(eigvals[-1], 0.0))
    cond = float(max_eig / max(min_eig, 1e-18))

    # Detect exact or near rank deficiency before inverting FIM
    is_rank_deficient = min_eig <= 1e-10 * max(max_eig, 1e-18)
    # Small ridge damping preserves huge uncertainty along near-null directions instead of pinv zeroing them
    fim_reg = fim + 1e-12 * max(max_eig, 1.0) * np.eye(len(names))
    cov = np.linalg.inv(fim_reg)
    stds = np.sqrt(np.maximum(np.diag(cov), 0.0))

    rel_std: dict[str, float] = {}
    for i, k in enumerate(names):
        rel_std[k] = float(stds[i])

    denom = np.outer(stds, stds) + 1e-18
    corr = np.clip(cov / denom, -1.0, 1.0)
    np.fill_diagonal(corr, 1.0)

    degenerate_pairs: list[tuple[str, str, float]] = []
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            if abs(corr[i, j]) >= 0.90:
                degenerate_pairs.append((names[i], names[j], float(corr[i, j])))

    return IdentifiabilityReport(
        param_names=names,
        condition_number=cond,
        min_eigenvalue=min_eig,
        max_eigenvalue=max_eig,
        is_rank_deficient=is_rank_deficient,
        relative_std_crlb=rel_std,
        correlation_matrix=corr,
        degenerate_pairs=degenerate_pairs,
    )
