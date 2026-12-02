"""Gradient-based (PyTorch Adam + L-BFGS) vs. SciPy (TRF / Nelder-Mead / Powell) inverse solvers.

All solvers operate through the exact same `ParamSpec` bounded / log-scale
reparameterization for strictly fair apples-to-apples comparisons.
"""
from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
import scipy.optimize as sp_opt
import torch

from diffelec.utils import ParamSpec, set_seed


@dataclass
class InversionResult:
    """Standardized output of an electrochemical inverse solver."""

    method: str
    params: dict[str, float]
    loss: float
    elapsed_s: float
    n_evals: int
    history: list[float] = field(default_factory=list)


def _unpack_z(z_vec: torch.Tensor, specs: list[ParamSpec]) -> dict[str, torch.Tensor]:
    return {spec.name: spec.to_physical(z_vec[i]) for i, spec in enumerate(specs)}


def solve_inverse_gradient(
    loss_fn: Callable[[dict[str, torch.Tensor]], torch.Tensor],
    specs: list[ParamSpec],
    *,
    n_restarts: int = 4,
    adam_steps: int = 200,
    lbfgs_steps: int = 40,
    lr: float = 0.08,
    seed: int = 42,
    dtype: torch.dtype = torch.float64,
    device: torch.device | str = "cpu",
) -> InversionResult:
    """Multi-start PyTorch Adam warm-start -> L-BFGS polishing in unconstrained space."""
    set_seed(seed)
    t0 = time.perf_counter()
    best_loss = float("inf")
    best_params: dict[str, float] = {}
    best_hist: list[float] = []
    total_evals = 0
    dim = len(specs)

    for restart in range(n_restarts):
        if restart == 0:
            z = torch.zeros(dim, dtype=dtype, device=device, requires_grad=True)
        else:
            z = (torch.randn(dim, dtype=dtype, device=device) * 0.8).detach().requires_grad_(True)

        hist: list[float] = []
        opt_adam = torch.optim.Adam([z], lr=lr)
        for _ in range(adam_steps):
            opt_adam.zero_grad()
            loss = loss_fn(_unpack_z(z, specs))
            loss.backward()
            torch.nn.utils.clip_grad_norm_([z], max_norm=10.0)
            opt_adam.step()
            total_evals += 1
            hist.append(float(loss.detach().cpu()))

        if lbfgs_steps > 0:
            opt_lbfgs = torch.optim.LBFGS(
                [z],
                lr=0.8,
                max_iter=lbfgs_steps,
                line_search_fn="strong_wolfe",
                tolerance_grad=1e-10,
                tolerance_change=1e-12,
            )

            def _make_closure(
                z_ref: torch.Tensor,
                opt_ref: torch.optim.LBFGS,
                hist_ref: list[float],
            ) -> Callable[[], torch.Tensor]:
                def _closure() -> torch.Tensor:
                    nonlocal total_evals
                    opt_ref.zero_grad()
                    l_val = loss_fn(_unpack_z(z_ref, specs))
                    l_val.backward()
                    total_evals += 1
                    hist_ref.append(float(l_val.detach().cpu()))
                    return l_val

                return _closure

            opt_lbfgs.step(_make_closure(z, opt_lbfgs, hist))

        with torch.no_grad():
            final_params = _unpack_z(z, specs)
            final_loss = float(loss_fn(final_params).detach().cpu())
            if np.isfinite(final_loss) and final_loss < best_loss:
                best_loss = final_loss
                best_params = {k: float(v.detach().cpu()) for k, v in final_params.items()}
                best_hist = hist

    return InversionResult(
        method="PyTorch (Adam + L-BFGS)",
        params=best_params,
        loss=best_loss,
        elapsed_s=time.perf_counter() - t0,
        n_evals=total_evals,
        history=best_hist,
    )


def solve_inverse_least_squares(
    residual_fn: Callable[[dict[str, torch.Tensor]], torch.Tensor],
    loss_fn: Callable[[dict[str, torch.Tensor]], torch.Tensor],
    specs: list[ParamSpec],
    *,
    n_restarts: int = 4,
    max_nfev: int = 200,
    seed: int = 42,
    dtype: torch.dtype = torch.float64,
) -> InversionResult:
    """Industry-standard SciPy Trust-Region Reflective nonlinear least squares (finite-diff Jac).

    Matches the optimization backend used by `impedance.py` (`scipy.optimize.curve_fit` / `trf`).
    """
    rng = np.random.default_rng(seed)
    t0 = time.perf_counter()
    best_loss = float("inf")
    best_params: dict[str, float] = {}
    best_hist: list[float] = []
    total_evals = 0
    dim = len(specs)

    for restart in range(n_restarts):
        z0 = np.zeros(dim, dtype=np.float64) if restart == 0 else rng.normal(0.0, 0.8, size=dim)
        hist: list[float] = []

        def _make_res(hist_ref: list[float]) -> Callable[[np.ndarray], np.ndarray]:
            def _res(z_np: np.ndarray) -> np.ndarray:
                nonlocal total_evals
                with torch.no_grad():
                    z_t = torch.as_tensor(z_np, dtype=dtype)
                    p_d = _unpack_z(z_t, specs)
                    r = residual_fn(p_d).reshape(-1).cpu().numpy()
                    l_val = float(loss_fn(p_d).item())
                total_evals += 1
                hist_ref.append(l_val if np.isfinite(l_val) else 1e12)
                return np.where(np.isfinite(r), r, 1e6)

            return _res

        res = sp_opt.least_squares(_make_res(hist), z0, method="trf", max_nfev=max_nfev)
        with torch.no_grad():
            z_best = torch.as_tensor(res.x, dtype=dtype)
            p_best = _unpack_z(z_best, specs)
            final_loss = float(loss_fn(p_best).item())
            if np.isfinite(final_loss) and final_loss < best_loss:
                best_loss = final_loss
                best_params = {k: float(v.item()) for k, v in p_best.items()}
                best_hist = hist

    return InversionResult(
        method="SciPy (TRF least_squares)",
        params=best_params,
        loss=best_loss,
        elapsed_s=time.perf_counter() - t0,
        n_evals=total_evals,
        history=best_hist,
    )


def solve_inverse_scipy(
    loss_fn: Callable[[dict[str, torch.Tensor]], torch.Tensor],
    specs: list[ParamSpec],
    *,
    method: str = "Nelder-Mead",
    n_restarts: int = 4,
    maxiter: int = 400,
    seed: int = 42,
    dtype: torch.dtype = torch.float64,
) -> InversionResult:
    """Derivative-free SciPy baseline (Nelder-Mead / Powell) in the exact same unconstrained space."""
    rng = np.random.default_rng(seed)
    t0 = time.perf_counter()
    best_loss = float("inf")
    best_params: dict[str, float] = {}
    best_hist: list[float] = []
    total_evals = 0
    dim = len(specs)

    for restart in range(n_restarts):
        z0 = np.zeros(dim, dtype=np.float64) if restart == 0 else rng.normal(0.0, 0.8, size=dim)
        hist: list[float] = []

        def _make_obj(hist_ref: list[float]) -> Callable[[np.ndarray], float]:
            def _obj(z_np: np.ndarray) -> float:
                nonlocal total_evals
                with torch.no_grad():
                    z_t = torch.as_tensor(z_np, dtype=dtype)
                    val = float(loss_fn(_unpack_z(z_t, specs)).item())
                total_evals += 1
                hist_ref.append(val)
                return val if np.isfinite(val) else 1e12

            return _obj

        res = sp_opt.minimize(_make_obj(hist), z0, method=method, options={"maxiter": maxiter})
        if np.isfinite(res.fun) and float(res.fun) < best_loss:
            best_loss = float(res.fun)
            with torch.no_grad():
                z_best = torch.as_tensor(res.x, dtype=dtype)
                best_params = {k: float(v.item()) for k, v in _unpack_z(z_best, specs).items()}
            best_hist = hist

    return InversionResult(
        method=f"SciPy ({method})",
        params=best_params,
        loss=best_loss,
        elapsed_s=time.perf_counter() - t0,
        n_evals=total_evals,
        history=best_hist,
    )
