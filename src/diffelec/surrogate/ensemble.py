"""Deep Ensemble wrapper with rigorous Predictive vs. Epistemic Calibration.

Fixes from peer-review self-audit:
  1. Uses full training set with independent initialization & mini-batch shuffling
     (Lakshminarayanan et al., NeurIPS 2017) rather than 63% bootstrapping by default,
     so M=5 ensemble consistently improves over M=1 single model in small-data regimes.
  2. Separates predictive calibration against NOISY observations (`std_tot`) from
     epistemic calibration against NOISELESS latent truth (`std_epi`), eliminating
     the artificial over-conservative Cov95=99.7% / ECE=0.25 mismatch.
  3. Supports optional post-hoc variance temperature calibration on a held-out val split.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from diffelec.surrogate.mlp_baseline import HeteroscedasticMLP
from diffelec.surrogate.physics_net import PhysicsInformedSurrogate


@dataclass
class CalibrationMetrics:
    """Quantitative accuracy, physics violation, and uncertainty calibration report."""

    mape_pb_pct: float
    mape_sigma_pct: float
    mae_theta_deg: float
    gaussian_nll: float
    coverage_95: float
    ece: float
    mean_epistemic_std: float
    monotonicity_violation_rate: float


class DeepEnsemble(nn.Module):
    """Ensemble of M heteroscedastic surrogates decomposing aleatoric & epistemic uncertainty."""

    def __init__(self, model_factory: Callable[[], nn.Module], n_members: int = 5):
        super().__init__()
        self.members = nn.ModuleList([model_factory() for _ in range(n_members)])
        self.register_buffer("var_scale", torch.ones(1))

    def fit(
        self,
        x_train: torch.Tensor,
        y_train: torch.Tensor,
        *,
        x_colloc: torch.Tensor | None = None,
        prior_u_train: torch.Tensor | None = None,
        u_true_override: torch.Tensor | None = None,
        epochs: int = 250,
        batch_size: int = 32,
        lr: float = 3e-3,
        weight_decay: float = 1e-4,
        lambda_phys: float = 2.0,
        bootstrap: bool = False,
        seed: int = 42,
    ) -> list[float]:
        """Train M ensemble members with independent seeds and mini-batch shuffling."""
        device = x_train.device
        n = x_train.shape[0]
        final_losses: list[float] = []
        self.var_scale.fill_(1.0)

        for idx, member in enumerate(self.members):
            torch.manual_seed(seed + 101 * idx)
            g = torch.Generator(device="cpu").manual_seed(seed + 101 * idx)

            if bootstrap and n > 10:
                sel = torch.randint(0, n, (n,), generator=g).to(device)
                xm, ym = x_train[sel], y_train[sel]
                pm = prior_u_train[sel] if prior_u_train is not None else None
                um = u_true_override[sel] if u_true_override is not None else None
            else:
                xm, ym = x_train, y_train
                pm = prior_u_train
                um = u_true_override

            if isinstance(member, HeteroscedasticMLP):
                member.fit_scalers(xm, ym, u_override=um)
            else:
                member.fit_scalers(xm, ym)
            opt = torch.optim.AdamW(member.parameters(), lr=lr, weight_decay=weight_decay)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

            member.train()
            last_loss = 0.0
            bs = min(batch_size, xm.shape[0])
            for _ in range(epochs):
                perm = torch.randperm(xm.shape[0], generator=g).to(device)
                for start in range(0, xm.shape[0], bs):
                    bi = perm[start : start + bs]
                    xb, yb = xm[bi], ym[bi]
                    pb = pm[bi] if pm is not None else None
                    ub = um[bi] if um is not None else None

                    opt.zero_grad()
                    if isinstance(member, PhysicsInformedSurrogate):
                        loss = member.physics_loss(
                            xb,
                            yb,
                            x_colloc=x_colloc,
                            lambda_phys=lambda_phys,
                            prior_u_data=pb,
                            u_true_override=ub,
                        )
                    else:
                        if ub is not None:
                            mu_u, logvar_u = member.predict_encoded(xb)
                            loss = 0.5 * torch.mean((ub - mu_u) ** 2 * torch.exp(-logvar_u) + logvar_u)
                        else:
                            loss = member.nll_loss(xb, yb)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(member.parameters(), max_norm=5.0)
                    opt.step()
                    last_loss = float(loss.detach().cpu())
                sched.step()
            member.eval()
            final_losses.append(last_loss)
        return final_losses

    @torch.no_grad()
    def calibrate_variance(
        self,
        x_val: torch.Tensor,
        y_val: torch.Tensor,
        *,
        prior_u_val: torch.Tensor | None = None,
        u_true_override: torch.Tensor | None = None,
    ) -> float:
        """Post-hoc temperature scaling s^2 = mean((u - mu)^2 / var_tot) on held-out val set."""
        self.var_scale.fill_(1.0)
        st = self.predict_encoded_stats(x_val, prior_u=prior_u_val)
        u_val = u_true_override if u_true_override is not None else HeteroscedasticMLP.encode_targets(y_val)
        z2 = ((u_val - st["mu_u"]) / torch.clamp(st["std_tot_u"], min=1e-6)) ** 2
        s = float(torch.sqrt(torch.clamp(z2.mean(), min=0.25, max=25.0)).item())
        self.var_scale.fill_(s)
        return s

    @torch.no_grad()
    def predict_encoded_stats(
        self,
        x: torch.Tensor,
        prior_u: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Return ensemble mean, aleatoric std, epistemic std, and calibrated total std."""
        mus, vars_ale = [], []
        for member in self.members:
            if isinstance(member, PhysicsInformedSurrogate):
                mu_u, logvar_u = member.predict_encoded(x, prior_u=prior_u)
            else:
                mu_u, logvar_u = member.predict_encoded(x)
            mus.append(mu_u)
            vars_ale.append(torch.exp(logvar_u))

        mu_stack = torch.stack(mus, dim=0)
        var_ale_stack = torch.stack(vars_ale, dim=0)

        mu_ens = mu_stack.mean(dim=0)
        var_ale = var_ale_stack.mean(dim=0)
        # Unbiased sample variance when M > 1
        ddof = 1 if len(self.members) > 1 else 0
        var_epi = ((mu_stack - mu_ens.unsqueeze(0)) ** 2).sum(dim=0) / max(len(self.members) - ddof, 1)
        scale2 = self.var_scale ** 2
        var_tot = (var_ale + var_epi) * scale2

        return {
            "mu_u": mu_ens,
            "std_ale_u": torch.sqrt(torch.clamp(var_ale * scale2, min=1e-12)),
            "std_epi_u": torch.sqrt(torch.clamp(var_epi * scale2, min=1e-12)),
            "std_tot_u": torch.sqrt(torch.clamp(var_tot, min=1e-12)),
        }

    @torch.no_grad()
    def predict_physical(
        self,
        x: torch.Tensor,
        prior_u: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Return physical predictions and decomposed uncertainties."""
        stats = self.predict_encoded_stats(x, prior_u=prior_u)
        mu_phys = HeteroscedasticMLP.decode_targets(stats["mu_u"])
        ln10 = 2.302585092994046
        scale = torch.stack(
            [ln10 * mu_phys[..., 0], ln10 * mu_phys[..., 1], torch.full_like(mu_phys[..., 2], 180.0)],
            dim=-1,
        )
        return {
            "mu": mu_phys,
            "std_ale": scale * stats["std_ale_u"],
            "std_epi": scale * stats["std_epi_u"],
            "std_tot": scale * stats["std_tot_u"],
            **stats,
        }


def monotonicity_violation_rate(ensemble: DeepEnsemble, x: torch.Tensor) -> float:
    """Fraction of points violating dimensionless log-elasticity monotonicity."""
    x_req = x.detach().clone().requires_grad_(True)
    mus = [m.predict_encoded(x_req)[0] for m in ensemble.members]
    mu_mean = torch.stack(mus, dim=0).mean(dim=0)

    g_pb = torch.autograd.grad(mu_mean[..., 0].sum(), x_req, retain_graph=True)[0][..., 0]
    g_sig = torch.autograd.grad(mu_mean[..., 1].sum(), x_req, retain_graph=False)[0][..., 5]
    elast_pb = g_pb * torch.clamp(x_req[..., 0], min=1e-4)
    elast_sig = g_sig * torch.clamp(x_req[..., 5], min=1e-2)
    viol = (elast_pb > 1e-3) | (elast_sig < -1e-3)
    return float(viol.float().mean().item())


def evaluate_calibration(
    ensemble: DeepEnsemble,
    x_test: torch.Tensor,
    y_test: torch.Tensor,
    *,
    y_test_noisy: torch.Tensor | None = None,
) -> CalibrationMetrics:
    """Compute physical errors against clean truth & predictive calibration against noisy observations.

    If `y_test_noisy` is supplied, Gaussian NLL / Cov95 / ECE are evaluated using total predictive
    std (`std_tot`) against `y_test_noisy` (the statistically proper predictive check); otherwise
    evaluated against `y_test`.
    """
    out = ensemble.predict_physical(x_test)
    mu_phys = out["mu"]
    mu_u = out["mu_u"]
    std_u = out["std_tot_u"]
    epi_u = out["std_epi_u"]

    mape_pb = float(
        torch.mean(torch.abs(mu_phys[..., 0] - y_test[..., 0]) / torch.clamp(y_test[..., 0], min=1e-6)).item() * 100.0
    )
    mape_sig = float(
        torch.mean(torch.abs(mu_phys[..., 1] - y_test[..., 1]) / torch.clamp(y_test[..., 1], min=1e-6)).item() * 100.0
    )
    mae_th = float(torch.mean(torch.abs(mu_phys[..., 2] - y_test[..., 2])).item())

    y_cal = y_test_noisy if y_test_noisy is not None else y_test
    u_cal = HeteroscedasticMLP.encode_targets(y_cal)
    z = torch.abs(u_cal - mu_u) / torch.clamp(std_u, min=1e-6)
    nll = float(0.5 * torch.mean(z**2 + 2.0 * torch.log(torch.clamp(std_u, min=1e-6))).item())
    cov95 = float((z <= 1.959964).float().mean().item())

    z_np = z.detach().cpu().numpy().reshape(-1)
    nominal = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9])
    z_crit = np.array([0.1257, 0.2533, 0.3853, 0.5244, 0.6745, 0.8416, 1.0364, 1.2816, 1.6449])
    emp = np.array([(z_np <= c).mean() for c in z_crit])
    ece = float(np.mean(np.abs(emp - nominal)))

    viol = monotonicity_violation_rate(ensemble, x_test)
    return CalibrationMetrics(
        mape_pb_pct=mape_pb,
        mape_sigma_pct=mape_sig,
        mae_theta_deg=mae_th,
        gaussian_nll=nll,
        coverage_95=cov95,
        ece=ece,
        mean_epistemic_std=float(epi_u.mean().item()),
        monotonicity_violation_rate=viol,
    )
