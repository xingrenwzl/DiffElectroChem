"""Differentiable Butler-Volmer corrosion model with implicit differentiation and IR drop.

Governing physics:
  - Anodic Fe dissolution with hydrostatic pressure & biofilm acceleration:
      i_a(E_eff) = (1 + bio_k * is_bio) * i0_Fe
                   * exp(ln(10)/beta_a * (E_eff - Eeq_Fe - bio_dE * is_bio) + k_Pa * dP)
  - Cathodic O2 reduction with mass-transport (Fick) limiting current:
      i_c_kin(E_eff) = i0_O2 * (c_O2(P)/c_O2_ref) * exp(-ln(10)/beta_c * (E_eff - Eeq_O2))
      i_c(E_eff)     = (i_c_kin(E_eff) * i_L) / (i_c_kin(E_eff) + i_L)
  - Solution ohmic IR drop (when R_s > 0):
      E_eff = E_app - i_net(E_eff) * R_s  (solved implicitly for exact differentiable polarization)
  - Mixed potential E_corr solves the implicit balance (at E_eff = E_app = E_corr, i_net = 0):
      f(E_corr; theta) = log(i_a(E_corr; theta)) - log(i_c(E_corr; theta)) = 0

Key AI4S features:
  - Both mixed-potential root finding AND IR-corrected polarization solve use custom
    `torch.autograd.Function` via the Implicit Function Theorem (O(1) memory,
    float64 `gradcheck`-verified).
  - Reference electrode potentials (Eeq_Fe, Eeq_O2) and transport constants propagate
    consistently through both forward and backward passes.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import nn

LN10 = math.log(10.0)
F_CONST = 96485.0
D_O2 = 2.0e-9
C_O2_REF = 0.22
P_ATM_MPA = 0.101325


@dataclass
class CorrosionParams:
    """Default physical parameters for Q235 carbon steel in aerated 3.5% NaCl."""

    i0_Fe: float = 1.0e-2       # A/m^2
    beta_a: float = 0.08        # V/dec
    beta_c: float = 0.18        # V/dec
    i0_O2: float = 1.0e-5       # A/m^2
    Eeq_Fe: float = -0.86       # V vs Ref
    Eeq_O2: float = 0.20        # V vs Ref
    bio_k: float = 0.0          # dimensionless biofilm anodic factor
    bio_dE: float = 0.0         # V biofilm anodic shift (<= 0)
    k_Pa: float = 0.0           # 1/MPa pressure anodic activation
    beta_O2: float = 0.008      # 1/MPa effective high-pressure O2 factor
    delta_diff: float = 1.0e-3  # m oxygen diffusion layer thickness
    bio_t: float = 1.0e-4       # m biofilm diffusion thickness
    R_s_ohm_m2: float = 0.0     # ohm*m^2 uncompensated solution resistance (area-normalized)


def _anodic_cathodic_currents(
    E: torch.Tensor,
    P_MPa: torch.Tensor,
    is_bio: torch.Tensor,
    i0_Fe: torch.Tensor,
    beta_a: torch.Tensor,
    beta_c: torch.Tensor,
    i0_O2: torch.Tensor,
    bio_k: torch.Tensor,
    bio_dE: torch.Tensor,
    k_Pa: torch.Tensor,
    Eeq_Fe: float = -0.86,
    Eeq_O2: float = 0.20,
    beta_O2: float = 0.008,
    delta_diff: float = 1.0e-3,
    bio_t: float = 1.0e-4,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute positive magnitudes (i_a, i_c) in A/m^2 with full PyTorch autograd."""
    dP = torch.clamp(P_MPa - P_ATM_MPA, min=0.0)
    c_ratio = torch.exp(beta_O2 * dP)
    delta_eff = delta_diff + is_bio * bio_t
    i_L = 4.0 * F_CONST * D_O2 * (C_O2_REF * c_ratio) / delta_eff

    eta_a = E - (Eeq_Fe + is_bio * bio_dE)
    exp_a = torch.clamp((LN10 / beta_a) * eta_a + k_Pa * dP, min=-60.0, max=60.0)
    i_a = (1.0 + is_bio * bio_k) * i0_Fe * torch.exp(exp_a)

    eta_c = E - Eeq_O2
    exp_c = torch.clamp(-(LN10 / beta_c) * eta_c, min=-60.0, max=60.0)
    i_c_kin = i0_O2 * c_ratio * torch.exp(exp_c)
    i_c = (i_c_kin * i_L) / (i_c_kin + i_L)
    return i_a, i_c


def _unbroadcast(grad: torch.Tensor | None, orig: torch.Tensor) -> torch.Tensor | None:
    if grad is None:
        return None
    g = grad
    while g.ndim > orig.ndim:
        g = g.sum(dim=0)
    for dim, sz in enumerate(orig.shape):
        if sz == 1 and g.shape[dim] > 1:
            g = g.sum(dim=dim, keepdim=True)
    return g


class _ImplicitMixedPotential(torch.autograd.Function):
    """Solve log(i_a(E)) - log(i_c(E)) = 0 with Implicit Function Theorem backward."""

    @staticmethod
    def forward(
        ctx,
        P_MPa: torch.Tensor,
        is_bio: torch.Tensor,
        i0_Fe: torch.Tensor,
        beta_a: torch.Tensor,
        beta_c: torch.Tensor,
        i0_O2: torch.Tensor,
        bio_k: torch.Tensor,
        bio_dE: torch.Tensor,
        k_Pa: torch.Tensor,
        Eeq_Fe: float,
        Eeq_O2: float,
        beta_O2: float,
        delta_diff: float,
        bio_t: float,
    ) -> torch.Tensor:
        with torch.no_grad():
            shape = torch.broadcast_shapes(
                P_MPa.shape,
                is_bio.shape,
                i0_Fe.shape,
                beta_a.shape,
                beta_c.shape,
                i0_O2.shape,
                bio_k.shape,
                bio_dE.shape,
                k_Pa.shape,
            )
            dtype = i0_Fe.dtype
            device = i0_Fe.device
            # Bracket strictly around equilibrium potentials for arbitrary reference electrode
            lo = torch.full(shape, min(Eeq_Fe, Eeq_O2) - 1.2, dtype=dtype, device=device)
            hi = torch.full(shape, max(Eeq_Fe, Eeq_O2) + 0.8, dtype=dtype, device=device)

            def residual(E_val: torch.Tensor) -> torch.Tensor:
                ia, ic = _anodic_cathodic_currents(
                    E_val,
                    P_MPa,
                    is_bio,
                    i0_Fe,
                    beta_a,
                    beta_c,
                    i0_O2,
                    bio_k,
                    bio_dE,
                    k_Pa,
                    Eeq_Fe=Eeq_Fe,
                    Eeq_O2=Eeq_O2,
                    beta_O2=beta_O2,
                    delta_diff=delta_diff,
                    bio_t=bio_t,
                )
                return torch.log(ia + 1e-30) - torch.log(ic + 1e-30)

            n_iters = 56 if dtype == torch.float64 else 28
            for _ in range(n_iters):
                mid = 0.5 * (lo + hi)
                r = residual(mid)
                lo = torch.where(r < 0.0, mid, lo)
                hi = torch.where(r >= 0.0, mid, hi)
            E_star = 0.5 * (lo + hi)

        ctx.save_for_backward(
            E_star, P_MPa, is_bio, i0_Fe, beta_a, beta_c, i0_O2, bio_k, bio_dE, k_Pa
        )
        ctx.consts = (Eeq_Fe, Eeq_O2, beta_O2, delta_diff, bio_t)
        return E_star

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        E_star, *params = ctx.saved_tensors
        Eeq_Fe, Eeq_O2, beta_O2, delta_diff, bio_t = ctx.consts

        with torch.enable_grad():
            E_req = E_star.detach().requires_grad_(True)
            p_req = [p.detach().requires_grad_(p.requires_grad) for p in params]
            ia, ic = _anodic_cathodic_currents(
                E_req,
                *p_req,
                Eeq_Fe=Eeq_Fe,
                Eeq_O2=Eeq_O2,
                beta_O2=beta_O2,
                delta_diff=delta_diff,
                bio_t=bio_t,
            )
            f_val = torch.log(ia + 1e-30) - torch.log(ic + 1e-30)
            (df_dE,) = torch.autograd.grad(f_val.sum(), E_req, retain_graph=True)
            v = -grad_output / df_dE

            active = [p for p in p_req if p.requires_grad]
            grads = torch.autograd.grad(f_val, active, grad_outputs=v, allow_unused=True) if active else ()

        it = iter(grads)
        out = [
            _unbroadcast(next(it), orig) if req.requires_grad else None
            for orig, req in zip(params, p_req)
        ]
        return (*out, None, None, None, None, None)


class _ImplicitIRCorrectedPotential(torch.autograd.Function):
    """Solve g(E_eff) = E_eff + (i_a(E_eff) - i_c(E_eff)) * R_s - E_app = 0 via IFT.

    Because i_a(E) - i_c(E) is strictly increasing in E and R_s >= 0, g(E_eff) is strictly
    monotone with a unique root bracketed between min(E_app, E_corr) and max(E_app, E_corr).
    """

    @staticmethod
    def forward(
        ctx,
        E_app: torch.Tensor,
        R_s: torch.Tensor,
        P_MPa: torch.Tensor,
        is_bio: torch.Tensor,
        i0_Fe: torch.Tensor,
        beta_a: torch.Tensor,
        beta_c: torch.Tensor,
        i0_O2: torch.Tensor,
        bio_k: torch.Tensor,
        bio_dE: torch.Tensor,
        k_Pa: torch.Tensor,
        Eeq_Fe: float,
        Eeq_O2: float,
        beta_O2: float,
        delta_diff: float,
        bio_t: float,
    ) -> torch.Tensor:
        with torch.no_grad():
            shape = torch.broadcast_shapes(
                E_app.shape,
                R_s.shape,
                P_MPa.shape,
                is_bio.shape,
                i0_Fe.shape,
                beta_a.shape,
                beta_c.shape,
                i0_O2.shape,
                bio_k.shape,
                bio_dE.shape,
                k_Pa.shape,
            )
            dtype = i0_Fe.dtype
            device = i0_Fe.device
            lo = torch.full(shape, min(Eeq_Fe, Eeq_O2) - 1.5, dtype=dtype, device=device)
            hi = torch.full(shape, max(Eeq_Fe, Eeq_O2) + 1.5, dtype=dtype, device=device)

            def g_res(E_val: torch.Tensor) -> torch.Tensor:
                ia, ic = _anodic_cathodic_currents(
                    E_val,
                    P_MPa,
                    is_bio,
                    i0_Fe,
                    beta_a,
                    beta_c,
                    i0_O2,
                    bio_k,
                    bio_dE,
                    k_Pa,
                    Eeq_Fe=Eeq_Fe,
                    Eeq_O2=Eeq_O2,
                    beta_O2=beta_O2,
                    delta_diff=delta_diff,
                    bio_t=bio_t,
                )
                return E_val + (ia - ic) * R_s - E_app

            n_iters = 56 if dtype == torch.float64 else 28
            for _ in range(n_iters):
                mid = 0.5 * (lo + hi)
                r = g_res(mid)
                lo = torch.where(r < 0.0, mid, lo)
                hi = torch.where(r >= 0.0, mid, hi)
            E_eff = 0.5 * (lo + hi)

        ctx.save_for_backward(
            E_eff, E_app, R_s, P_MPa, is_bio, i0_Fe, beta_a, beta_c, i0_O2, bio_k, bio_dE, k_Pa
        )
        ctx.consts = (Eeq_Fe, Eeq_O2, beta_O2, delta_diff, bio_t)
        return E_eff

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        E_eff, *params = ctx.saved_tensors
        Eeq_Fe, Eeq_O2, beta_O2, delta_diff, bio_t = ctx.consts

        with torch.enable_grad():
            E_req = E_eff.detach().requires_grad_(True)
            p_req = [p.detach().requires_grad_(p.requires_grad) for p in params]
            E_app_r, R_s_r, *kin_r = p_req
            ia, ic = _anodic_cathodic_currents(
                E_req,
                *kin_r,
                Eeq_Fe=Eeq_Fe,
                Eeq_O2=Eeq_O2,
                beta_O2=beta_O2,
                delta_diff=delta_diff,
                bio_t=bio_t,
            )
            g_val = E_req + (ia - ic) * R_s_r - E_app_r
            (dg_dE,) = torch.autograd.grad(g_val.sum(), E_req, retain_graph=True)
            v = -grad_output / dg_dE

            active = [p for p in p_req if p.requires_grad]
            grads = torch.autograd.grad(g_val, active, grad_outputs=v, allow_unused=True) if active else ()

        it = iter(grads)
        out = [
            _unbroadcast(next(it), orig) if req.requires_grad else None
            for orig, req in zip(params, p_req)
        ]
        return (*out, None, None, None, None, None)


def solve_mixed_potential(
    P_MPa: torch.Tensor,
    is_bio: torch.Tensor,
    i0_Fe: torch.Tensor,
    beta_a: torch.Tensor,
    beta_c: torch.Tensor,
    i0_O2: torch.Tensor,
    bio_k: torch.Tensor,
    bio_dE: torch.Tensor,
    k_Pa: torch.Tensor,
    *,
    Eeq_Fe: float = -0.86,
    Eeq_O2: float = 0.20,
    beta_O2: float = 0.008,
    delta_diff: float = 1.0e-3,
    bio_t: float = 1.0e-4,
) -> torch.Tensor:
    """Differentiable mixed potential E_corr (V) via Implicit Function Theorem."""
    return _ImplicitMixedPotential.apply(
        P_MPa,
        is_bio,
        i0_Fe,
        beta_a,
        beta_c,
        i0_O2,
        bio_k,
        bio_dE,
        k_Pa,
        Eeq_Fe,
        Eeq_O2,
        beta_O2,
        delta_diff,
        bio_t,
    )


class CorrosionBVModel(nn.Module):
    """Differentiable multi-condition corrosion polarization (with optional IR drop), OCP, and LPR."""

    def __init__(
        self,
        Eeq_Fe: float = -0.86,
        Eeq_O2: float = 0.20,
        beta_O2: float = 0.008,
        delta_diff: float = 1.0e-3,
        bio_t: float = 1.0e-4,
        R_s_ohm_m2: float = 0.0,
    ):
        super().__init__()
        self.Eeq_Fe = float(Eeq_Fe)
        self.Eeq_O2 = float(Eeq_O2)
        self.beta_O2 = float(beta_O2)
        self.delta_diff = float(delta_diff)
        self.bio_t = float(bio_t)
        self.R_s_ohm_m2 = float(R_s_ohm_m2)

    @staticmethod
    def _get_opt(params: dict[str, torch.Tensor], key: str, ref: torch.Tensor, default: float = 0.0) -> torch.Tensor:
        if key in params:
            return params[key]
        return torch.full((), default, dtype=ref.dtype, device=ref.device)

    def polarization_log10_abs_i(
        self,
        E_grid: torch.Tensor,
        P_MPa: torch.Tensor,
        is_bio: torch.Tensor,
        params: dict[str, torch.Tensor],
    ) -> torch.Tensor:
        """Predict log10(|i_net(E_app)|) in A/m^2, with implicit ohmic IR correction if R_s > 0."""
        ref = params["i0_Fe"]
        bio_k = self._get_opt(params, "bio_k", ref)
        bio_dE = self._get_opt(params, "bio_dE", ref)
        k_Pa = self._get_opt(params, "k_Pa", ref)
        R_s = self._get_opt(params, "R_s_ohm_m2", ref, default=self.R_s_ohm_m2)

        if "R_s_ohm_m2" in params or self.R_s_ohm_m2 > 0.0:
            E_eff = _ImplicitIRCorrectedPotential.apply(
                E_grid,
                R_s,
                P_MPa,
                is_bio,
                params["i0_Fe"],
                params["beta_a"],
                params["beta_c"],
                params["i0_O2"],
                bio_k,
                bio_dE,
                k_Pa,
                self.Eeq_Fe,
                self.Eeq_O2,
                self.beta_O2,
                self.delta_diff,
                self.bio_t,
            )
        else:
            E_eff = E_grid

        ia, ic = _anodic_cathodic_currents(
            E_eff,
            P_MPa,
            is_bio,
            params["i0_Fe"],
            params["beta_a"],
            params["beta_c"],
            params["i0_O2"],
            bio_k,
            bio_dE,
            k_Pa,
            Eeq_Fe=self.Eeq_Fe,
            Eeq_O2=self.Eeq_O2,
            beta_O2=self.beta_O2,
            delta_diff=self.delta_diff,
            bio_t=self.bio_t,
        )
        return torch.log10(torch.abs(ia - ic) + 1e-12)

    def mixed_potential_and_lpr(
        self,
        P_MPa: torch.Tensor,
        is_bio: torch.Tensor,
        params: dict[str, torch.Tensor],
    ) -> dict[str, torch.Tensor]:
        """Compute exact E_corr (V), i_corr (A/m^2), virtual LPR Rp*A (ohm*m^2), and Faraday closure."""
        ref = params["i0_Fe"]
        bio_k = self._get_opt(params, "bio_k", ref)
        bio_dE = self._get_opt(params, "bio_dE", ref)
        k_Pa = self._get_opt(params, "k_Pa", ref)
        R_s = self._get_opt(params, "R_s_ohm_m2", ref, default=self.R_s_ohm_m2)

        E_corr = solve_mixed_potential(
            P_MPa,
            is_bio,
            params["i0_Fe"],
            params["beta_a"],
            params["beta_c"],
            params["i0_O2"],
            bio_k,
            bio_dE,
            k_Pa,
            Eeq_Fe=self.Eeq_Fe,
            Eeq_O2=self.Eeq_O2,
            beta_O2=self.beta_O2,
            delta_diff=self.delta_diff,
            bio_t=self.bio_t,
        )
        ia, ic = _anodic_cathodic_currents(
            E_corr,
            P_MPa,
            is_bio,
            params["i0_Fe"],
            params["beta_a"],
            params["beta_c"],
            params["i0_O2"],
            bio_k,
            bio_dE,
            k_Pa,
            Eeq_Fe=self.Eeq_Fe,
            Eeq_O2=self.Eeq_O2,
            beta_O2=self.beta_O2,
            delta_diff=self.delta_diff,
            bio_t=self.bio_t,
        )
        dE = 5e-3
        ia_p, ic_p = _anodic_cathodic_currents(
            E_corr + dE,
            P_MPa,
            is_bio,
            params["i0_Fe"],
            params["beta_a"],
            params["beta_c"],
            params["i0_O2"],
            bio_k,
            bio_dE,
            k_Pa,
            Eeq_Fe=self.Eeq_Fe,
            Eeq_O2=self.Eeq_O2,
            beta_O2=self.beta_O2,
            delta_diff=self.delta_diff,
            bio_t=self.bio_t,
        )
        ia_m, ic_m = _anodic_cathodic_currents(
            E_corr - dE,
            P_MPa,
            is_bio,
            params["i0_Fe"],
            params["beta_a"],
            params["beta_c"],
            params["i0_O2"],
            bio_k,
            bio_dE,
            k_Pa,
            Eeq_Fe=self.Eeq_Fe,
            Eeq_O2=self.Eeq_O2,
            beta_O2=self.beta_O2,
            delta_diff=self.delta_diff,
            bio_t=self.bio_t,
        )
        di_dE = ((ia_p - ic_p) - (ia_m - ic_m)) / (2.0 * dE)
        # Measured apparent polarization resistance includes uncompensated solution resistance R_s
        Rp_specific = 1.0 / torch.clamp(di_dE, min=1e-12) + R_s
        closure_err = torch.abs(ia - ic) / torch.clamp(ia, min=1e-18)

        return {
            "E_corr_V": E_corr,
            "i_corr_A_m2": ia,
            "Rp_specific_ohm_m2": Rp_specific,
            "faraday_closure_err": closure_err,
        }
