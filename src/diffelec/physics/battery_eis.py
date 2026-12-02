"""Differentiable complex-valued Lithium-ion Battery EIS physics model in PyTorch.

Equivalent physical circuit (standard Li-ion intercalation electrode):
    Z(w) = j*w*L_stray + R_0
           + Z_SEI(w)                        # High-frequency SEI ZARC element
           + Z_CT_W(w)                       # Mid/low-frequency Charge-Transfer + Solid Diffusion

Solid-state Li+ diffusion impedance supports BOTH exact particle geometries:
  - `geometry="spherical"` (default, Song & Bazant, J. Electrochem. Soc. 2013):
      Z_W(w) = R_w * tanh(sqrt(j*w*tau_w)) / (sqrt(j*w*tau_w) - tanh(sqrt(j*w*tau_w)))
      (Low-frequency Taylor limit: 3/(j*w*tau_w) + 1/5 - (j*w*tau_w)/175, DC real part = R_w / 5)
  - `geometry="planar"` (1D finite reflective diffusion):
      Z_W(w) = R_w * coth(sqrt(j*w*tau_w)) / sqrt(j*w*tau_w)
      (Low-frequency Taylor limit: 1/(j*w*tau_w) + 1/3 - (j*w*tau_w)/45, DC real part = R_w / 3)

Every operation uses PyTorch complex autograd (Wirtinger calculus, `torch.cdouble` / `torch.cfloat`).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import nn


@dataclass
class BatteryEISParams:
    """Typical commercial Li-ion cell EIS parameters."""

    R0: float = 0.025         # Ohm, ohmic electrolyte + contact resistance
    R_sei: float = 0.015      # Ohm, SEI film resistance
    Q_sei: float = 0.020      # F*s^(alpha-1), SEI CPE prefactor
    alpha_sei: float = 0.85   # SEI CPE depression exponent in (0.5, 1.0]
    R_ct: float = 0.040       # Ohm, charge-transfer resistance
    Q_dl: float = 0.150       # F*s^(alpha-1), double-layer CPE prefactor
    alpha_dl: float = 0.82    # double-layer CPE exponent in (0.5, 1.0]
    R_w: float = 0.060        # Ohm, finite-length Warburg diffusion resistance
    tau_w: float = 25.0       # s, solid-state Li+ diffusion time constant R_p^2 / D_s
    L_stray: float = 0.0      # H, optional high-frequency cable/cell stray inductance


def _warburg_planar_factor(z: torch.Tensor) -> torch.Tensor:
    """Numerically stable coth(z)/z for 1D planar reflective diffusion (DC real limit = 1/3)."""
    small = torch.abs(z) < 1e-2
    large = z.real > 20.0
    z_safe = torch.where(small | large, torch.ones_like(z), z)
    mid_val = (torch.cosh(z_safe) / torch.sinh(z_safe)) / z_safe
    z2 = z * z
    small_val = 1.0 / (z2 + 1e-30) + (1.0 / 3.0) - z2 / 45.0
    large_val = 1.0 / z
    return torch.where(small, small_val, torch.where(large, large_val, mid_val))


def _warburg_spherical_factor(z: torch.Tensor) -> torch.Tensor:
    """Numerically stable tanh(z)/(z - tanh(z)) for spherical Li+ intercalation (Song & Bazant 2013).

    Exact limits:
      - Small |z| (low freq): 3/z^2 + 1/5 - z^2/175 + ...  (DC real resistance = R_w / 5)
      - Large Re(z) (high freq): tanh(z) -> 1, so factor -> 1 / (z - 1) ~ 1/z (45 deg Warburg)
    """
    small = torch.abs(z) < 5e-2
    large = z.real > 20.0
    z_safe = torch.where(small | large, torch.full_like(z, 2.0), z)
    th = torch.tanh(z_safe)
    mid_val = th / (z_safe - th)
    z2 = z * z
    small_val = 3.0 / (z2 + 1e-30) + 0.2 - z2 / 175.0 + (2.0 * z2 * z2) / 7875.0
    large_val = 1.0 / (z - 1.0)
    return torch.where(small, small_val, torch.where(large, large_val, mid_val))


class BatteryEISModel(nn.Module):
    """Differentiable Li-ion Battery EIS forward model: frequencies (Hz) -> complex Z(w)."""

    def __init__(self, geometry: str = "spherical"):
        super().__init__()
        if geometry not in ("spherical", "planar"):
            raise ValueError(f"geometry must be 'spherical' or 'planar', got {geometry!r}")
        self.geometry = geometry

    def forward(
        self,
        freqs_hz: torch.Tensor,
        params: dict[str, torch.Tensor],
    ) -> torch.Tensor:
        """Evaluate complex impedance Z(f) [..., N_f] in Ohms."""
        real_dtype = params["R0"].dtype
        device = params["R0"].device
        cdtype = torch.complex128 if real_dtype == torch.float64 else torch.complex64

        omega = (2.0 * math.pi) * freqs_hz.to(dtype=real_dtype, device=device)
        jw = torch.complex(torch.zeros_like(omega), omega).to(cdtype)

        R0 = params["R0"].to(cdtype)
        R_sei = params["R_sei"].to(cdtype)
        Q_sei = params["Q_sei"].to(cdtype)
        alpha_sei = params["alpha_sei"].to(real_dtype)
        R_ct = params["R_ct"].to(cdtype)
        Q_dl = params["Q_dl"].to(cdtype)
        alpha_dl = params["alpha_dl"].to(real_dtype)
        R_w = params["R_w"].to(cdtype)
        tau_w = params["tau_w"].to(cdtype)

        # Optional high-frequency stray inductance (common in real 18650/pouch EIS above 10 kHz)
        Z_L = jw * params["L_stray"].to(cdtype) if "L_stray" in params else torch.zeros((), dtype=cdtype, device=device)

        # (j*w)^alpha = w^alpha * exp(j * pi/2 * alpha)
        phase_sei = (0.5 * math.pi) * alpha_sei
        jw_a_sei = (omega ** alpha_sei) * torch.complex(torch.cos(phase_sei), torch.sin(phase_sei))
        Z_sei = R_sei / (1.0 + jw_a_sei * Q_sei * R_sei)

        # Spherical or planar finite reflective Warburg solid-phase diffusion impedance
        sqrt_jw_tau = torch.sqrt(jw * tau_w)
        if self.geometry == "spherical":
            Z_w = R_w * _warburg_spherical_factor(sqrt_jw_tau)
        else:
            Z_w = R_w * _warburg_planar_factor(sqrt_jw_tau)

        phase_dl = (0.5 * math.pi) * alpha_dl
        jw_a_dl = (omega ** alpha_dl) * torch.complex(torch.cos(phase_dl), torch.sin(phase_dl))
        Z_faradaic = R_ct + Z_w
        Z_ct_w = Z_faradaic / (1.0 + jw_a_dl * Q_dl * Z_faradaic)

        return Z_L + R0 + Z_sei + Z_ct_w

    def nyquist_components(
        self,
        freqs_hz: torch.Tensor,
        params: dict[str, torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (Z_real, -Z_imag) in Ohms for Nyquist plotting and regression."""
        Z = self.forward(freqs_hz, params)
        return Z.real, -Z.imag
