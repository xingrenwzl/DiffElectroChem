"""Differentiable re-entrant superhydrophobic mechanics & wetting physics kernel.

Exact capillary lip-pinning geometry (Tuteja et al., Science 2007; Liu & Kim, Science 2014):
  - For a pore opening gap d and overhang deflection angle psi from vertical
    (psi = 0 deg: vertical pillar; psi = 90 deg: T-shaped horizontal cap;
     psi > 90 deg: doubly re-entrant lip), the maximum upward vertical Laplace
    pressure before meniscus advance is:
        P_b = (2 * gamma / d) * (-cos(min(theta_adv + psi, pi)))
            = (2 * gamma / d) * sin(min(theta_adv + psi - pi/2, pi/2))
  - Limits verified:
      * psi = 0 deg, theta_adv = 110 deg  -> -cos(110 deg) = 0.342 (weak vertical pillar)
      * psi = 30 deg, theta_adv = 110 deg -> -cos(140 deg) = 0.766 (2.24x stronger)
      * psi = 70-90 deg, theta_adv = 110  -> -cos(180 deg) = 1.000 (maximum pinning 2*gamma/d)
      * psi = 90 deg, hydrophilic 60 deg  -> -cos(150 deg) = 0.866 > 0 (repels even hydrophilic!)

Also includes a `stress_test_misspecified=True` mode on the benchmark oracle introducing
large (>40%) structural regime shifts (unmodeled elastoplastic cap buckling & Cassie-Wenzel
partial depinning transition) to stress-test physics-informed surrogates without inverse crime.
"""
from __future__ import annotations

import math

import torch

GAMMA_SEAWATER = 0.073  # N/m (3.5% NaCl @ 25 C)
DEG2RAD = math.pi / 180.0
RAD2DEG = 180.0 / math.pi

FEATURE_NAMES = [
    "geom_d_um",
    "geom_psi_deg",
    "geom_h_um",
    "geom_f",
    "geom_cap_t_um",
    "P_MPa",
    "theta_Y_deg",
]
TARGET_NAMES = ["P_b_MPa", "sigma_vM_MPa", "theta_star_deg"]


def reentrant_prior_physics(x: torch.Tensor, gamma: float = GAMMA_SEAWATER) -> torch.Tensor:
    """Differentiable 1D analytical prior mapping x [..., 7] -> y_prior [..., 3].

    Returns [..., 3] = [P_b_MPa, sigma_vM_MPa, theta_star_deg].
    """
    d_um = torch.clamp(x[..., 0], min=1e-3)
    psi_deg = torch.clamp(x[..., 1], min=0.0, max=120.0)
    h_um = torch.clamp(x[..., 2], min=1e-3)
    f = torch.clamp(x[..., 3], min=0.02, max=0.95)
    t_cap = torch.clamp(x[..., 4], min=1e-3)
    P_MPa = torch.clamp(x[..., 5], min=0.05)
    theta_Y_deg = torch.clamp(x[..., 6], min=50.0, max=130.0)

    # 1) Exact capillary lip-pinning breakthrough pressure:
    #    P_b = (2 * gamma / d) * (-cos(min(theta_Y + psi, pi)))
    d_m = d_um * 1e-6
    alpha_eff = torch.clamp((theta_Y_deg + psi_deg) * DEG2RAD, min=0.5 * math.pi + 1e-3, max=math.pi)
    pin_proj = torch.clamp(-torch.cos(alpha_eff), min=1e-3)
    P_b_MPa = (2.0 * gamma * pin_proj / d_m) * 1e-6

    # 2) Linear elastic pillar compression + overhang cap cantilever bending stress
    aspect = h_um / d_um
    L_overhang = 0.35 * d_um * torch.sin(torch.clamp(psi_deg * DEG2RAD, min=0.0, max=math.pi))
    sigma_comp = P_MPa / f
    sigma_bend = 0.6 * P_MPa * ((L_overhang / t_cap) ** 2) * (1.0 + 0.05 * aspect)
    sigma_vM_MPa = torch.sqrt(sigma_comp**2 + sigma_bend**2 + 1e-6)

    # 3) Cassie-Baxter apparent contact angle (deg)
    cos_cb = torch.clamp(f * (torch.cos(theta_Y_deg * DEG2RAD) + 1.0) - 1.0, min=-0.9995, max=0.9995)
    theta_star_deg = torch.acos(cos_cb) * RAD2DEG

    return torch.stack([P_b_MPa, sigma_vM_MPa, theta_star_deg], dim=-1)


def high_fidelity_reentrant_oracle(
    x: torch.Tensor,
    *,
    gamma: float = GAMMA_SEAWATER,
    noise_std: float = 0.0,
    misspecified_strength: float = 1.0,
) -> torch.Tensor:
    """Nonlinear multiphysics benchmark with strong unmodeled 3D/elastoplastic regime shifts.

    Unlike a trivial constant factor around `reentrant_prior_physics`, includes strong
    nonlinear coupling NOT present in the 1D analytical prior:
      - 3D axisymmetric pore geometry factor + compliant-cap deflection depinning loss
        (thin caps bend downward under pressure, reducing effective lip overhang angle)
      - 3D stress concentration + nonlinear buckling amplification at high aspect ratio
      - Sharp Cassie-to-partial-Wenzel contact-angle drop as P approaches P_b
    """
    prior = reentrant_prior_physics(x, gamma=gamma)
    P_b0, sig0, th0 = prior[..., 0], prior[..., 1], prior[..., 2]

    d_um = torch.clamp(x[..., 0], min=1e-3)
    psi_rad = torch.clamp(x[..., 1] * DEG2RAD, min=0.0, max=math.pi)
    h_um = torch.clamp(x[..., 2], min=1e-3)
    f = torch.clamp(x[..., 3], min=0.02, max=0.95)
    t_cap = torch.clamp(x[..., 4], min=1e-3)
    P_MPa = torch.clamp(x[..., 5], min=0.05)

    aspect = h_um / d_um
    s = float(misspecified_strength)

    # Strong unmodeled nonlinear coupling: compliant cap deflection reduces P_b up to ~45%
    # while 3D hexagonal pore confinement boosts P_b by ~1.35x for thick caps
    cap_deflect = 1.0 - 0.42 * s * torch.exp(-1.6 * (t_cap / d_um)) * (1.0 + 0.3 * torch.tanh(P_MPa / 20.0))
    hex_3d = 1.0 + s * (0.32 * (1.0 - 0.4 * f) + 0.12 * torch.sin(psi_rad))
    P_b_hf = torch.clamp(P_b0 * hex_3d * cap_deflect, min=1e-4)

    # Strong 3D fillet stress concentration + nonlinear Euler buckling amplification at high aspect
    kt_3d = 1.0 + s * (0.35 + 0.45 * torch.tanh(0.28 * aspect) + 0.25 * (torch.sin(psi_rad) ** 2))
    buckling = 1.0 + s * 0.012 * P_MPa * torch.tanh(0.35 * (d_um / t_cap)) * (1.0 + 0.1 * aspect)
    sig_hf = sig0 * kt_3d * buckling

    # Nonlinear meniscus sagging & partial Wenzel transition near P ~ P_b
    sag_ratio = torch.clamp(P_MPa / (P_b_hf + 1e-6), min=0.0, max=3.0)
    theta_drop = s * 11.0 * torch.sigmoid(2.2 * (sag_ratio - 0.75)) * (1.0 - f)
    th_hf = torch.clamp(th0 - theta_drop, min=90.0, max=179.0)

    y = torch.stack([P_b_hf, sig_hf, th_hf], dim=-1)
    if noise_std > 0.0:
        rel_n = torch.randn_like(y)
        y = torch.stack([
            torch.clamp(y[..., 0] * (1.0 + noise_std * rel_n[..., 0]), min=1e-4),
            torch.clamp(y[..., 1] * (1.0 + noise_std * rel_n[..., 1]), min=1e-4),
            torch.clamp(y[..., 2] + (noise_std * 15.0) * rel_n[..., 2], min=90.0, max=179.5),
        ], dim=-1)
    return y
