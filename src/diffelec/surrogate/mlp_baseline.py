"""Standard black-box heteroscedastic MLP baseline for surrogate ablation studies."""
from __future__ import annotations

import torch
from torch import nn


class FeatureScaler(nn.Module):
    """Differentiable feature normalizer supporting optional log10 scaling on positive dims."""

    def __init__(self, log_dims: tuple[int, ...] = (0, 2, 4)):
        super().__init__()
        self.log_dims = log_dims
        self.register_buffer("mean", torch.zeros(1))
        self.register_buffer("std", torch.ones(1))
        self._fitted = False

    def _transform_raw(self, x: torch.Tensor) -> torch.Tensor:
        if not self.log_dims:
            return x
        cols = []
        for j in range(x.shape[-1]):
            c = x[..., j]
            if j in self.log_dims:
                c = torch.log10(torch.clamp(c, min=1e-6))
            cols.append(c)
        return torch.stack(cols, dim=-1)

    @torch.no_grad()
    def fit(self, x: torch.Tensor) -> FeatureScaler:
        z = self._transform_raw(x)
        self.mean = z.mean(dim=0, keepdim=True)
        self.std = torch.clamp(z.std(dim=0, keepdim=True), min=1e-6)
        self._fitted = True
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self._transform_raw(x)
        return (z - self.mean) / self.std


class HeteroscedasticMLP(nn.Module):
    """Black-box MLP outputting (mean, log_var) in transformed target space.

    Targets [P_b, sigma_vM, theta*] are represented in normalized [log10(P_b), log10(sigma), theta*]
    so all 3 targets have comparable numerical scales during training while allowing direct
    apples-to-apples comparison against the Physics-Informed Residual Surrogate.
    """

    def __init__(
        self,
        in_dim: int = 7,
        out_dim: int = 3,
        hidden_dim: int = 96,
        depth: int = 3,
        log_input_dims: tuple[int, ...] = (0, 2, 4),
    ):
        super().__init__()
        self.scaler = FeatureScaler(log_dims=log_input_dims)
        self.register_buffer("y_mean", torch.zeros(1, out_dim))
        self.register_buffer("y_std", torch.ones(1, out_dim))

        layers: list[nn.Module] = []
        d = in_dim
        for _ in range(depth):
            layers.extend([nn.Linear(d, hidden_dim), nn.LayerNorm(hidden_dim), nn.SiLU()])
            d = hidden_dim
        self.trunk = nn.Sequential(*layers)
        self.head_mu = nn.Linear(d, out_dim)
        self.head_logvar = nn.Linear(d, out_dim)

    @staticmethod
    def encode_targets(y: torch.Tensor) -> torch.Tensor:
        return torch.stack([
            torch.log10(torch.clamp(y[..., 0], min=1e-6)),
            torch.log10(torch.clamp(y[..., 1], min=1e-6)),
            y[..., 2] / 180.0,
        ], dim=-1)

    @staticmethod
    def decode_targets(u: torch.Tensor) -> torch.Tensor:
        return torch.stack([
            torch.pow(10.0, torch.clamp(u[..., 0], min=-6.0, max=4.0)),
            torch.pow(10.0, torch.clamp(u[..., 1], min=-6.0, max=5.0)),
            torch.clamp(u[..., 2] * 180.0, min=60.0, max=180.0),
        ], dim=-1)

    @torch.no_grad()
    def fit_scalers(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        u_override: torch.Tensor | None = None,
    ) -> None:
        self.scaler.fit(x)
        u = u_override if u_override is not None else self.encode_targets(y)
        self.y_mean.copy_(u.mean(dim=0, keepdim=True))
        self.y_std.copy_(torch.clamp(u.std(dim=0, keepdim=True), min=1e-6))

    def predict_encoded(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (mu_u, logvar_u) in encoded target space [log10(P_b), log10(sig), theta*/180]."""
        h = self.trunk(self.scaler(x))
        mu_norm = self.head_mu(h)
        mu_u = mu_norm * self.y_std + self.y_mean
        logvar_u = torch.clamp(self.head_logvar(h), min=-8.0, max=2.0)
        return mu_u, logvar_u

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (mu_physical, std_physical) in original engineering units."""
        mu_u, logvar_u = self.predict_encoded(x)
        mu_phys = self.decode_targets(mu_u)
        std_u = torch.exp(0.5 * logvar_u)
        # Delta-method uncertainty transform from log10(y) -> y: sigma_y ~ ln(10) * y * sigma_log10
        ln10 = 2.302585092994046
        std_phys = torch.stack([
            ln10 * mu_phys[..., 0] * std_u[..., 0],
            ln10 * mu_phys[..., 1] * std_u[..., 1],
            180.0 * std_u[..., 2],
        ], dim=-1)
        return mu_phys, std_phys

    def nll_loss(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """Gaussian negative log-likelihood in encoded target space."""
        mu_u, logvar_u = self.predict_encoded(x)
        u_true = self.encode_targets(y)
        inv_var = torch.exp(-logvar_u)
        return 0.5 * torch.mean((u_true - mu_u) ** 2 * inv_var + logvar_u)
