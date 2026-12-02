"""Pluggable high-fidelity Oracle interfaces for Corrosion (COMSOL) and Battery (PyBaMM).

Every interface exposes a clean tensor contract `query(x: Tensor) -> Tensor` and tracks
cumulative high-fidelity simulation budget (`total_queries`).
"""
from __future__ import annotations

import importlib.util
from abc import ABC, abstractmethod
from pathlib import Path

import torch

from diffelec.physics import BatteryEISModel, high_fidelity_reentrant_oracle


class BaseOracle(ABC):
    """Abstract high-fidelity simulation oracle tracking cumulative call budget."""

    name: str = "base_oracle"

    def __init__(self) -> None:
        self.total_queries: int = 0

    def query(self, x: torch.Tensor) -> torch.Tensor:
        """Evaluate oracle on batch x [B, D] and increment budget counter."""
        self.total_queries += int(x.shape[0])
        return self._evaluate(x)

    @abstractmethod
    def _evaluate(self, x: torch.Tensor) -> torch.Tensor:
        """Return target tensor y [B, Out] in physical engineering units."""


class CorrosionMultiphysicsOracle(BaseOracle):
    """Open-source nonlinear 3D-corrected re-entrant corrosion mechanics & wetting oracle."""

    name = "corrosion_multiphysics_hf"

    def __init__(self, noise_std: float = 0.015, misspecified_strength: float = 1.0):
        super().__init__()
        self.noise_std = noise_std
        self.misspecified_strength = misspecified_strength

    @torch.no_grad()
    def _evaluate(self, x: torch.Tensor) -> torch.Tensor:
        return high_fidelity_reentrant_oracle(
            x,
            noise_std=self.noise_std,
            misspecified_strength=self.misspecified_strength,
        )


class ComsolMPhOracle(BaseOracle):
    """Pluggable adapter bridging `DiffElectroChem` to local `mic-workflow/comsol_bridge.py`.

    Calls the verified real methods of `comsol_bridge.py`:
      - `p_breakthrough_reentrant_MPa(p)`
      - `stress_reentrant_MPa(p, P_MPa)`
      - `theta_star_deg(p)`
    and enforces the P5 watermark guard (`require_paper_backend`) when `require_real_comsol=True`.
    """

    name = "comsol_mph_adapter"

    def __init__(
        self,
        bridge_py_path: str | Path,
        *,
        require_real_comsol: bool = True,
    ):
        super().__init__()
        path = Path(bridge_py_path).expanduser().resolve()
        if not path.exists():
            raise FileNotFoundError(f"comsol_bridge.py not found at: {path}")
        spec = importlib.util.spec_from_file_location("local_comsol_bridge", str(path))
        if spec is None or spec.loader is None:
            raise ImportError(f"Failed to load module spec from {path}")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        self._bridge = mod
        if require_real_comsol:
            self._bridge.require_paper_backend()
        self._backend = self._bridge.get_backend()

    @torch.no_grad()
    def _evaluate(self, x: torch.Tensor) -> torch.Tensor:
        rows = []
        for row in x.detach().cpu().tolist():
            d, psi, h, f, cap_t, P_MPa, theta_Y = row
            p = {
                **self._bridge.default_params(),
                "geom_d": float(d),
                "geom_psi": float(psi),
                "geom_h": float(h),
                "geom_f": float(f),
                "geom_cap_t": float(cap_t),
                "surf_thetaY": float(theta_Y),
            }
            out = self._backend.solve(p, pressures=(float(P_MPa),), topology="reentrant")
            p_b = float(out["p_intr_MPa"])
            if hasattr(self._backend, "stress_reentrant_MPa"):
                sig = float(self._backend.stress_reentrant_MPa(p, float(P_MPa)))
            else:
                sig = float(out["sigma_30MPa_MPa"]) * (float(P_MPa) / 30.0)
            th = float(out["theta_star_deg"])
            rows.append([p_b, sig, th])
        return torch.tensor(rows, dtype=x.dtype, device=x.device)


class BatteryElectrochemOracle(BaseOracle):
    """Self-contained PyTorch Li-ion battery EIS + Arrhenius kinetics oracle."""

    name = "battery_eis_oracle"

    def __init__(self, noise_std: float = 0.01):
        super().__init__()
        self.noise_std = noise_std
        self._eis = BatteryEISModel(geometry="spherical")

    @torch.no_grad()
    def _evaluate(self, x: torch.Tensor) -> torch.Tensor:
        device = x.device
        dtype = x.dtype
        T_K = x[:, 4] + 273.15
        arrh = torch.exp(3500.0 * (1.0 / T_K - 1.0 / 298.15))

        params = {
            "R0": (0.025 * torch.exp(1200.0 * (1.0 / T_K - 1.0 / 298.15))).unsqueeze(-1),
            "R_sei": (x[:, 0] * 1e-3 * arrh).unsqueeze(-1),
            "Q_sei": torch.full((x.shape[0], 1), 0.015, dtype=dtype, device=device),
            "alpha_sei": torch.full((x.shape[0], 1), 0.85, dtype=dtype, device=device),
            "R_ct": (x[:, 1] * 1e-3 * arrh).unsqueeze(-1),
            "Q_dl": torch.full((x.shape[0], 1), 0.18, dtype=dtype, device=device),
            "alpha_dl": x[:, 3].unsqueeze(-1),
            "R_w": (0.060 * arrh).unsqueeze(-1),
            "tau_w": (x[:, 2] * arrh).unsqueeze(-1),
        }
        freqs = torch.tensor([0.01, 1.0], dtype=dtype, device=device).unsqueeze(0)
        Z = self._eis(freqs, params)
        z_10m = torch.abs(Z[:, 0]) * 1e3
        z_1 = torch.abs(Z[:, 1]) * 1e3
        phase_1 = torch.atan2(-Z[:, 1].imag, Z[:, 1].real) * (180.0 / 3.141592653589793)
        y = torch.stack([z_1, z_10m, phase_1], dim=-1)
        if self.noise_std > 0.0:
            y = y * (1.0 + self.noise_std * torch.randn_like(y))
        return y


class PyBaMMBatteryOracle(BaseOracle):
    """Independent Newman-model PDE battery oracle via PyBaMM (SPM / SPMe / DFN).

    Maps 4D design & operating vector:
      x = [c_rate, ambient_T_C, pos_thickness_um, pos_porosity]
    -> 3D cell performance vector:
      y = [discharge_capacity_Ah, mean_voltage_V, peak_overpotential_V]

    Provides a genuine zero-inverse-crime cross-fidelity benchmark:
      Low-fidelity prior = SPM (no electrolyte transport PDE)
      High-fidelity ground truth = DFN (full coupled Doyle-Fuller-Newman PDEs)
    """

    name = "pybamm_battery_oracle"

    def __init__(self, model_name: str = "DFN", parameter_set: str = "Chen2020"):
        super().__init__()
        try:
            import pybamm  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError(
                "PyBaMM is optional. Install via `uv sync --extra battery` or `pip install pybamm`."
            ) from exc
        self._pybamm = pybamm
        self.model_name = model_name
        self.parameter_set = parameter_set
        model_cls = {"SPM": pybamm.lithium_ion.SPM, "SPMe": pybamm.lithium_ion.SPMe, "DFN": pybamm.lithium_ion.DFN}[
            model_name
        ]
        self._model = model_cls()
        self._base_pv = pybamm.ParameterValues(parameter_set)

    def _evaluate(self, x: torch.Tensor) -> torch.Tensor:
        pb = self._pybamm
        rows = []
        for row in x.detach().cpu().tolist():
            c_rate, temp_c, thick_um, porosity = row
            pv = self._base_pv.copy()
            pv.update({
                "Ambient temperature [K]": float(temp_c) + 273.15,
                "Initial temperature [K]": float(temp_c) + 273.15,
                "Positive electrode thickness [m]": float(thick_um) * 1e-6,
                "Positive electrode porosity": float(porosity),
            })
            exp = pb.Experiment([f"Discharge at {float(c_rate):.4g}C until 2.5 V"])
            sim = pb.Simulation(self._model, parameter_values=pv, experiment=exp)
            sol = sim.solve()
            t_arr = sol["Time [s]"].entries
            cap_arr = sol["Discharge capacity [A.h]"].entries
            v_arr = sol["Voltage [V]"].entries
            cap = float(cap_arr[-1])
            # Exact time-averaged discharge voltage via trapezoidal integration (avoids adaptive step bias!)
            dt = float(t_arr[-1] - t_arr[0])
            v_mean = float(torch.trapezoid(torch.as_tensor(v_arr), torch.as_tensor(t_arr)).item() / max(dt, 1e-6))
            v_drop = float(max(v_arr[0] - v_arr[-1], 1e-3))
            rows.append([cap, v_mean, v_drop])
        return torch.tensor(rows, dtype=x.dtype, device=x.device)
