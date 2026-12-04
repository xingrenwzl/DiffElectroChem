# DiffElectroChem

[![CI](https://github.com/xingrenwzl/DiffElectroChem/actions/workflows/ci.yml/badge.svg)](https://github.com/xingrenwzl/DiffElectroChem/actions/workflows/ci.yml)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/xingrenwzl/DiffElectroChem/blob/main/notebooks/01_colab_ultra_benchmark.ipynb)
![Python 3.10-3.12](https://img.shields.io/badge/Python-3.10--3.12-3776AB?logo=python&logoColor=white)
![PyTorch 2.x](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)
![PyBaMM](https://img.shields.io/badge/Battery%20PDE-PyBaMM%20DFN-0F766E)
![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)

A unified **PyTorch AI for Science** framework for **differentiable electrochemical inversion**, **physics-informed neural surrogates**, and **uncertainty-guided active learning** across **Corrosion (COMSOL)** and **Li-Ion Battery (PyBaMM / EIS)** multiphysics.

![DiffElectroChem Architecture](assets/architecture.png)

---

## Why DiffElectroChem?

Corrosion electrochemistry and lithium-ion battery electrochemistry share the exact same governing multiphysics structure:
- **Butler–Volmer interfacial kinetics** & mixed-potential equilibrium (with uncompensated ohmic $i R_s$ drop)
- **Nernst–Planck / Fickian mass transport** & spherical solid-phase diffusion impedance
- **Electrochemical Impedance Spectroscopy (EIS)** & Linear Polarization Resistance (LPR) inverse identification
- **Expensive FEM/PDE forward models** (COMSOL 3D / PyBaMM DFN) requiring physics-consistent surrogates, calibrated uncertainty, and sample-efficient active learning

## Architecture & Scientific Rigor

- **Layer 1 — Differentiable Physics & Inversion (`diffelec.physics`, `diffelec.inverse`)**
  - Custom `torch.autograd.Function` applying the **Implicit Function Theorem** to both the mixed-potential balance $i_a(E) - i_c(E) = 0$ and ohmic IR-corrected polarization $E_{\text{eff}} + i_{\text{net}}(E_{\text{eff}}) R_s = E_{\text{app}}$ ($O(1)$ memory, `float64` `gradcheck`-verified, Faraday closure $< 10^{-10}$ across arbitrary reference electrodes)
  - Complex-valued differentiable Li-ion Battery EIS model (`torch.cdouble` Wirtinger autograd) implementing **Song & Bazant (2013) spherical solid-phase diffusion impedance** ($R_W/5$ DC limit, optional planar $R_W/3$) + SEI ZARC + Charge-Transfer CPE + high-frequency stray inductance $L_{\text{stray}}$
  - Unified multi-start `Adam + L-BFGS` solver benchmarked head-to-head against industry-standard **`SciPy TRF least_squares`**, Nelder–Mead, and Powell + **Autograd Fisher Information Matrix (FIM)** & Cramér–Rao lower bound (CRLB) identifiability diagnostics
- **Layer 2 — Physics-Informed Surrogates & Calibrated Deep Ensemble (`diffelec.surrogate`)**
  - Residual physics decomposition with **dimensionless log-elasticity monotonicity constraints** ($d \frac{\partial \log_{10} P_b}{\partial d} \le 0$, $P \frac{\partial \log_{10} \sigma}{\partial P} \ge 0$) via `torch.autograd.grad(..., create_graph=True)`
  - Full-data **Deep Ensembles ($M=5$)** + post-hoc validation variance calibration, separating noisy-observation predictive coverage from epistemic uncertainty shift (`OOD/ID`)
- **Layer 3 — Domain-Agnostic Active Learning & Pluggable Oracles (`diffelec.active_learning`)**
  - Unified `BaseOracle` supporting **real independent PyBaMM PDE solvers (`SPM` / `SPMe` / `DFN`)**, `CorrosionMultiphysicsOracle`, `BatteryElectrochemOracle`, and local `ComsolMPhOracle` (with P5 watermark guard — zero private data or proprietary `.mph` files in this repository)

---

## Verified Benchmark Results (5-Seed Statistics & Zero-Inverse-Crime PDE)

### 1. Zero-Inverse-Crime Real PyBaMM Cross-Fidelity Battery OOD Extrapolation (`bench_05`, 5 Seeds)
**Independent PDE Ground Truth**: Real PyBaMM **Doyle–Fuller–Newman (`DFN`)** porous-electrode PDE solver (LG M50 `Chen2020`, trapezoidal time-averaged voltage).  
Train (ID): `0.3–1.0C` ($N=28$) $\longrightarrow$ Test (OOD): fast discharge `1.4–2.2C` ($N=24$).

| Model (5 Seeds, Real PyBaMM DFN OOD) | OOD Capacity MAPE | OOD Mean-Voltage MAE | OOD Voltage-Drop MAE |
|---|---:|---:|---:|
| PyBaMM `SPM` Prior Only (no electrolyte) | 0.95% | 113.4 mV | 42.8 mV |
| PyBaMM `SPMe` Prior Only (1st-order electrolyte) | 0.51% | 4.5 mV | 3.9 mV |
| Vanilla MLP Ensemble ($M=5$, fair baseline) | 7.66 ± 0.19% | 106.2 ± 1.7 mV | 41.6 ± 0.9 mV |
| **`SPM`-Prior Residual Ensemble ($M=5$)** | **0.93 ± 0.00%** (8.2× vs MLP) | **46.8 ± 6.6 mV** (2.4× vs SPM) | **13.0 ± 1.1 mV** (3.3× vs both) |
| **`SPMe`-Prior Residual Ensemble ($M=5$)** | **0.51 ± 0.01%** (15× vs MLP) | **7.5 ± 0.7 mV** (14× vs MLP) | **2.3 ± 0.3 mV** (18× vs MLP) |

![Real PyBaMM DFN OOD Extrapolation](assets/bench_05_pybamm_dfn_ood.png)

### 2. IR-Corrected Corrosion Inversion (`bench_01`) & Spherical-Warburg EIS Inversion (`bench_02`)

| Benchmark & Solver | Final Loss | Key Error Metric | Evaluations | Runtime (CPU) |
|---|---:|---:|---:|---:|
| **Corrosion (7 params, $R_s=12\,\Omega\cdot\text{cm}^2$) — PyTorch (IFT Adam+L-BFGS)** | 4.84 | **1.30%** (identifiable) | **831** | **3.28 s** |
| Corrosion — SciPy (`TRF least_squares`) | 17.66 | 25.62% | 2,488 | 16.62 s |
| Corrosion — SciPy (`Powell`) | **1.45** | 2.74% | 10,403 | 31.28 s |
| **Battery EIS (10 params, spherical Warburg + $L$) — PyTorch (Complex Autograd)** | **0.6387** | **10.56%** (all 10) | 1,367 | 1.37 s |
| **Battery EIS — SciPy (`TRF least_squares`)** | **0.6387** | **10.56%** (all 10) | **656** | **0.12 s** |
| Battery EIS — SciPy (`Nelder-Mead`) | 0.8933 | 24.26% | 4,931 | 0.53 s |

> *Honest tradeoff*: On nested implicit root-finding (`bench_01`), PyTorch IFT gradients beat finite-diff `SciPy TRF` by **5× in speed and 20× in identifiable accuracy**. On a single explicit 10-parameter EIS spectrum on CPU (`bench_02`), Gauss–Newton `SciPy TRF` is faster (`0.12 s` vs `1.37 s`); PyTorch matches the exact global optimum (`R0` 0.22%, `R_w` 0.35%, `tau_w` 1.49%, `L_stray` 0.50%) while enabling batched GPU inversion, exact FIM Jacobians, and end-to-end neural-physics training.

![Corrosion Polarization Inversion](assets/bench_01_corrosion_inversion.png)
![Battery EIS Inversion](assets/bench_02_battery_eis_inversion.png)

### 3. Deep-Sea Re-Entrant OOD Extrapolation under Strong Prior Misspecification (`bench_03`, 5 Seeds)
Untrained 0-data analytical prior OOD error: $P_b = 14.27 \pm 0.12\%$, $\sigma_{\text{vM}} = 53.43 \pm 0.29\%$.

| Model (5 Seeds, Deep-Sea OOD `20–45 MPa, 10–50 nm`) | OOD $P_b$ MAPE | OOD $\sigma$ MAPE | OOD NLL | OOD Cov95% | OOD ECE | OOD/ID Epi |
|---|---:|---:|---:|---:|---:|---:|
| Vanilla MLP Ensemble ($M=5$) | 55.97 ± 3.38% | 19.77 ± 4.22% | +11.89 ± 7.57 | 53.7 ± 6.7% | 0.19 ± 0.05 | 2.04× |
| Physics-Informed Net ($M=1$) | 4.82 ± 0.67% | 7.60 ± 2.14% | -0.98 ± 1.31 | 66.8 ± 4.0% | 0.16 ± 0.03 | 1.00× |
| **Physics-Informed Ensemble ($M=5$)** | **4.60 ± 0.86%** | **7.02 ± 2.32%** | **-2.84 ± 0.32** | **79.4 ± 3.2%** | **0.07 ± 0.01** | **2.94×** |

![Deep-Sea OOD Extrapolation & Calibration](assets/bench_03_surrogate_ood.png)

### 4. 5-Seed Active Learning Budget Efficiency (`bench_04`, `20 -> 84` Queries / 1,200 Pool)
Mean pool feasible ceiling ($\theta^* \ge 150^\circ,\ \sigma \le \sigma_y/2$): **`16.46 MPa`**.

| Pipeline (5 Seeds) | Final OOD $P_b$ MAPE | Best Feasible $P_b$ Discovered | Feasible Designs Found |
|---|---:|---:|---:|
| Random + Vanilla MLP ($M=5$) | 11.23 ± 1.94% | 4.88 ± 5.63 MPa | 0.8 ± 0.7 |
| Random + PI-Ensemble ($M=5$) | 2.57 ± 0.55% | 4.88 ± 5.63 MPa | 0.8 ± 0.7 |
| **Max-Variance AL + PI-Ens ($M=5$)** | **2.34 ± 0.80%** *(best global surrogate)* | 7.76 ± 5.06 MPa | 1.2 ± 0.4 |
| **Physics-Guided UCB AL + PI-Ens ($M=5$)** | 7.22 ± 0.56% | **16.27 ± 1.61 MPa (98.8% of ceiling)** | **23.2 ± 2.0 (29× vs Random)** |

![5-Seed Active Learning Curves](assets/bench_04_active_learning.png)

---

## Quick Start

```bash
uv sync --python 3.11 --extra dev --extra battery
uv run ruff check src tests benchmarks
uv run pytest -v
uv run python benchmarks/bench_01_inverse_corrosion.py
uv run python benchmarks/bench_02_inverse_battery_eis.py
uv run python benchmarks/bench_03_surrogate_ood.py --n-train 120 --n-seeds 5
uv run python benchmarks/bench_04_active_learning.py --n-init 20 --n-rounds 8 --n-seeds 5
uv run python benchmarks/bench_05_pybamm_dfn_ood.py --n-train 28 --n-ood 24 --n-seeds 5
```

For GPU sweeps on Google Colab Ultra, open [`notebooks/01_colab_ultra_benchmark.ipynb`](notebooks/01_colab_ultra_benchmark.ipynb).

## Citation

If you use this software in research, cite the version described in [`CITATION.cff`](CITATION.cff). The file can be imported by GitHub and citation managers.

---

## Scientific References

1. Blondel, M., Berthet, Q., Cuturi, M., Frostig, R., Hoyer, S., Llinares-López, F., Pedregosa, F., & Vert, J.-P. (2022). Efficient and Modular Implicit Differentiation. *NeurIPS 2022*, 35. [arXiv:2105.15183](https://arxiv.org/abs/2105.15183) | DOI: [10.52202/068431-0378](https://doi.org/10.52202/068431-0378)
2. Bai, S., Kolter, J. Z., & Koltun, V. (2019). Deep Equilibrium Models. *NeurIPS 2019*, 32. [arXiv:1909.01377](https://arxiv.org/abs/1909.01377)
3. McCafferty, E. (2005). Validation of corrosion rates measured by the Tafel extrapolation method. *Corrosion Science*, 47(12), 3202–3215. DOI: [10.1016/j.corsci.2005.05.046](https://doi.org/10.1016/j.corsci.2005.05.046)
4. Kreutz-Delgado, K. (2009). The Complex Gradient Operator and the $\mathbb{CR}$-Calculus. [arXiv:0906.4835](https://arxiv.org/abs/0906.4835)
5. Orazem, M. E., & Tribollet, B. (2008 / 2017). *Electrochemical Impedance Spectroscopy* (1st & 2nd Eds.). John Wiley & Sons. DOI: [10.1002/9780470381588](https://doi.org/10.1002/9780470381588)
6. Song, J., & Bazant, M. Z. (2013). Effects of Nanoparticle Geometry and Size Distribution on Diffusion Impedance of Battery Electrodes. *Journal of The Electrochemical Society*, 160(1), A15–A24. DOI: [10.1149/2.023301jes](https://doi.org/10.1149/2.023301jes)
7. Murbach, M. D., Gerwe, B., Dawson-Elli, N., & Tsui, L. (2020). impedance.py: A Python package for electrochemical impedance analysis. *Journal of Open Source Software*, 5(52), 2349. DOI: [10.21105/joss.02349](https://doi.org/10.21105/joss.02349)
8. Park, S., Kato, D., Gima, Z., Klein, R., & Moura, S. (2018). Optimal Experimental Design for Parameterization of an Electrochemical Lithium-Ion Battery Model. *Journal of The Electrochemical Society*, 165(7), A1309–A1323. DOI: [10.1149/2.0421807jes](https://doi.org/10.1149/2.0421807jes)
9. Berliner, M. D., Zhao, H., Das, S., Forsuelo, M., Jiang, B., Chueh, W. H., Bazant, M. Z., & Braatz, R. D. (2021). Nonlinear Identifiability Analysis of the Porous Electrode Theory Model of Lithium-Ion Batteries. *Journal of The Electrochemical Society*, 168(9), 090546. DOI: [10.1149/1945-7111/ac26b1](https://doi.org/10.1149/1945-7111/ac26b1)
10. Lakshminarayanan, B., Pritzel, A., & Blundell, C. (2017). Simple and Scalable Predictive Uncertainty Estimation using Deep Ensembles. *NeurIPS 2017*, 30.
11. Sulzer, V., Marquis, S. G., Timms, R., Robinson, M., & Chapman, S. J. (2021). Python Battery Mathematical Modelling (PyBaMM). *Journal of Open Research Software*, 9(1), 14. DOI: [10.5334/jors.309](https://doi.org/10.5334/jors.309)
