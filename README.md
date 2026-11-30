# Bayesian Calibration of State-Dependent Nanoparticle Transport ODEs (NumPyro)

A differentiable mechanistic modeling and Bayesian inference pipeline built with **JAX**, **NumPyro (NUTS)**, and **ArviZ**. This repository demonstrates how dynamic nanoparticle surface transformations (such as protein corona maturation) alter multi-compartment pharmacokinetics across connected microfluidic tissue-on-chip systems—and how latent kinetic parameters can be calibrated with full uncertainty quantification.

## Mechanistic Model Formulation
The coupled ODE system tracks nanoparticle concentrations across three connected compartments alongside a latent protein corona maturation state $\theta(t) \in [0, 1]$:
- **$C_1(t)$**: Central microfluidic perfusate reservoir
- **$C_2(t)$**: Liver-on-chip compartment (reticuloendothelial clearance)
- **$C_3(t)$**: Target tissue-on-chip compartment
- **$\theta(t)$**: Dynamic protein corona state governing time-varying opsonization clearance $k_{20}(\theta)$ and ligand-shielded target uptake $k_{13}(\theta)$

## Key Technical Features
- **Differentiable ODE Integration:** End-to-end automatic differentiation through `jax.experimental.ode.odeint`.
- **Hamiltonian Monte Carlo (NUTS):** Full posterior inference over kinetic rate constants and latent corona coupling parameters using **NumPyro**.
- **Convergence & Predictive Validation:** Automated $\hat{R}$ and Effective Sample Size (ESS) diagnostics via **ArviZ**, paired with 95% Posterior Predictive Check trajectories.

## Quick Start
```bash
git clone https://github.com
cd Bayesian-ODE-Nanoparticle-Transport-NumPyro
pip install -r requirements.txt
python calibrate_nanoparticle_ode.py
```

## Posterior Predictive Calibration
![Posterior Predictive Transport](posterior_predictive_transport.png)
