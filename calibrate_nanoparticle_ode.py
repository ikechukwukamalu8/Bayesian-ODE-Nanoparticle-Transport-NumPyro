"""
Bayesian Calibration of a State-Dependent 3-Compartment Nanoparticle Transport Model
using JAX and NumPyro (NUTS).

Compartments:
    C1(t): Central microfluidic perfusate concentration
    C2(t): Liver-on-chip concentration (reticuloendothelial clearance)
    C3(t): Target tissue-on-chip concentration
    theta(t): Normalized protein corona maturation state in
"""

import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
from numpyro.infer import MCMC, NUTS, Predictive, init_to_median
import arviz as az
import matplotlib.pyplot as plt


# -------------------------------------------------------------------------
# 1. Mechanistic State-Dependent ODE System (Fast JAX RK4 Solver)
# -------------------------------------------------------------------------
def nanoparticle_ode(state, params):
    """
    Coupled ODEs where dynamic protein corona maturation theta(t) modifies
    vascular permeability and macrophage clearance rates over time.
    """
    C1, C2, C3, theta = state
    k12, k21, k13_base, k31, k20_base, k_corona, alpha_clear, alpha_uptake = params

    # Protein corona maturation saturates toward 1.0
    dtheta_dt = k_corona * (1.0 - theta)

    # Effective rates modulated by dynamic particle surface state
    k20_eff = k20_base * (1.0 + alpha_clear * theta)      # Opsonization increases liver clearance
    k13_eff = k13_base * jnp.exp(-alpha_uptake * theta)   # Corona shields ligand, reducing target uptake

    # Mass-balance transport equations across connected tissue chips
    dC1_dt = -k12 * C1 + k21 * C2 - k13_eff * C1 + k31 * C3
    dC2_dt = k12 * C1 - (k21 + k20_eff) * C2
    dC3_dt = k13_eff * C1 - k31 * C3

    return jnp.array([dC1_dt, dC2_dt, dC3_dt, dtheta_dt])


def simulate_system(ts, params, y0=jnp.array([100.0, 0.0, 0.0, 0.0]), substeps=6):
    """Differentiable fixed-step RK4 solver compiled via jax.lax.scan."""
    def step_fn(state, dt_pair):
        t0, t1 = dt_pair
        h = (t1 - t0) / substeps

        def substep(s, _):
            k1 = nanoparticle_ode(s, params)
            k2 = nanoparticle_ode(s + 0.5 * h * k1, params)
            k3 = nanoparticle_ode(s + 0.5 * h * k2, params)
            k4 = nanoparticle_ode(s + h * k3, params)
            return s + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4), None

        next_state, _ = jax.lax.scan(substep, state, None, length=substeps)
        return next_state, next_state

    _, traj_rest = jax.lax.scan(step_fn, y0, (ts[:-1], ts[1:]))
    return jnp.vstack([y0[None, :], traj_rest])


# -------------------------------------------------------------------------
# 2. Generate Synthetic Microfluidic Chip Readouts (Ground Truth + Noise)
# -------------------------------------------------------------------------
def generate_synthetic_data(seed=42):
    rng = np.random.default_rng(seed)
    ts = jnp.linspace(0.0, 24.0, 25)  # 24-hour organ-on-chip experiment

    true_params = jnp.array([
        0.35,  # k12: Perfusate -> Liver transfer (1/h)
        0.15,  # k21: Liver -> Perfusate efflux (1/h)
        0.25,  # k13_base: Baseline Perfusate -> Target uptake (1/h)
        0.08,  # k31: Target -> Perfusate efflux (1/h)
        0.12,  # k20_base: Baseline liver clearance (1/h)
        0.30,  # k_corona: Protein corona formation rate (1/h)
        1.20,  # alpha_clear: Opsonization clearance amplification factor
        0.85,  # alpha_uptake: Corona targeting-shielding factor
    ])

    clean_traj = simulate_system(ts, true_params)

    # Observe compartments C1, C2, C3 (theta is latent/unobserved)
    sigma_obs = 2.0
    y_obs = np.maximum(0.0, np.array(clean_traj[:, :3]) + rng.normal(0, sigma_obs, size=(len(ts), 3)))
    return ts, jnp.array(y_obs), true_params


# -------------------------------------------------------------------------
# 3. NumPyro Probabilistic Model (Bayesian Calibration)
# -------------------------------------------------------------------------
def bayesian_transport_model(ts, y_obs=None):
    k12 = numpyro.sample("k12", dist.LogNormal(jnp.log(0.30), 0.35))
    k21 = numpyro.sample("k21", dist.LogNormal(jnp.log(0.15), 0.35))
    k13_base = numpyro.sample("k13_base", dist.LogNormal(jnp.log(0.25), 0.35))
    k31 = numpyro.sample("k31", dist.LogNormal(jnp.log(0.10), 0.35))
    k20_base = numpyro.sample("k20_base", dist.LogNormal(jnp.log(0.15), 0.35))

    k_corona = numpyro.sample("k_corona", dist.LogNormal(jnp.log(0.25), 0.35))
    alpha_clear = numpyro.sample("alpha_clear", dist.HalfNormal(1.5))
    alpha_uptake = numpyro.sample("alpha_uptake", dist.HalfNormal(1.5))
    sigma = numpyro.sample("sigma", dist.HalfNormal(4.0))

    params = jnp.array([k12, k21, k13_base, k31, k20_base, k_corona, alpha_clear, alpha_uptake])
    traj = simulate_system(ts, params)
    mean_conc = traj[:, :3]

    numpyro.sample("obs", dist.Normal(mean_conc, sigma), obs=y_obs)


# -------------------------------------------------------------------------
# 4. Run Vectorized NUTS Inference, Diagnostics & Posterior Predictive Check
# -------------------------------------------------------------------------
def main():
    ts, y_obs, _ = generate_synthetic_data()

    kernel = NUTS(
        bayesian_transport_model,
        target_accept_prob=0.80,
        max_tree_depth=6,
        init_strategy=init_to_median(num_samples=20)
    )
    mcmc = MCMC(
        kernel,
        num_warmup=300,
        num_samples=600,
        num_chains=2,
        chain_method="vectorized",
        progress_bar=True
    )
    mcmc.run(jax.random.PRNGKey(0), ts=ts, y_obs=y_obs)

    # Print MCMC Convergence Diagnostics (R-hat and Effective Sample Size)
    idata = az.from_numpyro(mcmc)
    summary = az.summary(
        idata,
        var_names=["k12", "k21", "k13_base", "k31", "k20_base", "k_corona", "alpha_clear", "alpha_uptake", "sigma"]
    )
    print("\n=== MCMC Posterior Summary & Convergence Diagnostics ===")
    print(summary[["mean", "sd", "hdi_3%", "hdi_97%", "ess_bulk", "r_hat"]])

    # Posterior Predictive Simulation
    posterior_samples = mcmc.get_samples()
    ppc = Predictive(bayesian_transport_model, posterior_samples)(jax.random.PRNGKey(1), ts=ts)
    y_ppc = np.array(ppc["obs"])

    # Plot Posterior Predictive Fit with 95% Credible Intervals
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), dpi=150)
    labels = ["C1: Perfusate Reservoir", "C2: Liver-on-Chip", "C3: Target Tissue-on-Chip"]
    colors = ["#1f77b4", "#d62728", "#2ca02c"]

    for i, ax in enumerate(axes):
        mean_pred = y_ppc[:, :, i].mean(axis=0)
        low, high = np.percentile(y_ppc[:, :, i], [2.5, 97.5], axis=0)

        ax.fill_between(ts, low, high, color=colors[i], alpha=0.25, label="95% Posterior Predictive CI")
        ax.plot(ts, mean_pred, color=colors[i], lw=2, label="Posterior Mean Trajectory")
        ax.scatter(ts, y_obs[:, i], color="black", s=22, alpha=0.75, label="Observed Chip Data")
        ax.set_title(labels[i], fontsize=11, fontweight="bold")
        ax.set_xlabel("Time (hours)")
        ax.set_ylabel("Concentration (a.u.)")
        ax.grid(alpha=0.3)
        if i == 0:
            ax.legend(fontsize=8.5)

    plt.tight_layout()
    plt.savefig("posterior_predictive_transport.png")
    print("\nSaved posterior predictive plot to posterior_predictive_transport.png")


if __name__ == "__main__":
    main()
