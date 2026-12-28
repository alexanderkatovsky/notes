# Predict–Project–Renoise: Sampling Diffusion Models under Hard Constraints

*Notes on Rochman-Sharabi & Louppe, "Predict–Project–Renoise: Sampling Diffusion Models under Hard Constraints".*

*Convention (following the paper / Karras et al. EDM): $x_0 \sim p(x_0)$ is clean data and $x_t = x_0 + \sigma_t \varepsilon$ ($\varepsilon \sim \mathcal{N}(0, I)$) is the noisy state at noise level $\sigma_t$, with reverse sampling running from large noise to $t = 0$. (Note: this reverses the $t \in [0, 1]$ noise-to-data convention used in [DiffusionModels.md](./DiffusionModels.md) and [FlowMatching.md](./FlowMatching.md).)*

---

## Background: Denoising, Score Parameterisation, and Predictor–Corrector Sampling

### 1. Denoiser & Tweedie Plug-in Score

Under the additive-noise schedule $x_t = x_0 + \sigma_t \varepsilon$, a single noise-conditioned denoiser $d_\theta(x_t) \equiv d_\theta(x_t, \sigma_t)$ (suppressing $\sigma_t$ in shorthand) is trained by MSE across noise levels to estimate the clean sample from the noisy input:
$$
\mathcal{L}(\theta) = \mathbb{E}_{x_0 \sim p(x_0),\, x_t \sim p(x_t \mid x_0)}\!\left[\|d_\theta(x_t) - x_0\|^2\right]
$$
Its Bayes-optimal minimiser is the posterior mean $d_\theta^*(x_t) = \mathbb{E}[x_0 \mid x_t]$ (the exact same clean-signal predictor as $f_\theta$ in [AdaptiveFilteringToDiffusionModels.md](./AdaptiveFilteringToDiffusionModels.md)).

By first-order **Tweedie's formula** (derived in [AdaptiveFilteringToDiffusionModels.md](./AdaptiveFilteringToDiffusionModels.md#derivation-of-tweedies-formula)),
$$
\mathbb{E}[x_0 \mid x_t] = x_t + \sigma_t^2 \nabla_{x_t}\log p_t(x_t)
\quad\Longleftrightarrow\quad
s(x_t) := \nabla_{x_t}\log p_t(x_t) = \frac{\mathbb{E}[x_0 \mid x_t] - x_t}{\sigma_t^2}
$$
Following Karras et al. (EDM), we define the **plug-in score** from the trained denoiser:
$$
s_\theta(x_t) := \frac{d_\theta(x_t) - x_t}{\sigma_t^2}
$$

### 2. Predictor–Corrector (PC) Sampling

Discretising the reverse SDE/ODE across finite steps $t + 1 \to t$ ($\sigma_{t+1} \to \sigma_t < \sigma_{t+1}$) causes the empirical sample distribution to drift slightly away from the true marginal $p_t$. Song et al.'s **Predictor–Corrector (PC)** sampler alternates two operations:

#### PREDICT ($\sigma_{t+1} \to \sigma_t$): moving across noise levels
The forward noising process $x(\sigma) = x_0 + \sigma\varepsilon$ has variance $\sigma^2 I$ and infinitesimal increment $d(\sigma^2) = 2\sigma\,d\sigma$, corresponding to the forward Brownian SDE $dx = \sqrt{2\sigma}\,dw_\sigma$ ($f = 0$, $g(\sigma) = \sqrt{2\sigma}$). *(Just as in CFM, since we only care about sampling the clean data endpoint $p(x_0)$, the intermediate path $p_t$—whether VE/EDM with $f = 0$, VP/DDPM with $f = -\tfrac{1}{2}\beta_t x$, or a linear CFM interpolant—is our free design choice, chosen to make forward sampling, training, and reverse steps clean.)* Reversing it yields two canonical predictors:

- **Deterministic predictor (Probability Flow ODE / DDIM):** Substituting $f = 0$, $g^2 = 2\sigma$, and $s_\theta(x) = \frac{d_\theta(x) - x}{\sigma^2}$ into $\frac{dx}{d\sigma} = f - \frac{g^2}{2}s$ gives $\frac{dx}{d\sigma} = -\sigma\,s_\theta(x) = \frac{x - d_\theta(x)}{\sigma}$. One Euler step from $\sigma_{t+1}$ to $\sigma_t$ ($\Delta\sigma = \sigma_t - \sigma_{t+1} < 0$) is
  $$
  \begin{aligned}
  x_t
  &= x_{t+1} + (\sigma_t - \sigma_{t+1})\frac{x_{t+1} - d_\theta(x_{t+1})}{\sigma_{t+1}} \\
  &= \frac{\sigma_t}{\sigma_{t+1}}x_{t+1} + \left(1 - \frac{\sigma_t}{\sigma_{t+1}}\right)d_\theta(x_{t+1})
  = d_\theta(x_{t+1}) + \sigma_t \underbrace{\frac{x_{t+1} - d_\theta(x_{t+1})}{\sigma_{t+1}}}_{\text{inferred noise }\hat{\varepsilon}_{t+1}}
  \end{aligned}
  $$
  It predicts $\hat{x}_0 = d_\theta(x_{t+1})$, reads off the implied noise $\hat{\varepsilon}_{t+1}$, and re-adds that same noise at the smaller scale $\sigma_t$.

- **Stochastic predictor (Reverse SDE / DDPM):** Reversing the SDE doubles the score drift and injects fresh backward noise: $dx = -2\sigma\,s_\theta(x)\,d\sigma + \sqrt{2\sigma}\,d\bar{w}_\sigma$ ($d\sigma < 0$). Discretising over $\Delta(\sigma^2) = \sigma_{t+1}^2 - \sigma_t^2 > 0$ gives
  - *Euler–Maruyama (VE-SDE):* $x_t = x_{t+1} + (\sigma_{t+1}^2 - \sigma_t^2)\,s_\theta(x_{t+1}) + \sqrt{\sigma_{t+1}^2 - \sigma_t^2}\,z$, $z \sim \mathcal{N}(0, I)$.
  - *DDPM posterior step:* uses the exact variance of $p(x_t \mid x_{t+1}, x_0)$ with $x_0$ replaced by $d_\theta(x_{t+1})$, scaling the noise by $\frac{\sigma_t}{\sigma_{t+1}}$ (which approaches $1$ as $\sigma_t \to \sigma_{t+1}$):
    $$
    x_t = x_{t+1} + (\sigma_{t+1}^2 - \sigma_t^2)\,s_\theta(x_{t+1}) + \frac{\sigma_t}{\sigma_{t+1}}\sqrt{\sigma_{t+1}^2 - \sigma_t^2}\,z
    $$

Because the true posterior $p(x_0 \mid x_{t+1})$ is non-Gaussian on curved/multimodal manifolds, taking finite steps with only its mean $d_\theta(x_{t+1})$ accumulates discretisation error, nudging samples off $p_t$.

#### CORRECT (fixed $\sigma_t$, target $p_t$): equilibrating via Langevin MCMC
A corrector applies an MCMC kernel whose **stationary distribution is $p_t$** at fixed noise level $\sigma_t$. In Song et al., this is **overdamped Langevin dynamics** in an auxiliary time $\tau \ge 0$:
$$
dx_\tau = \nabla_x \log p_t(x_\tau)\,d\tau + \sqrt{2}\,dw_\tau
$$
*Stationarity proof (Fokker–Planck):* The evolving density $\rho_\tau$ satisfies $\partial_\tau \rho_\tau = -\nabla \cdot (\rho_\tau \nabla \log p_t) + \Delta \rho_\tau = \nabla \cdot (\nabla \rho_\tau - \rho_\tau \nabla \log p_t)$. Setting $\rho_\tau = p_t$ gives $\nabla p_t - p_t \nabla \log p_t = 0$, so $\partial_\tau p_t = 0$. The uphill score drift and outward Brownian diffusion cancel in exact equilibrium only at $p_t$.

Discretising with step size $\epsilon > 0$ yields the **Langevin CORRECT step**:
$$
x_t \leftarrow x_t + \epsilon\, s_\theta(x_t) + \sqrt{2\epsilon}\, z
= \left(1 - \frac{\epsilon}{\sigma_t^2}\right)x_t + \frac{\epsilon}{\sigma_t^2}\,d_\theta(x_t) + \sqrt{2\epsilon}\, z,
\qquad z \sim \mathcal{N}(0, I)
$$
*(Alternating PREDICT and CORRECT gets the best of both worlds: CORRECT alone mixes exponentially slowly across high energy barriers at small $\sigma_t$, while PREDICT alone accumulates discretisation error across finite steps.)*

### 3. Setup for Hard Constraints (Why PC?)

Under a hard constraint $x_0 \in \mathcal{C}$ (e.g. exact conservation laws, PDE constraints, or exact observations), we want samples at each noise level $t$ to follow the **constrained marginal** $p_t(x_t \mid x_0 \in \mathcal{C})$. Because the pre-trained denoiser $d_\theta$ only gives the *unconstrained* score $s(x_t)$, standard Langevin correction cannot target $p_t(x_t \mid x_0 \in \mathcal{C})$ directly. PPR keeps the PC structure and replaces the Langevin CORRECT step with a **Project–Renoise** corrector kernel targeting the constrained marginal.
