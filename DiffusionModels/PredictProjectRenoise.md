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

- **Deterministic predictor (Probability Flow ODE / DDIM):**
  *Derivation via Fokker–Planck $\to$ continuity equation:* For a general forward SDE $dx = f(x, t)\,dt + g(t)\,dw_t$ (with $t$ increasing from clean data to noise; in EDM we simply take $t \equiv \sigma$ directly), the marginal density $p_t(x)$ obeys the Fokker–Planck equation. Using $\nabla_x p_t = p_t\,\nabla_x \log p_t = p_t\,s$ turns the Laplacian into a divergence of a probability flux:
  $$
  \frac{\partial p_t}{\partial t}
  = -\nabla_x \cdot (f\,p_t) + \frac{g^2}{2}\,\nabla_x \cdot (\nabla_x p_t)
  = -\nabla_x \cdot \!\left[\left(f - \frac{g^2}{2}\,s\right) p_t\right]
  $$
  Matching against the deterministic continuity equation $\partial_t p_t + \nabla_x \cdot (u_t\,p_t) = 0$ ([DiffusionModels.md](./DiffusionModels.md#continuous-normalising-flows-cnfs)) yields the **Probability Flow ODE** sharing the exact same marginals $p_t$:
  $$
  \frac{dx}{dt} = f(x, t) - \frac{g(t)^2}{2}\,s(x, t)
  $$
  *(Physically, forward diffusion spreads mass downhill via Fick's law $-\frac{g^2}{2}\nabla p_t = (-\frac{g^2}{2}s)p_t$; integrating backward with $d\sigma < 0$ flips the sign so particles move uphill along $+s$ back onto the manifold.)*

  Substituting EDM's $t \equiv \sigma$, $f = 0$, $g^2 = 2\sigma$, and $s_\theta(x) = \frac{d_\theta(x) - x}{\sigma^2}$ gives $\frac{dx}{d\sigma} = -\sigma\,s_\theta(x) = \frac{x - d_\theta(x)}{\sigma}$. One Euler step from $\sigma_{t+1}$ to $\sigma_t$ ($\Delta\sigma = \sigma_t - \sigma_{t+1} < 0$) is
  $$
  \begin{aligned}
  x_t
  &= x_{t+1} + (\sigma_t - \sigma_{t+1})\frac{x_{t+1} - d_\theta(x_{t+1})}{\sigma_{t+1}} \\
  &= \frac{\sigma_t}{\sigma_{t+1}}x_{t+1} + \left(1 - \frac{\sigma_t}{\sigma_{t+1}}\right)d_\theta(x_{t+1})
  = d_\theta(x_{t+1}) + \sigma_t \underbrace{\frac{x_{t+1} - d_\theta(x_{t+1})}{\sigma_{t+1}}}_{\text{inferred noise }\hat{\varepsilon}_{t+1}}
  \end{aligned}
  $$
  It predicts $\hat{x}_0 = d_\theta(x_{t+1})$, reads off the implied noise $\hat{\varepsilon}_{t+1}$, and re-adds that same noise at the smaller scale $\sigma_t$. *(Higher-order ODE solvers such as Heun/RK2 or DPM-Solver++ reuse this same single denoiser $d_\theta$ at multiple points to reduce discretisation error, though PPR itself is agnostic to which predictor is plugged in.)*

- **Stochastic predictor (Reverse SDE / DDPM):** Reversing the SDE doubles the score drift and injects fresh backward noise: $dx = -2\sigma\,s_\theta(x)\,d\sigma + \sqrt{2\sigma}\,d\bar{w}_\sigma$ ($d\sigma < 0$). Discretising over $\Delta(\sigma^2) = \sigma_{t+1}^2 - \sigma_t^2 > 0$ gives
  - *Euler–Maruyama (VE-SDE):* $x_t = x_{t+1} + (\sigma_{t+1}^2 - \sigma_t^2)\,s_\theta(x_{t+1}) + \sqrt{\sigma_{t+1}^2 - \sigma_t^2}\,z$, $z \sim \mathcal{N}(0, I)$.
  - *DDPM posterior step:* uses the exact variance of $p(x_t \mid x_{t+1}, x_0)$ with $x_0$ replaced by $d_\theta(x_{t+1})$, scaling the noise by $\frac{\sigma_t}{\sigma_{t+1}}$ (which approaches $1$ as $\sigma_t \to \sigma_{t+1}$):
    $$
    x_t = x_{t+1} + (\sigma_{t+1}^2 - \sigma_t^2)\,s_\theta(x_{t+1}) + \frac{\sigma_t}{\sigma_{t+1}}\sqrt{\sigma_{t+1}^2 - \sigma_t^2}\,z
    $$

Because the true posterior $p(x_0 \mid x_{t+1})$ is non-Gaussian on curved/multimodal manifolds, taking finite steps with only its mean $d_\theta(x_{t+1})$ drops $O((\Delta\sigma)^2)$ higher-moment terms per step—accumulating $O(\Delta\sigma)$ discretisation error (which would vanish as $\Delta\sigma \to 0$ for an exact denoiser, though finite-data/capacity error in $d_\theta$ and distribution shift remain). Thus after PREDICT moves $t + 1 \to t$, the sample's actual distribution $\rho_0$ has drifted slightly away from the **true exact Fokker–Planck marginal** $p_t$ of the forward process $x_t = x_0 + \sigma_t\varepsilon$.

#### CORRECT (fixed $\sigma_t$, target $p_t$): equilibrating via Langevin MCMC
A corrector freezes the outer noise level $t$ (holding the exact target $p_t$ fixed) and initializes an inner MCMC clock $\tau = 0$ at the predicted state $x_{\tau = 0} := x_t^{\text{pred}} \sim \rho_0$. It then evolves $x_\tau$ via an MCMC kernel whose **stationary distribution is $p_t$**—in Song et al., **overdamped Langevin dynamics**:
$$
dx_\tau = \nabla_x \log p_t(x_\tau)\,d\tau + \sqrt{2}\,dw_\tau
$$
*Where it comes from:* Physically, it is the high-friction (negligible-inertia, $m\ddot{x} \approx 0$) limit of a Brownian particle $m\ddot{x} = -\nabla U - \gamma\dot{x} + \sqrt{2\gamma k_B T}\,\dot{w}_\tau$ in potential $U(x) = -\log p_t(x)$ (with $\gamma = k_B T = 1$, so equilibrium is the Boltzmann law $p_t \propto e^{-U}$ and the intractable normaliser $Z$ drops out). Equivalently, from Fokker–Planck, asking for an SDE $dx_\tau = b(x_\tau)\,d\tau + \sqrt{2}\,dw_\tau$ with zero probability flux at $p_t$ (**detailed balance**, $\nabla p_t - b\,p_t = 0$) forces $b(x) = \frac{\nabla p_t}{p_t} = \nabla_x \log p_t$—the **exact same log-derivative identity** $\nabla p_t = p_t \nabla\log p_t$ that produces the Probability Flow ODE and Reverse SDE.

*Stationarity & KL-contraction proof (Fokker–Planck):*
1. Differentiate $\mathrm{KL}(\rho_\tau \,\|\, p_t) = \int \rho_\tau \log(\rho_\tau / p_t)\,dx$ in $\tau$ (holding $p_t$ fixed):
   $$
   \frac{d}{d\tau}\mathrm{KL}(\rho_\tau \,\|\, p_t)
   = \int \left[\frac{\partial \rho_\tau}{\partial \tau}\log\frac{\rho_\tau}{p_t} + \rho_\tau \cdot \frac{1}{\rho_\tau}\frac{\partial \rho_\tau}{\partial \tau}\right] dx
   = \int \log\frac{\rho_\tau}{p_t}\,\frac{\partial \rho_\tau}{\partial \tau}\,dx + \underbrace{\frac{d}{d\tau}\int \rho_\tau\,dx}_{=\,0}
   $$
2. Rewrite Fokker–Planck for $dx_\tau = \nabla\log p_t\,d\tau + \sqrt{2}\,dw_\tau$ using $\nabla\rho_\tau = \rho_\tau\nabla\log\rho_\tau$:
   $$
   \frac{\partial \rho_\tau}{\partial \tau}
   = -\nabla \cdot (\rho_\tau \nabla\log p_t) + \nabla \cdot (\nabla\rho_\tau)
   = \nabla \cdot \bigl(\rho_\tau(\nabla\log\rho_\tau - \nabla\log p_t)\bigr)
   = \nabla \cdot \!\left(\rho_\tau \nabla\log\frac{\rho_\tau}{p_t}\right)
   $$
   Setting $\rho_\tau = p_t$ gives $\partial_\tau p_t = 0$ (exact stationarity).
3. Substitute into Step 1 and integrate by parts ($\int f\,(\nabla \cdot F)\,dx = -\int \langle\nabla f, F\rangle\,dx$, boundary terms vanishing as $\|x\| \to \infty$):
   $$
   \frac{d}{d\tau}\mathrm{KL}(\rho_\tau \,\|\, p_t)
   = \int \log\frac{\rho_\tau}{p_t}\;\nabla \cdot \!\left(\rho_\tau \nabla\log\frac{\rho_\tau}{p_t}\right) dx
   = -\int_{\mathbb{R}^d} \rho_\tau(x)\left\|\nabla\log\frac{\rho_\tau(x)}{p_t(x)}\right\|^2 dx \;\le\; 0
   $$
4. *Strict decay to $p_t$:* Equality holds iff $\nabla\log(\rho_\tau / p_t) \equiv 0$, i.e. $\rho_\tau / p_t = C$ (on connected support); integrating over $\mathbb{R}^d$ forces $C = 1$, so $\rho_\tau = p_t$. *(Analogous to the heat equation $\partial_\tau u = \Delta u$, flattening the ratio $\rho_\tau / p_t$ toward $1$.)*

*Contrast with deterministic ODEs:* For any **fixed** invertible map $\phi$ pushing both $\rho_0$ and $q_0$ forward, the Jacobian determinant cancels in $\frac{([\phi]_\#\rho_0)(\phi(x))}{([\phi]_\# q_0)(\phi(x))} = \frac{\rho_0(x)}{q_0(x)}$, so $\mathrm{KL}([\phi]_\#\rho_0 \,\|\, [\phi]_\# q_0) = \mathrm{KL}(\rho_0 \,\|\, q_0)$—the Probability Flow ODE cannot reduce past KL error. Langevin *does* imply a deterministic ODE $\frac{dx_\tau}{d\tau} = \nabla\log p_t(x_\tau) - \nabla\log\rho_\tau(x_\tau)$ that reduces KL (it is density-dependent and moves $\rho_\tau$ while $p_t$ stays fixed), but it cannot be run deterministically because the drifted score $\nabla\log\rho_\tau$ is unknown; Brownian noise $\sqrt{2}\,dw_\tau$ supplies the $-\nabla\log\rho_\tau$ diffusive force automatically.

*Role in practice:* Langevin never computes the density $p_t(x)$—it provides **efficient local sampling/relaxation toward $p_t$ near $x_t$**. Globally (from scratch at small $\sigma_t$), it mixes exponentially slowly across low-density barriers between modes; locally after PREDICT, a few cheap steps relax discretisation drift back onto $p_t$.

Discretising in $\tau$ with step size $\epsilon > 0$ yields the nested PC loop at each outer step $t$:
1. **PREDICT ($t + 1 \to t$):** Compute $x_t^{\text{pred}}$ from $x_{t+1}$ via one ODE/SDE step (actual law $\rho_0 \neq p_t$).
2. **Initialize inner clock:** Set $x_{\tau = 0} := x_t^{\text{pred}}$ with $\sigma_t$ held fixed.
3. **CORRECT ($\tau: 0 \to M\epsilon$):** Run $M$ Langevin steps to drive $\rho_0 \to \rho_{M\epsilon} \approx p_t$:
   $$
   x_{\tau + \epsilon} = x_\tau + \epsilon\, s_\theta(x_\tau, \sigma_t) + \sqrt{2\epsilon}\, z
   = \left(1 - \frac{\epsilon}{\sigma_t^2}\right)x_\tau + \frac{\epsilon}{\sigma_t^2}\,d_\theta(x_\tau, \sigma_t) + \sqrt{2\epsilon}\, z,
   \qquad z \sim \mathcal{N}(0, I)
   $$
4. **Hand off:** Set $x_t := x_{\tau = M\epsilon}$ and proceed to the next PREDICT step $t \to t - 1$.

*(In practice, because training objectives at each $\sigma_t$ are decoupled, running Langevin with $s_\theta(\cdot, \sigma_t)$ and small finite $\epsilon$ wipes out accumulated historical discretisation and score errors from earlier steps $\sigma_T \to \sigma_{t+1}$, leaving only the local error of $s_\theta$ at the current $\sigma_t$ plus an $O(\epsilon)$ ULA bias.)*

*Unification ($\text{Reverse SDE} = \text{Reverse ODE} + \text{Langevin}$):* In reverse time $d\bar{t} = -dt > 0$, adding instantaneous Langevin dynamics at rate $\lambda = \frac{g^2}{2}$ (which leaves $p_t$ unchanged) to the Reverse Probability Flow ODE recovers Anderson's Reverse SDE:
$$
\underbrace{\left(-f + \frac{g^2}{2}s_t\right)d\bar{t}}_{\text{Reverse ODE (pure transport)}}
\;+\;
\underbrace{\frac{g^2}{2}s_t\,d\bar{t} + g\,d\bar{w}}_{\text{Langevin at rate } g^2/2 \text{ (KL contraction)}}
\;=\;
\left(-f + g^2 s_t\right)d\bar{t} + g\,d\bar{w}
$$
Predictor–Corrector simply decouples transport (PREDICT) from KL contraction (CORRECT) so extra discrete corrector steps can be run at each noise level $\sigma_t$. *(CORRECT alone mixes exponentially slowly across high energy barriers at small $\sigma_t$, while PREDICT alone accumulates discretisation error across finite steps.)*

### 3. Setup for Hard Constraints (Why PC?)

Under a hard constraint $x_0 \in \mathcal{C}$ (e.g. exact conservation laws, PDE constraints, or exact observations), we want samples at each noise level $t$ to follow the **constrained marginal** $p_t^{\mathcal{C}}(x_t) := p_t(x_t \mid x_0 \in \mathcal{C})$. Because the pre-trained denoiser $d_\theta$ only gives the *unconstrained* score $s(x_t)$, standard Langevin correction cannot target $p_t^{\mathcal{C}}$ directly. PPR keeps the PC structure and replaces the Langevin CORRECT step with a **Project–Renoise** corrector kernel targeting $p_t^{\mathcal{C}}$.

---

## Proposition 3.1: The Ideal Constrained Corrector Kernel

### 1. Constrained Target Distributions

Restrict the clean data distribution $p(x_0)$ to the constraint set $\mathcal{C}$ and apply the exact same forward Gaussian noising kernel $p(x_t \mid x_0) = \mathcal{N}(x_t;\, x_0, \sigma_t^2 I)$:
- **Constrained clean distribution:** $p_{\mathcal{C}}(x_0) \propto p(x_0)\,\mathbb{1}_{\mathcal{C}}(x_0)$
- **Constrained joint distribution** of a feasible clean sample $x_0 \in \mathcal{C}$ and its noisy version $x_t = x_0 + \sigma_t\varepsilon$:
  $$
  p_{\mathcal{C}}(x_0, x_t) = p_{\mathcal{C}}(x_0)\,p(x_t \mid x_0) = p_t^{\mathcal{C}}(x_t)\,p_{\mathcal{C}}(x_0 \mid x_t)
  $$
- **Constrained marginal at noise level $\sigma_t$:**
  $$
  p_t^{\mathcal{C}}(x_t) := \int_{\mathcal{C}} p(x_t \mid x_0)\,p_{\mathcal{C}}(x_0)\,dx_0
  $$
- **Constrained posterior:** By Bayes' rule, this is the unconstrained posterior restricted to $\mathcal{C}$:
  $$
  p_{\mathcal{C}}(x_0 \mid x_t) = \frac{p(x_t \mid x_0)\,p_{\mathcal{C}}(x_0)}{p_t^{\mathcal{C}}(x_t)} = \frac{p(x_0 \mid x_t)\,\mathbb{1}_{\mathcal{C}}(x_0)}{\mathbb{P}(x_0 \in \mathcal{C} \mid x_t)}
  $$

### 2. Statement: Two-Step Gibbs Corrector Kernel $K_t$

At a fixed noise level $\sigma_t > 0$, define the **ideal corrector kernel** $K_t(x_t' \mid x_t)$ as a two-step conditional resampling transition:
1. **Constrained denoise:** Sample a clean feasible point $x_0 \sim p_{\mathcal{C}}(x_0 \mid x_t)$ ($x_0 \in \mathcal{C}$).
2. **Renoise:** Add fresh Gaussian noise via the forward kernel $x_t' \sim p(x_t' \mid x_0) = \mathcal{N}(x_0, \sigma_t^2 I)$.

Marginalising out the intermediate $x_0$ yields the transition kernel
$$
K_t(x_t' \mid x_t) = \int_{\mathcal{C}} p(x_t' \mid x_0)\,p_{\mathcal{C}}(x_0 \mid x_t)\,dx_0
$$
Applied to any density $q$, $K_t$ acts as the integral operator $(K_t q)(x_t') := \int_{\mathbb{R}^d} K_t(x_t' \mid x_t)\,q(x_t)\,dx_t$ (the continuous-space analogue of matrix–vector multiplication), and $(K_t)^M q$ denotes $M$-fold composition—the marginal density after $M$ transitions of the chain starting from $x_t^{(0)} \sim q$.

**Proposition 3.1:** $p_t^{\mathcal{C}}$ is the **unique stationary distribution** of $K_t$ ($K_t p_t^{\mathcal{C}} = p_t^{\mathcal{C}}$), and for any initial distribution $q$ (e.g. a drifted/unconstrained post-PREDICT state $\rho_0$), iterating $K_t$ converges to $p_t^{\mathcal{C}}$:
$$
(K_t)^M q \longrightarrow p_t^{\mathcal{C}} \qquad \text{as } M \to \infty
$$

### 3. Proof

- **Stationarity (via detailed balance):** For fixed $(x_t, x_t')$, multiply $K_t(x_t' \mid x_t)$ **pointwise** by the scalar $p_t^{\mathcal{C}}(x_t)$ (which slides inside the single $x_0$-integral) and apply Bayes' rule $p_{\mathcal{C}}(x_0 \mid x_t)\,p_t^{\mathcal{C}}(x_t) = p(x_t \mid x_0)\,p_{\mathcal{C}}(x_0)$:
  $$
  p_t^{\mathcal{C}}(x_t)\,K_t(x_t' \mid x_t)
  = \int_{\mathcal{C}} p(x_t' \mid x_0)\,p(x_t \mid x_0)\,p_{\mathcal{C}}(x_0)\,dx_0
  $$
  The right-hand side is the joint density of **two independent noisy copies** ($x_t = x_0 + \sigma_t\varepsilon_1$, $x_t' = x_0 + \sigma_t\varepsilon_2$) of the same clean sample $x_0 \sim p_{\mathcal{C}}(x_0)$, so it is manifestly symmetric in $(x_t, x_t')$—giving exact detailed balance: $p_t^{\mathcal{C}}(x_t)\,K_t(x_t' \mid x_t) = p_t^{\mathcal{C}}(x_t')\,K_t(x_t \mid x_t')$. Now integrating over $x_t$ to apply the operator $K_t$:
  $$
  (K_t p_t^{\mathcal{C}})(x_t')
  = \int_{\mathbb{R}^d} K_t(x_t' \mid x_t)\,p_t^{\mathcal{C}}(x_t)\,dx_t
  = p_t^{\mathcal{C}}(x_t')\underbrace{\int_{\mathbb{R}^d} K_t(x_t \mid x_t')\,dx_t}_{=\,1}
  = p_t^{\mathcal{C}}(x_t')
  $$
  *(Intuitively, $K_t$ is a **2-step Gibbs sampler** on the joint $p_{\mathcal{C}}(x_0, x_t)$: if $x_t \sim p_t^{\mathcal{C}}$, then $x_0 \sim p_{\mathcal{C}}(x_0 \mid x_t)$ has marginal $p_{\mathcal{C}}(x_0)$, and renoising $x_t' \sim p(x_t' \mid x_0)$ returns $x_t' \sim p_t^{\mathcal{C}}$.)*

- **Uniqueness & convergence:** Because $\sigma_t > 0$, the Gaussian renoising density $p(x_t' \mid x_0) = \mathcal{N}(x_t';\, x_0, \sigma_t^2 I)$ is strictly positive everywhere on $\mathbb{R}^d$. Hence $K_t(x_t' \mid x_t) > 0$ for all $x_t, x_t' \in \mathbb{R}^d$, making the Markov chain irreducible and aperiodic (every region can reach every other in one step). Thus $p_t^{\mathcal{C}}$ is the unique stationary distribution and $(K_t)^M q \to p_t^{\mathcal{C}}$ from any starting law $q$ (strictly contracting $\mathrm{KL}((K_t)^M q \,\|\, p_t^{\mathcal{C}})$ at each step).

### 4. Bridge to Practical PPR

Unlike Langevin correction, $K_t$ **never requires the unknown constrained score $\nabla_{x_t}\log p_t^{\mathcal{C}}(x_t)$**. However, Step 1—exact sampling from $p_{\mathcal{C}}(x_0 \mid x_t)$—is still intractable when we only have a pre-trained unconstrained denoiser $d_\theta(x_t) \approx \mathbb{E}[x_0 \mid x_t]$. Practical **PPR** approximates $K_t$ by:
- Replacing the exact draw $x_0 \sim p_{\mathcal{C}}(x_0 \mid x_t)$ with a **PROJECT** step (using $d_\theta$ and projection onto $\mathcal{C}$),
- Keeping Step 2 (**RENOISE**: $x_t' = \hat{x}_0^{\mathcal{C}} + \sigma_t\varepsilon$) **exact**, and
- Iterating **Project–Renoise** $M$ times at each fixed noise level $\sigma_t$ as the new CORRECT step.

---

## Practical PPR: Defining PROJECT ($\Pi_d$)

Let $\mathcal{S} := \operatorname{supp}(p(x_0))$ denote the support of the clean data distribution (the data manifold), and represent the hard constraint set as the zero-level set of a nonnegative, differentiable **constraint violation** function $c: \mathbb{R}^d \to \mathbb{R}_{\ge 0}$ (e.g. $c(x_0) = \|h(x_0)\|^2$ for equality constraints $h(x_0) = 0$, or $\|\max(0, g(x_0))\|^2$ for inequalities $g(x_0) \le 0$):
$$
\mathcal{C} = \{x_0 \in \mathbb{R}^d : c(x_0) = 0\}
$$
The target support of $p_{\mathcal{C}}(x_0)$ is the intersection **$\mathcal{C} \cap \mathcal{S}$** (states that are both feasible and realistic).

### Three routes to enforce feasibility (and why Routes 1 & 2 fail)

1. **Minimise $c(x_t)$ w.r.t. $x_t$ directly:** Fails because constraints are defined on clean data, while noisy states $x_t \notin \mathcal{S}$ almost surely, making $c(x_t)$ ill-conditioned or undefined.
2. **Compute $x_0 = d_\theta(x_t)$ and minimise $c(x_0)$ w.r.t. $x_0$ directly:** Evaluates $c$ in clean space, but the optimiser knows nothing about $\mathcal{S}$, so stepping along $-\nabla c$ can push $x_0$ into $\mathcal{C} \setminus \mathcal{S}$ (where $p(x_0) = 0$), creating unphysical artifacts and discontinuities:
   - *2D toy geometry:* Suppose realistic data lies on the diagonal $\mathcal{S} = \{x_0^{(2)} = x_0^{(1)}\}$ and the constraint is the vertical line $\mathcal{C} = \{x_0^{(1)} = 1\}$ ($c(x_0) = (x_0^{(1)} - 1)^2$), so $\mathcal{S} \cap \mathcal{C} = \{(1, 1)\}$. Starting from $d_\theta(x_t) = (0, 0) \in \mathcal{S}$, $\nabla_{x_0} c$ is purely horizontal, sliding $(0, 0) \to (1, 0) \in \mathcal{C} \setminus \mathcal{S}$.
   - *Physical fields / discontinuities:* For a smooth 2D weather or PDE field with exact observations $c(x_0) = \sum_{i \in \Omega}(x_0[i] - y_i)^2$ at stations $i \in \Omega$, $\frac{\partial c}{\partial x_0[j]} = 0$ for all unobserved cells $j \notin \Omega$. Minimising $c(x_0)$ directly overwrites *only* the observed cells $i \in \Omega$ and leaves neighbors untouched—punching sharp spike/seam discontinuities into the field. (At small $\sigma_t$, RENOISE's noise ball is too small to heal these artifacts, and at $\sigma_0 = 0$ no renoising remains.)
3. **PPR — project *through* the denoiser ($\Pi_d$):** Optimise the **noisy input $x$** (initialized at $x = x_t$ and solved with a local optimiser such as **L-BFGS** or Adam) so that its **denoised prediction** satisfies the constraint:
   $$
   x^* = \Pi_d(x_t) \in \arg\min_{x}\; c\bigl(d_\theta(x, \sigma_t)\bigr) \qquad (\text{initialized at } x = x_t)
   $$
   This yields the feasible clean estimate $\hat{x}_0^{\mathcal{C}} := d_\theta(x^*, \sigma_t) \in \mathcal{C}$, which is then passed straight to **RENOISE**:
   $$
   x_t' = d_\theta(x^*, \sigma_t) + \sigma_t\varepsilon, \qquad \varepsilon \sim \mathcal{N}(0, I)
   $$
   *(Initializing a local optimiser at $x_t$ and stopping once $c(d_\theta(x)) \le \text{tol}$ implicitly keeps $x^*$ near $x_t$, serving as a tractable point-estimate approximation to sampling $x_0 \sim p_{\mathcal{C}}(x_0 \mid x_t)$ in Proposition 3.1.)*

### Why projecting through $d_\theta$ stays on $\mathcal{C} \cap \mathcal{S}$ (Tweedie connection)
Because $d_\theta$ is trained to output elements of $\mathcal{S}$, $d_\theta(x^*, \sigma_t)$ stays anchored to the data manifold (in the 2D diagonal example, varying $x_t$ slides $d_\theta(x_t)$ *along* the diagonal from $(0, 0) \to (1, 1) \in \mathcal{S} \cap \mathcal{C}$). More precisely, by the chain rule and second-order Tweedie's formula ([AdaptiveFilteringToDiffusionModels.md](./AdaptiveFilteringToDiffusionModels.md#derivation-of-tweedies-formula)):
$$
\nabla_x\,c\bigl(d_\theta(x, \sigma_t)\bigr)
= \bigl(\nabla_x d_\theta(x, \sigma_t)\bigr)^\top \nabla c\bigl(d_\theta(x, \sigma_t)\bigr)
\;\approx\; \frac{1}{\sigma_t^2}\,\mathrm{Cov}(x_0 \mid x)\,\nabla c\bigl(d_\theta(x, \sigma_t)\bigr)
$$
The matrix $\nabla_x d_\theta \approx \frac{1}{\sigma_t^2}\mathrm{Cov}(x_0 \mid x)$ acts directly as a **(soft) projection onto the local tangent space $T\mathcal{S}$**. Locally approximating $\mathcal{S}$ near $d_\theta(x)$ with variance $\tau_j^2 > 0$ along tangent directions $v_\parallel \in T\mathcal{S}$ and variance $0$ along normal directions $v_\perp \perp T\mathcal{S}$, Gaussian posterior precisions add ($\tau_j^{-2} + \sigma_t^{-2}$), giving eigenvalues
$$
\frac{1}{\sigma_t^2}\mathrm{Cov}(x_0 \mid x)\,v_\perp = 0,
\qquad
\frac{1}{\sigma_t^2}\mathrm{Cov}(x_0 \mid x)\,v_\parallel = \frac{\tau_j^2}{\tau_j^2 + \sigma_t^2}\,v_\parallel
$$
- At small noise ($\sigma_t \ll \tau_j$), every tangent eigenvalue approaches $1$ while every normal eigenvalue is $0$, so $\frac{1}{\sigma_t^2}\mathrm{Cov}(x_0 \mid x) \to P_{T\mathcal{S}}$ (the **exact orthogonal projector onto $T\mathcal{S}$**).
- At moderate/large noise ($\sigma_t \sim \tau_j$), it is a **Wiener-weighted soft tangent projector**, passing coarse high-variance directions ($\tau_j \gg \sigma_t$) with weight $\approx 1$, damping fine-scale directions, and nulling off-manifold components. *(This is the exact same adaptive filter matrix $W$ studied in [AdaptiveFilteringToDiffusionModels.md](./AdaptiveFilteringToDiffusionModels.md).)*

For the station-observation constraint $c(x_0) = \sum_{i \in \Omega}(x_0[i] - y_i)^2$ (with observed stations $i \in \Omega$ and **any** grid cell $j \in \{1, \dots, d\}$—including unobserved cells $j \notin \Omega$), expanding the chain rule gives
$$
\frac{\partial\,c(d_\theta(x_t))}{\partial x_t[j]}
= \sum_{k=1}^{d} \underbrace{\frac{\partial d_\theta(x_t)[k]}{\partial x_t[j]}}_{\approx\,\frac{1}{\sigma_t^2}\mathrm{Cov}(x_0[j],\, x_0[k] \mid x_t)} \cdot \underbrace{\frac{\partial c}{\partial x_0[k]}}_{=\,2(d_\theta(x_t)[k] - y_k)\,\mathbb{1}_{k \in \Omega}}
\;\approx\; \frac{2}{\sigma_t^2}\sum_{i \in \Omega} \mathrm{Cov}\bigl(x_0[j],\, x_0[i] \mid x_t\bigr)\,\bigl(d_\theta(x_t)[i] - y_i\bigr)
$$
Because $\frac{\partial c}{\partial x_0[k]} = 0$ for $k \notin \Omega$, the sum collapses to $i \in \Omega$—yet unobserved cells $j \notin \Omega$ still receive nonzero gradient whenever they correlate with an observed station $i \in \Omega$, propagating local constraint information smoothly across the entire field within $\mathcal{C} \cap \mathcal{S}$ (unlike Route 2, where unobserved cells get zero gradient and never move).

In geometric and statistical terms, at every iteration of the **PROJECT** optimiser (L-BFGS / Adam):
- **Continual tangent projection:** Reverse-mode autodiff (a single VJP pass through $c \circ d_\theta$, never forming the $d \times d$ matrix) multiplies the sparse, jagged station-error vector $e_i = 2(d_\theta(x)[i] - y_i)\,\mathbb{1}_{i \in \Omega}$ by $(\nabla_x d_\theta)^\top \approx \frac{1}{\sigma_t^2}\mathrm{Cov}(x_0 \mid x)$, continually (soft-)projecting $e$ onto the local tangent space $T_{d_\theta(x)}\mathcal{S}$ as $T\mathcal{S}$ rotates along the curved manifold $\mathcal{S}$.
- **State-dependent Kalman / GP-like assimilation:** Reading the $j$-th gradient component as the dot product of column $j$ of $\mathrm{Cov}(x_0 \mid x_t)$ with the station residuals performs a nonlinear, flow-dependent Kalman/Kriging update (with long-range correlation at large $\sigma_t$ shrinking to local refinement at small $\sigma_t$). In a local linear Gaussian approximation $p(x_0 \mid x_t) = \mathcal{N}(\mu, \Sigma)$ with observations $H x_0 = y$, exact GP Kriging gives $\mu - \Sigma H^\top (H\Sigma H^\top)^{-1}(H\mu - y)$ while PROJECT converges to $\mu - \Sigma^2 H^\top (H\Sigma^2 H^\top)^{-1}(H\mu - y)$—which coincide identically at small $\sigma_t$ where $\frac{1}{\sigma_t^2}\Sigma \to P_{T\mathcal{S}}$ ($P_{T\mathcal{S}}^2 = P_{T\mathcal{S}}$), with **RENOISE** supplying the posterior spread away from the stations.

![Geometric and spatial-field comparison of Route 2 vs. PPR PROJECT](./figures/ppr_project_geometry.svg)
