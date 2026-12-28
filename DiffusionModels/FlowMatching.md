# Flow Matching: Logical Structure, Superposition, and Subtleties

*Companion note to [DiffusionModels.md](./DiffusionModels.md) and [AdaptiveFilteringToDiffusionModels.md](./AdaptiveFilteringToDiffusionModels.md), unpacking the exact chain of definitions, proofs, and conceptual subtleties behind Conditional Flow Matching (CFM).*

*Convention: $t \in [0, 1]$, with $t = 0$ isotropic noise $x_0 \sim p_0 = \mathcal{N}(0, I)$ and $t = 1$ clean data $x_1 \sim q_1$.*

---

## 1. What Is Chosen, What Is Defined, and What Is Proved

A common source of confusion in Flow Matching is keeping track of what is **given/chosen** during training versus what is **defined** as the ground-truth ODE velocity versus what is **proved**. Here is the exact logical dependency chain:

1. **Given (the problem):**
   A tractable source distribution $p_0$ (e.g. $\mathcal{N}(0, I)$) and samples from an unknown data distribution $q_1$.

2. **Chosen (design choice for training):**
   A simple, invertible **conditional flow** $\phi_t(x_0 \mid x_1)$ mapping $p_0$ to a distribution concentrated at $x_1$ as $t \to 1$. The canonical choice is the linear / Conditional OT Affine Gaussian Flow ($\sigma_{\min} = 0$):
   $$
   \phi_t(x_0 \mid x_1) = (1 - t)x_0 + t x_1
   $$

3. **Computed in closed form from $\phi_t(\cdot \mid x_1)$:**
   - **Conditional density path:** $p_t(\cdot \mid x_1) = [\phi_t(\cdot \mid x_1)]_\# p_0$. For the linear flow, $p_t(x \mid x_1) = \mathcal{N}(x;\, t x_1, (1 - t)^2 I)$.
   - **Conditional velocity field:**
     $$
     u_t(x \mid x_1) := \left.\frac{d}{dt}\phi_t(x_0 \mid x_1)\right|_{x_0 = \phi_t^{-1}(x \mid x_1)}
     $$
     For the linear flow, $\dot{\phi}_t = x_1 - x_0$ (Lagrangian) and inverting $x_0 = \frac{x - t x_1}{1 - t}$ gives $u_t(x \mid x_1) = \frac{x_1 - x}{1 - t}$ (Eulerian, $t \in [0, 1)$).
   - **Fact 1 (proved in [DiffusionModels.md](./DiffusionModels.md#proof-push-forward-flows-satisfy-the-continuity-equation)):** By construction, for every fixed $x_1$, the pair $\bigl(p_t(\cdot \mid x_1),\, u_t(\cdot \mid x_1)\bigr)$ satisfies the continuity equation:
     $$
     \partial_t p_t(x \mid x_1) + \nabla_x \cdot \bigl(p_t(x \mid x_1)\,u_t(x \mid x_1)\bigr) = 0
     $$

4. **Defined (the intractable ground-truth marginal objects):**
   - **Marginal density path** (mixture over the data distribution, interpolating $p_0 \to q_1$):
     $$
     p_t(x) := \int q_1(x_1)\, p_t(x \mid x_1)\,dx_1
     $$
   - **Marginal velocity field** (posterior-weighted average of conditional velocities, wherever $p_t(x) > 0$):
     $$
     u_t(x) := \int u_t(x \mid x_1)\,p_{1 \mid t}(x_1 \mid x)\,dx_1 = \mathbb{E}\!\left[u_t(x \mid x_1) \;\middle|\; x_t = x\right], \qquad p_{1 \mid t}(x_1 \mid x) := \frac{p_t(x \mid x_1)\,q_1(x_1)}{p_t(x)}
     $$
   - **Fact 2 (Marginalisation / Superposition Theorem, Section 2):** The pair $(p_t, u_t)$ satisfies the continuity equation—so integrating the deterministic ODE $\frac{dx_t}{dt} = u_t(x_t)$ from $x_0 \sim p_0$ produces the exact marginal path $p_t$, and in particular $x_1 \sim q_1$ at $t = 1$.

5. **Learned (tractable simulation-free training):**
   - We cannot evaluate $u_t(x)$ directly because $p_{1 \mid t}(x_1 \mid x)$ is intractable.
   - Instead we regress a neural network $u_\theta(t, x_t)$ onto the known conditional velocity $u_t(x_t \mid x_1)$ by MSE:
     $$
     \mathcal{L}_{\text{CFM}}(\theta) = \mathbb{E}_{t \sim \mathcal{U}[0,1],\, x_1 \sim q_1,\, x_t \sim p_t(\cdot \mid x_1)}\!\left[\|u_\theta(t, x_t) - u_t(x_t \mid x_1)\|^2\right]
     $$
   - **Fact 3 (CFM Gradient Equivalence, Section 3):** $\mathcal{L}_{\text{CFM}}(\theta)$ and the intractable marginal loss $\mathcal{L}_{\text{FM}}(\theta) = \mathbb{E}_{t,\, x \sim p_t}[\|u_\theta(t, x) - u_t(x)\|^2]$ have **identical gradients** and the **exact same minimiser** $u_\theta^*(t, x) = u_t(x)$.

---

## 2. Proof of Fact 2: Superposition (Not Uniqueness)

### Proof
Multiply the conditional continuity equation (Fact 1) by $q_1(x_1)$ and integrate over $x_1$. Because $\partial_t$ and $\nabla_x \cdot$ are linear operators (assuming standard integrability to interchange derivatives and integrals):
$$
\partial_t \underbrace{\int q_1(x_1)\,p_t(x \mid x_1)\,dx_1}_{p_t(x)}
+ \nabla_x \cdot \underbrace{\left(\int q_1(x_1)\,p_t(x \mid x_1)\,u_t(x \mid x_1)\,dx_1\right)}_{J_t(x)} = 0
$$
Here $J_t(x)$ is the **total probability flux** obtained by summing the conditional fluxes $p_t(x \mid x_1) u_t(x \mid x_1)$ across all $x_1$. Wherever $p_t(x) > 0$, dividing total flux by total density gives
$$
u_t(x) := \frac{J_t(x)}{p_t(x)} = \int u_t(x \mid x_1)\,\frac{p_t(x \mid x_1)\,q_1(x_1)}{p_t(x)}\,dx_1 = \int u_t(x \mid x_1)\,p_{1 \mid t}(x_1 \mid x)\,dx_1
$$
By definition $p_t(x)\,u_t(x) = J_t(x)$, so substituting back immediately gives the marginal continuity equation:
$$
\partial_t p_t(x) + \nabla_x \cdot \bigl(p_t(x)\,u_t(x)\bigr) = 0
$$

### Two crucial clarifications

1. **Superposition constructs *one* valid $u_t$—not the unique one:**
   - **$p_t \mapsto u_t$ is NOT unique** (in $D \ge 2$): adding any field $v_t$ with divergence-free flux $\nabla_x \cdot (p_t v_t) = 0$ leaves $\partial_t p_t$ unchanged. Superposition does not derive $u_t$ from uniqueness; it uses linearity of the flux $J_t$ to construct **one explicit valid velocity field** inherited from our choice of $u_t(x \mid x_1)$.
   - **$u_t \mapsto p_t$ IS unique (why the ODE endpoint equals $q_1$):** Call $\tilde{p}_t := [\phi_t]_\# p_0$ the density actually produced by integrating $\dot{x}_t = u_t(x_t)$ from $x_0 \sim p_0$. Knowing $\tilde{p}_1 = q_1$ takes two steps:
     1. *The defined mixture hits $q_1$ by construction:* $p_t$ is the law of $x_t = (1 - t)x_0 + t x_1$, so at $t = 0$ it equals $p_0$, and at $t = 1$ we have $x_1 \sim q_1$ (in density notation, $p_1(x \mid x_1) \to \delta(x - x_1)$ gives $p_1(x) = \int q_1(x_1)\,\delta(x - x_1)\,dx_1 = q_1(x)$; with $\sigma_{\min} > 0$, $p_1 = q_1 * \mathcal{N}(0, \sigma_{\min}^2 I)$).
     2. *The ODE matches the mixture ($\tilde{p}_t = p_t$) by uniqueness of the continuity equation:* Both $\tilde{p}_t$ (by push-forward) and $p_t$ (by superposition above) solve the exact same PDE $\partial_t \rho_t + \nabla_x \cdot (\rho_t u_t) = 0$ with the same initial condition $\rho_0 = p_0$. When $u_t$ is Lipschitz in $x$, trajectories $x_t = \phi_t(x_0)$ are unique (Picard–Lindelöf), and along any trajectory the PDE reduces to the scalar ODE $\frac{d}{dt}\log \rho_t(x_t) = -(\nabla_x \cdot u_t)(x_t)$, whose unique solution is
        $$
        \rho_t(x_t) = p_0(x_0)\,\exp\!\left(-\int_0^t (\nabla_x \cdot u_s)(x_s)\,ds\right)
        $$
        Hence $\tilde{p}_t = p_t$ for all $t$, and in particular $\tilde{p}_1 = p_1 = q_1$.
     *(Boundary caveat at $t = 1$ when $\sigma_{\min} = 0$: if $q_1$ is supported on a lower-dimensional manifold $\mathcal{M}$, $u_t(x) = \frac{\hat{x}_1(x, t) - x}{1 - t}$ can lose Lipschitzness right at $t = 1$. Uniqueness still holds strictly on $[0, 1 - \epsilon]$ for every $\epsilon > 0$, giving $\tilde{p}_{1 - \epsilon} = p_{1 - \epsilon}$, and as $\epsilon \to 0$ we have $p_{1 - \epsilon} \Rightarrow q_1$ weakly in distribution.)*

2. **Posterior average $p_{1 \mid t}(x_1 \mid x)$, NOT prior average $q_1(x_1)$:**
   - Averaging $u_t(x \mid x_1)$ over the unweighted prior $q_1(x_1)$ would give $\frac{\mathbb{E}[x_1] - x}{1 - t}$, collapsing every sample onto the single global dataset mean $\mathbb{E}[x_1]$.
   - Weighting by the **posterior** $p_{1 \mid t}(x_1 \mid x)$ averages only over data points $x_1$ whose conditional paths are likely to pass through $x$ at time $t$:
     - Near $t = 0$ (high noise), $p_t(x \mid x_1) \approx p_0(x)$ barely depends on $x_1$, so $p_{1 \mid t}(x_1 \mid x) \approx q_1(x_1)$ and trajectories initially aim toward the global mean.
     - As $t \to 1$ (low noise), $p_t(x \mid x_1) = \mathcal{N}(x;\, t x_1, (1 - t)^2 I)$ shrinks to a tiny ball around $x$, so $p_{1 \mid t}(x_1 \mid x)$ concentrates on nearby points of the data manifold—steering $x_t$ sharply onto a single sample.

---

## 3. Proof of Fact 3: Why CFM Regression Learns $u_t(x)$

Sample $(x_1, x_t)$ from the joint distribution $q_1(x_1)\,p_t(x_t \mid x_1) = p_t(x_t)\,p_{1 \mid t}(x_1 \mid x_t)$. Add and subtract the marginal velocity $u_t(x_t)$ inside the CFM squared error:
$$
\begin{aligned}
\|u_\theta(t, x_t) - u_t(x_t \mid x_1)\|^2
&= \bigl\|\bigl(u_\theta(t, x_t) - u_t(x_t)\bigr) + \bigl(u_t(x_t) - u_t(x_t \mid x_1)\bigr)\bigr\|^2 \\
&= \|u_\theta(t, x_t) - u_t(x_t)\|^2
 + 2\bigl\langle u_\theta(t, x_t) - u_t(x_t),\, u_t(x_t) - u_t(x_t \mid x_1)\bigr\rangle
 + \|u_t(x_t \mid x_1) - u_t(x_t)\|^2
\end{aligned}
$$
Take the conditional expectation $\mathbb{E}[\cdot \mid x_t]$ (using $x_1 \sim p_{1 \mid t}(\cdot \mid x_t)$). Since $u_\theta(t, x_t) - u_t(x_t)$ depends only on $x_t$, it pulls out of the inner expectation, and the cross term **vanishes identically** because $\mathbb{E}[u_t(x_t \mid x_1) \mid x_t] = u_t(x_t)$:
$$
\mathbb{E}\!\left[\bigl\langle u_\theta(t, x_t) - u_t(x_t),\, u_t(x_t) - u_t(x_t \mid x_1)\bigr\rangle \;\middle|\; x_t\right]
= \bigl\langle u_\theta(t, x_t) - u_t(x_t),\, u_t(x_t) - \underbrace{\mathbb{E}[u_t(x_t \mid x_1) \mid x_t]}_{u_t(x_t)}\bigr\rangle = 0
$$
Taking the remaining expectation over $t \sim \mathcal{U}[0,1]$ and $x_t \sim p_t$ yields the **Pythagorean / bias–variance decomposition**:
$$
\mathcal{L}_{\text{CFM}}(\theta)
= \underbrace{\mathbb{E}_{t,\, x_t \sim p_t}\!\left[\|u_\theta(t, x_t) - u_t(x_t)\|^2\right]}_{\mathcal{L}_{\text{FM}}(\theta)}
+ \underbrace{\mathbb{E}_{t,\, x_t \sim p_t}\!\left[\mathbb{E}\!\left[\|u_t(x_t \mid x_1) - u_t(x_t)\|^2 \;\middle|\; x_t\right]\right]}_{\text{crossing-path variance } C \text{ (independent of } \theta\text{)}}
$$

**What this gives us:**

1. **Identical gradients and minimiser:** $\nabla_\theta \mathcal{L}_{\text{CFM}}(\theta) = \nabla_\theta \mathcal{L}_{\text{FM}}(\theta)$ exactly, so $\mathcal{L}_{\text{CFM}}$ and $\mathcal{L}_{\text{FM}}$ share the exact same minimiser $u_\theta^*(t, x) = u_t(x)$.

2. **Unbiased noisy target & unbiased stochastic gradient (but biased loss floor):**
   - *Zero-mean label noise:* At a fixed $(t, x_t)$, the observed training target decomposes as
     $$
     u_t(x_t \mid x_1) = \underbrace{u_t(x_t)}_{\text{true marginal velocity}} + \underbrace{\bigl(u_t(x_t \mid x_1) - u_t(x_t)\bigr)}_{\text{zero-mean label noise }\xi}, \qquad \mathbb{E}[\xi \mid x_t] = 0
     $$
     Whenever multiple conditional paths cross at $x_t$ pointing in conflicting directions, their disagreement behaves like zero-mean heteroscedastic label noise around $u_t(x_t)$. Its variance integrates to $C$—making SGD noisier without shifting the optimum.
   - *Unbiased gradient estimator:* Let $g_{\text{CFM}}(\theta; t, x_1, x_t) := \nabla_\theta \|u_\theta(t, x_t) - u_t(x_t \mid x_1)\|^2 = 2(\nabla_\theta u_\theta(t, x_t))^\top (u_\theta(t, x_t) - u_t(x_t \mid x_1))$. Taking the expectation over forward draws $(x_1, x_t) \sim q_1(x_1)\,p_t(x_t \mid x_1)$ and refactoring the joint as $p_t(x_t)\,p_{1 \mid t}(x_1 \mid x_t)$ gives
     $$
     \begin{aligned}
     \mathbb{E}_{t,\, x_1,\, x_t \mid x_1}\!\left[g_{\text{CFM}}(\theta; t, x_1, x_t)\right]
     &= \mathbb{E}_{t,\, x_t \sim p_t}\!\left[2\bigl(\nabla_\theta u_\theta(t, x_t)\bigr)^\top \mathbb{E}_{x_1 \sim p_{1 \mid t}(\cdot \mid x_t)}\!\left[u_\theta(t, x_t) - u_t(x_t \mid x_1)\right]\right] \\
     &= \mathbb{E}_{t,\, x_t \sim p_t}\!\left[2\bigl(\nabla_\theta u_\theta(t, x_t)\bigr)^\top \bigl(u_\theta(t, x_t) - u_t(x_t)\bigr)\right]
     = \nabla_\theta \mathcal{L}_{\text{FM}}(\theta)
     \end{aligned}
     $$
   - *Loss-value floor:* While the **gradient** is unbiased, the **loss value** itself is upward-biased by $C$ ($\mathbb{E}[\ell_{\text{CFM}}] = \mathcal{L}_{\text{FM}} + C$). Even a perfect model $u_\theta = u_t$ cannot reduce the CFM training loss below the irreducible crossing-path variance $C$.

3. **The double coincidence & joint-factorisation trick (why we never evaluate $p_{1 \mid t}$ or $p_t$):**
   - *PDE side (conservation of mass demands the conditional **mean**):* Because the continuity equation is linear in flux $J_t = p_t u_t$, preserving $p_t$ requires $u_t(x) = J_t(x)/p_t(x) = \mathbb{E}[u_t(x \mid x_1) \mid x_t = x]$. Any other summary of crossing velocities (such as a median or mode) violates conservation of mass.
   - *Statistics side ($L^2$ regression outputs the conditional **mean**):* Squared error (or any Bregman divergence) has $\mathbb{E}[Y \mid X]$ as its unique Bayes-optimal minimiser. Replacing MSE with e.g. $L^1$ loss would instead learn the conditional *median* of $u_t(x_t \mid x_1)$ given $x_t$, which does *not* satisfy the continuity equation and would generate the wrong endpoint distribution $p_1 \neq q_1$.
   - *Dodging the intractable posterior via joint factorisation:* The joint density of $(x_1, x_t)$ factorises in two ways:
     $$
     \underbrace{p_t(x_t)}_{\text{intractable}} \cdot \underbrace{p_{1 \mid t}(x_1 \mid x_t)}_{\text{intractable}}
     \;=\;
     \underbrace{q_1(x_1)}_{\text{dataset samples}} \cdot \underbrace{p_t(x_t \mid x_1)}_{\text{closed-form Gaussian}}
     $$
     The left-hand side defines $u_t(x_t)$ and $\mathcal{L}_{\text{FM}}$, while the right-hand side is trivial to sample forwards ($x_1 \sim q_1$, $x_0 \sim p_0$, $x_t = (1-t)x_0 + t x_1$). Because expectations depend only on the joint distribution—not on which factorisation generates the samples—MSE regression on forward draws implicitly computes the exact intractable backward posterior mean $\mathbb{E}_{p_{1 \mid t}}[u_t(x_t \mid x_1) \mid x_t]$.

---

## 4. The Core Subtlety: Same Marginals $p_t$, Different Trajectories

Although $u_t(x \mid x_1)$ and $u_t(x)$ look syntactically similar, they generate **completely different particle trajectories**:

| | Training: conditional flow $\phi_t(x_0 \mid x_1)$ | Inference: marginal ODE flow $\phi_t(x_0)$ |
|---|---|---|
| **Governing velocity** | $u_t(x \mid x_1) = \frac{x_1 - x}{1 - t}$ (known only with $x_1$) | $u_t(x) = \mathbb{E}[u_t(x \mid x_1) \mid x_t = x]$ ($x_1$-free) |
| **Trajectory geometry** | **Straight lines** connecting independent $(x_0, x_1)$ pairs | **Curved, non-crossing** streamlines of a nonlinear ODE |
| **Do paths cross?** | Yes—paths to different $x_1$ intersect | No—ODE uniqueness forbids crossing |
| **Density at time $t$** | Mixture $p_t(x) = \int q_1(x_1) p_t(x \mid x_1)\,dx_1$ | **Exact same $p_t(x)$** at every $t \in [0, 1]$ |
| **Endpoint of $x_0$** | Whichever random $x_1$ it was paired with | Generally a *different* sample $x_1' \sim q_1$ |

**Fluid-mechanics analogy:** Imagine two crowds of pedestrians crossing each other in straight lines (individual paths cross) versus an Eulerian fluid whose velocity $u_t(x)$ at every point $(x, t)$ is the average velocity of all pedestrians passing through $x$ at time $t$ (fluid streamlines bend around each other and never cross). Both systems produce the **exact same crowd density $p_t(x)$ at every place and time**, even though individual particles follow completely different routes.

**Connection to Optimal Transport (OT) couplings:** The extra constant $C = \mathbb{E}[\|u_t(x_t \mid x_1) - u_t(x_t)\|^2]$ in Section 3 is nonzero *precisely* because different conditional paths cross at $x_t$ with conflicting velocities. Replacing independent pairing $p_0 \otimes q_1$ with an OT coupling (see [DiffusionModels.md](./DiffusionModels.md#couplings--mini-batch-optimal-transport)) eliminates crossings, driving $C \to 0$—which both lowers CFM gradient variance and straightens the marginal inference trajectories so they coincide with the conditional lines.

---

## 5. Bridge to Denoising & Adaptive Filtering

For the linear path $x_t = (1 - t)x_0 + t x_1$, a third simplification occurs: the conditional velocity $u_t(x_t \mid x_1) = \frac{x_1 - x_t}{1 - t}$ is **affine in $x_1$**, so its posterior expectation depends only on the **MMSE denoiser** $\hat{x}_1(x_t, t) := \mathbb{E}[x_1 \mid x_t]$:
$$
u_t(x_t) = \frac{\hat{x}_1(x_t, t) - x_t}{1 - t} \quad\Longleftrightarrow\quad \hat{x}_1(x_t, t) = x_t + (1 - t)\,u_t(x_t)
$$
This algebraic equivalence holds at **both training and inference**, and $u_t(x_t)$ is already **nonlinear** in $x_t$ (because $\hat{x}_1(x_t, t)$ is nonlinear in $x_t$).

For the learned model, we train only **one** network and **define** the other via this plug-in reparameterisation:
- **Denoiser ($x_1$-prediction, as in Milanfar & Delbracio):** Train $f_\theta(x_t, t) \approx \hat{x}_1(x_t, t)$ by MSE on $x_1$, and define the implied velocity field for ODE inference as
  $$
  u_\theta(t, x_t) := \frac{f_\theta(x_t, t) - x_t}{1 - t}
  $$
- **Velocity ($u$-prediction, standard CFM):** Train $u_\theta(t, x_t) \approx u_t(x_t)$ directly by MSE on $x_1 - x_0$, and define its implied one-shot clean prediction as $f_\theta(x_t, t) := x_t + (1 - t)\,u_\theta(t, x_t)$.

*(Substituting $u_\theta(t, x_t) := \frac{f_\theta(x_t, t) - x_t}{1 - t}$ into $\mathcal{L}_{\text{CFM}}$ yields $\mathbb{E}[\frac{1}{(1 - t)^2}\|f_\theta(x_t, t) - x_1\|^2]$, so the two parameterisations optimise the same objective up to a $1/(1 - t)^2$ time-weighting and share the same Bayes-optimal minimiser.)*

Integrating the inference ODE $\dot{x}_t = u_\theta(t, x_t)$ with a forward Euler step of size $\Delta t$ makes the geometry transparent:
$$
x_{t + \Delta t}
= x_t + \Delta t\,\frac{f_\theta(x_t, t) - x_t}{1 - t}
= \left(1 - \frac{\Delta t}{1 - t}\right)x_t + \frac{\Delta t}{1 - t}\,f_\theta(x_t, t)
$$
- **One giant step ($\Delta t = 1 - t$):** Jumps straight to $f_\theta(x_t, t) \approx \hat{x}_1(x_t, t)$, landing on the **blurry posterior mean**.
- **Many small steps ($\Delta t \ll 1 - t$):** Each step blends $x_t$ with $f_\theta(x_t, t)$, shrinking the remaining noise $1 - t$ and narrowing the posterior $p_{1 \mid t}(x_1 \mid x_t)$—so the target $\hat{x}_1(x_t, t)$ shifts as $x_t$ moves, bending the trajectory onto a **sharp point** of the data manifold $\mathcal{M}$.

**Connection to matrix filtering in [AdaptiveFilteringToDiffusionModels.md](./AdaptiveFilteringToDiffusionModels.md):** For a general denoiser network, decomposing $f_\theta$ via its spatial Jacobian $W_{x_1;\theta}(x_t, t) := \nabla_{x_t} f_\theta(x_t, t)$ leaves a nonzero residual offset $b_\theta(x_t, t) := f_\theta(x_t, t) - W_{x_1;\theta}(x_t, t)\,x_t$, so the Euler step is **pseudo-affine**:
$$
x_{t + \Delta t}
= \left[\left(1 - \frac{\Delta t}{1 - t}\right)I + \frac{\Delta t}{1 - t}\,W_{x_1;\theta}(x_t, t)\right]x_t + \frac{\Delta t}{1 - t}\,b_\theta(x_t, t)
$$
By Euler's homogeneous function theorem, the offset vanishes identically ($b_\theta \equiv 0$, giving $f_\theta(x_t, t) = W_{x_1;\theta}(x_t, t)\,x_t$) **if and only if** $f_\theta$ is **positively 1-homogeneous in $x_t$** ($f_\theta(\alpha x_t, t) = \alpha f_\theta(x_t, t)$ for $\alpha > 0$). On a Diffusion Transformer, this requires more than dropping linear biases (`bias=False`): activations must be positively 1-homogeneous (e.g. ReLU/LeakyReLU, not GELU/SiLU), norms and $t$-conditioning cannot add shifts to $x_t$ (only scale/modulate), and attention weights must be scale-invariant (e.g. 0-homogeneous QK-Norm/RMSNorm on $Q, K$ while $V$ stays 1-homogeneous).

Accordingly, Milanfar & Delbracio's framework operates on two tiers:
- **Exact matrix-filter factorisation ($b_\theta \equiv 0$):** Sharply restricted to 1-homogeneous ("bias-free") architectures, where each ODE step is pure matrix multiplication $M_t(x_t)\,x_t$ and composing steps yields an exact matrix product $M_{K-1}\cdots M_0\,x_0$.
- **General spectral geometry of $\nabla_{x_t} f_\theta$:** Does *not* require 1-homogeneity—Tweedie's covariance identity $W_{x_1} = \frac{t}{(1 - t)^2}\mathrm{Cov}(x_1 \mid x_t)$ holds for any distribution, so standard architectures (such as SiT-B/2 and SiT-XL/2) exhibit the same Jacobian eigenstructure along trajectories, just with $b_\theta(x_t, t)$ riding alongside $W_{x_1;\theta}\,x_t$ in the forward pass.
