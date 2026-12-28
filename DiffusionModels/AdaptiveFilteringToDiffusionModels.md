# From Adaptive Filtering to Diffusion Models on Natural Image Manifolds

*Notes on Milanfar & Delbracio, "From Adaptive Filtering to Diffusion Models on Natural Image Manifolds: A Primer" (2026).*

*Convention (matching [DiffusionModels.md](./DiffusionModels.md)): $t \in [0, 1]$ with $t = 0$ isotropic white noise $x_0 \sim p_0 = \mathcal{N}(0, I)$ and $t = 1$ clean data $x_1 \sim q_1$ supported on a low-dimensional manifold $\mathcal{M} \subset \mathbb{R}^d$. Note that this reverses the paper's convention ($t_{\text{paper}} = 1 - t$, where the paper writes $x_0$ for clean data and $\varepsilon$ for white noise).*

## Introduction & Scope

Unlike [DiffusionModels.md](./DiffusionModels.md), which focuses on how to formulate and train Continuous Normalising Flows (CNFs) and Flow Matching models, this paper is a **mechanistic / interpretability primer**. Its goal is to tease apart what a trained continuous-space generative sampler is actually doing to transport isotropic white noise $x_0$ (or another continuous initial state) onto a curved data manifold $\mathcal{M} \subset \mathbb{R}^d$—spanning score-based diffusion, flow matching, and continuous iterative extensions (looped Diffusion Transformers, predictor–corrector samplers, and distilled one-step generators; discrete-token autoregressive models are outside this scope).

The core lens is **classical data-adaptive filtering**: viewing each step of the sampler as a state- and scale-dependent matrix filter whose **eigenvalues and eigenvectors** can be tracked along a generation trajectory.

## The Denoiser $f_\theta$ and Its Link to Flow Matching

Consider the linear / Conditional OT Affine Gaussian Flow from [DiffusionModels.md](./DiffusionModels.md) (with $\sigma_{\min} = 0$):
$$
x_t = (1 - t)x_0 + t x_1, \qquad t \in [0, 1]
$$
Under this schedule, we can parameterise the learned model either as a **velocity field** $u_\theta(t, x_t)$ (as in Conditional Flow Matching) or as a **clean-signal predictor (denoiser)** $f_\theta(x_t, t)$ trained by MSE to estimate the clean manifold point $x_1$ from a noisy state $x_t$:
$$
\mathcal{L}_{\text{denoise}}(\theta) = \mathbb{E}_{t,\, x_0 \sim p_0,\, x_1 \sim q_1}\!\left[\|f_\theta(x_t, t) - x_1\|^2\right]
$$
The Bayes-optimal (MMSE) minimiser of this objective is the posterior expectation
$$
\hat{x}_1(x_t, t) = \mathbb{E}[x_1 \mid x_t]
$$

**Pointwise equivalence to Flow Matching:**

1. *Eulerian conditional velocity:* Differentiating $x_t = (1 - t)x_0 + t x_1$ gives $\dot{x}_t = x_1 - x_0$. Solving the path equation for $x_0 = \frac{x_t - t x_1}{1 - t}$ (for $t \in [0, 1)$) and substituting eliminates $x_0$:
   $$
   u_t(x_t \mid x_1) = x_1 - \frac{x_t - t x_1}{1 - t} = \frac{(1 - t)x_1 - x_t + t x_1}{1 - t} = \frac{x_1 - x_t}{1 - t}
   $$
2. *Evaluating the marginal velocity:* Substituting this into the CFM posterior-average formula $u_t(x_t) = \int u_t(x_t \mid x_1)\, p_{1 \mid t}(x_1 \mid x_t)\,dx_1$ (see [DiffusionModels.md](./DiffusionModels.md#conditional-flow-matching-cfm)), and noting that $x_t$ and $t$ are fixed with respect to $x_1$ while $\int p_{1 \mid t}(x_1 \mid x_t)\,dx_1 = 1$:
   $$
   \begin{aligned}
   u_t(x_t)
   &= \int \frac{x_1 - x_t}{1 - t}\, p_{1 \mid t}(x_1 \mid x_t)\,dx_1 \\
   &= \frac{1}{1 - t}\left(\int x_1\, p_{1 \mid t}(x_1 \mid x_t)\,dx_1 - x_t \int p_{1 \mid t}(x_1 \mid x_t)\,dx_1\right) \\
   &= \frac{\mathbb{E}[x_1 \mid x_t] - x_t}{1 - t}
   = \frac{\hat{x}_1(x_t, t) - x_t}{1 - t}
   \end{aligned}
   $$
   *(Shortcut check via linearity of conditional expectation: taking $\mathbb{E}[\cdot \mid x_t]$ of $x_t = (1-t)x_0 + t x_1$ gives $\hat{x}_0(x_t, t) = \frac{x_t - t\,\hat{x}_1(x_t, t)}{1 - t}$, so $u_t(x_t) = \mathbb{E}[x_1 - x_0 \mid x_t] = \hat{x}_1 - \hat{x}_0 = \frac{\hat{x}_1 - x_t}{1 - t}$.)*

Rearranging gives a **pointwise algebraic equivalence** at fixed $t$ between the clean-data denoiser and the CFM velocity field:
$$
\hat{x}_1(x_t, t) = x_t + (1 - t)\, u_t(x_t) \quad\Longleftrightarrow\quad u_t(x_t) = \frac{\hat{x}_1(x_t, t) - x_t}{1 - t}
$$
*(This holds cleanly because $u_t(x_t \mid x_1)$ is affine in $x_1$, so its posterior expectation depends only on the first moment $\hat{x}_1 = \mathbb{E}[x_1 \mid x_t]$.)*

- **Denoiser vs. ODE flow:** $\hat{x}_1(x_t, t)$ is *not* the time integral $\phi_1(x_0) = x_0 + \int_0^1 u_s(x_s)\,ds$. Rather, $x_t + (1 - t)u_t(x_t)$ is a **one-shot straight-line Euler jump** from $x_t$ to $t = 1$ using the instantaneous velocity—landing on the blurry posterior mean $\mathbb{E}[x_1 \mid x_t]$. Integrating the ODE $\dot{x}_t = u_\theta(t, x_t)$ over many small steps instead bends onto a sharp sample on $\mathcal{M}$.

## The Jacobian Filter Operator $W_{x_1;\theta}$

To analyse the denoiser spectrally, define the **Jacobian operator** with respect to the state $x_t$ (holding $t$ fixed):
$$
W_{x_1;\theta}(x_t, t) := \nabla_{x_t} f_\theta(x_t, t) \in \mathbb{R}^{d \times d}, \qquad W_{x_1}(x_t, t) := \nabla_{x_t} \hat{x}_1(x_t, t)
$$
*(In shorthand, the arguments $(x_t, t)$ are often suppressed, writing $W_{x_1;\theta} := \nabla_{x_t} f_\theta$. The primary subscript identifies the prediction target—$x_1$ for clean signal, $x_0$ for noise, $u$ for velocity—while the semicolon-separated $\theta$ distinguishes the trained network from the ideal Bayes-optimal operator. Differentiating the algebraic relations above immediately links the three targets: $W_u = \frac{W_{x_1} - I}{1 - t}$ and $W_{x_0} = \frac{I - t\,W_{x_1}}{1 - t}$.)*

Two structural tools connect $W_{x_1;\theta}$ and $W_{x_1}$ to classical filtering and manifold geometry:

1. **Tweedie's covariance identity (general—no architectural assumptions; derived below):** Since $p(x_t \mid x_1) = \mathcal{N}(x_t;\, t x_1, (1 - t)^2 I)$, differentiating $\hat{x}_1(x_t, t) = \mathbb{E}[x_1 \mid x_t]$ with respect to $x_t$ gives
   $$
   W_{x_1}(x_t, t) = \nabla_{x_t}\hat{x}_1(x_t, t) = \frac{t}{(1 - t)^2}\,\mathrm{Cov}(x_1 \mid x_t) \succeq 0
   $$
   Thus the ideal denoiser Jacobian is symmetric positive semi-definite and directly encodes the local posterior covariance on $\mathcal{M}$.

2. **1-homogeneity via bias-free architectures (analytical idealisation):** A general neural network with biases satisfies $f_\theta(x_t, t) = W_{x_1;\theta}(x_t, t)\,x_t + b_\theta(x_t, t)$, leaving an extra affine offset $b_\theta$. If instead $f_\theta$ is a **bias-free Diffusion Transformer** that is positively 1-homogeneous in $x_t$—i.e. $f_\theta(\alpha x_t, t) = \alpha f_\theta(x_t, t)$ for $\alpha > 0$—then Euler's homogeneous function theorem kills the offset ($b_\theta \equiv 0$) and makes the forward pass an **exact data-adaptive (pseudo-linear) filter**:
   $$
   f_\theta(x_t, t) = W_{x_1;\theta}(x_t, t)\, x_t
   $$
   Note two caveats:
   - Even with 1-homogeneity, $f_\theta$ is **pseudo-linear**, not linear, because the filter matrix $W_{x_1;\theta}(x_t, t)$ adapts to the input $x_t$ (analogous to a bilateral or Non-Local Means filter).
   - 1-homogeneity is an **architectural property of $f_\theta$**, not of the affine Gaussian schedule—nor of $\hat{x}_1(x_t, t)$ in general (the ideal denoiser is itself linear/1-homogeneous only for a zero-mean single Gaussian $x_1 \sim \mathcal{N}(0, \Sigma)$, where it reduces to the Wiener filter). Using bias-free DiTs serves as a clean microscope so that $W_{x_1;\theta}$ accounts for the entire forward output rather than only local perturbations $\delta \mapsto W_{x_1;\theta}\delta$.

## Derivation of Tweedie's Formula

Tweedie's formula expresses the posterior mean (MMSE denoiser) and posterior covariance of a Gaussian-corrupted signal purely in terms of the **marginal** density $p(y)$, without requiring explicit knowledge of the prior $q(x)$.

### 1. Canonical Gaussian noise: $y = x + \sigma\varepsilon$

Let $x \sim q(x)$ be an arbitrary clean signal and $\varepsilon \sim \mathcal{N}(0, I)$ independent Gaussian noise, so
$$
p(y \mid x) = (2\pi\sigma^2)^{-d/2}\exp\!\left(-\frac{\|y - x\|^2}{2\sigma^2}\right),
\qquad
p(y) = \int p(y \mid x)\,q(x)\,dx
$$

**First-order Tweedie's formula (posterior mean):** Differentiate $p(y)$ with respect to $y$ inside the integral:
$$
\nabla_y p(y)
= \int \nabla_y p(y \mid x)\,q(x)\,dx
= \int \frac{x - y}{\sigma^2}\,p(y \mid x)\,q(x)\,dx
$$
Dividing both sides by $p(y)$—using the chain rule $\frac{\nabla_y p(y)}{p(y)} = \nabla_y \log p(y)$ on the left and Bayes' rule $p(x \mid y) = \frac{p(y \mid x)\,q(x)}{p(y)}$ on the right—gives
$$
\nabla_y \log p(y)
= \int \frac{x - y}{\sigma^2}\,p(x \mid y)\,dx
= \frac{\mathbb{E}[x \mid y] - y}{\sigma^2}
\quad\implies\quad
\mathbb{E}[x \mid y] = y + \sigma^2 \nabla_y \log p(y)
$$
*(Intuition: the Bayes-optimal denoiser takes one gradient-ascent step of size $\sigma^2$ uphill on the noisy log-density $\log p(y)$ without ever needing the prior $q(x)$. Equivalently, since $y - x = \sigma\varepsilon$, the score equals the negative predicted noise: $\nabla_y \log p(y) = -\frac{1}{\sigma}\mathbb{E}[\varepsilon \mid y]$.)*

**Second-order Tweedie's formula (covariance identity):** Using Bayes' rule $\log p(x \mid y) = \log p(y \mid x) + \log q(x) - \log p(y)$ and substituting $\nabla_y \log p(y)$ from above cancels the $-y/\sigma^2$ terms:
$$
\nabla_y \log p(x \mid y)
= \nabla_y \log p(y \mid x) - \nabla_y \log p(y)
= \frac{x - y}{\sigma^2} - \frac{\mathbb{E}[x \mid y] - y}{\sigma^2}
= \frac{x - \mathbb{E}[x \mid y]}{\sigma^2}
$$
Differentiating $\mathbb{E}[x \mid y] = \int x\,p(x \mid y)\,dx$ with respect to $y$ using $\nabla_y p(x \mid y) = p(x \mid y)\,(\nabla_y \log p(x \mid y))^\top$:
$$
\begin{aligned}
\nabla_y \mathbb{E}[x \mid y]
&= \int x\,\bigl(\nabla_y \log p(x \mid y)\bigr)^\top p(x \mid y)\,dx \\
&= \frac{1}{\sigma^2}\int x\bigl(x - \mathbb{E}[x \mid y]\bigr)^\top p(x \mid y)\,dx \\
&= \frac{1}{\sigma^2}\int \bigl(x - \mathbb{E}[x \mid y]\bigr)\bigl(x - \mathbb{E}[x \mid y]\bigr)^\top p(x \mid y)\,dx
= \frac{1}{\sigma^2}\,\mathrm{Cov}(x \mid y)
\end{aligned}
$$
*(The third line subtracts $\mathbb{E}[x \mid y]\int (x - \mathbb{E}[x \mid y])^\top p(x \mid y)\,dx = 0$.)* Combining with the first-order formula gives
$$
\nabla_y \mathbb{E}[x \mid y] = I + \sigma^2 \nabla_y^2 \log p(y) = \frac{1}{\sigma^2}\,\mathrm{Cov}(x \mid y) \;\succeq\; 0
$$
showing that the ideal denoiser Jacobian is always symmetric positive semi-definite for *any* prior $q(x)$.

### 2. Translating to the linear schedule $x_t = (1 - t)x_0 + t x_1$

Setting $y := x_t$, $x := t x_1$, and $\sigma := 1 - t$ matches $y = x + \sigma\varepsilon$ directly:

- **First-order (denoiser and score):**
  $$
  \mathbb{E}[t x_1 \mid x_t] = x_t + (1 - t)^2 \nabla_{x_t}\log p_t(x_t)
  \;\implies\;
  \hat{x}_1(x_t, t) = \frac{x_t + (1 - t)^2 \nabla_{x_t}\log p_t(x_t)}{t}
  $$
  *(Substituting into $u_t(x_t) = \frac{\hat{x}_1 - x_t}{1 - t}$ yields the score–velocity relation $u_t(x_t) = \frac{x_t + (1 - t)\nabla_{x_t}\log p_t(x_t)}{t}$.)*
- **Second-order (Jacobian $W_{x_1}$):**
  $$
  \nabla_{x_t}\mathbb{E}[t x_1 \mid x_t] = \frac{1}{(1 - t)^2}\,\mathrm{Cov}(t x_1 \mid x_t)
  \;\implies\;
  t\,\nabla_{x_t}\hat{x}_1(x_t, t) = \frac{t^2}{(1 - t)^2}\,\mathrm{Cov}(x_1 \mid x_t)
  $$
  Dividing by $t$ recovers
  $$
  W_{x_1}(x_t, t) = \nabla_{x_t}\hat{x}_1(x_t, t) = \frac{t}{(1 - t)^2}\,\mathrm{Cov}(x_1 \mid x_t) \;\succeq\; 0
  $$

### 3. Worked example: two-point manifold $x \in \{-1, +1\}$

Let $q(x) = \tfrac{1}{2}\delta_{-1} + \tfrac{1}{2}\delta_{+1}$ with $y = x + \sigma\varepsilon$. The noisy marginal density and score are
$$
p(y)
= \frac{1}{2\sqrt{2\pi\sigma^2}}\!\left[e^{-\frac{(y-1)^2}{2\sigma^2}} + e^{-\frac{(y+1)^2}{2\sigma^2}}\right]
= \frac{1}{\sqrt{2\pi\sigma^2}}\,e^{-\frac{y^2 + 1}{2\sigma^2}}\cosh\!\left(\frac{y}{\sigma^2}\right)
$$
$$
\nabla_y \log p(y) = -\frac{y}{\sigma^2} + \frac{1}{\sigma^2}\tanh\!\left(\frac{y}{\sigma^2}\right)
$$
Applying first- and second-order Tweedie's formulas gives (verified directly since $x^2 \equiv 1 \implies \mathrm{Var}(x \mid y) = 1 - \tanh^2(y/\sigma^2) = \operatorname{sech}^2(y/\sigma^2)$):
$$
\mathbb{E}[x \mid y] = y + \sigma^2 \nabla_y \log p(y) = \tanh\!\left(\frac{y}{\sigma^2}\right),
\qquad
\nabla_y \mathbb{E}[x \mid y] = \frac{1}{\sigma^2}\operatorname{sech}^2\!\left(\frac{y}{\sigma^2}\right) = \frac{1}{\sigma^2}\mathrm{Var}(x \mid y)
$$
This toy manifold captures five core phenomena in closed form:
- **Bimodal-to-unimodal transition in $\log p(y)$:** At $y = 0$, $\frac{d^2}{dy^2}\log p(0) = \frac{1 - \sigma^2}{\sigma^4}$. For $\sigma < 1$, $\log p(y)$ has two peaks near $\pm 1$ separated by a valley at $0$; at $\sigma = 1$ it flattens into a critical plateau; for $\sigma > 1$ the two modes merge into a single peak at $0$.
- **Small noise ($\sigma \to 0$):** $\mathbb{E}[x \mid y] = \tanh(y/\sigma^2) \to \operatorname{sign}(y) \in \{-1, +1\}$ forms two flat plateaus at $\pm 1$, projecting cleanly onto the nearest manifold point.
- **Large noise ($\sigma \gg 1$):** $\tanh(y/\sigma^2) \approx y/\sigma^2 \approx 0$—because $\mathbb{E}[x \mid y]$ is a convex combination of manifold points, it lies in $\operatorname{conv}(\mathcal{M}) = [-1, 1]$ rather than on $\mathcal{M} = \{-1, +1\}$, illustrating why one-shot MMSE denoising blurs off-manifold at high noise.
- **Jacobian geometry:** Once locked onto $\pm 1$ ($|y| \gg \sigma^2$), $\nabla_y \mathbb{E}[x \mid y] \to 0$ because the 0-dimensional manifold has no tangent directions (every perturbation is off-manifold noise and is nulled). Right at the decision boundary $y = 0$, posterior variance peaks at $1$ and the Jacobian spikes to $1/\sigma^2$ (the bifurcation between modes).
- **Non-1-homogeneity:** $\tanh(y/\sigma^2)$ is not 1-homogeneous in $y$, directly demonstrating why the ideal Bayes-optimal denoiser on non-Gaussian manifolds is generally not 1-homogeneous.

![1D Tweedie worked example on x in {-1, +1}](./figures/tweedie_two_point_1d.png)

Embedding the same two points in $\mathbb{R}^2$ as $\mathcal{M} = \{(-1, 0), (+1, 0)\}$ with isotropic noise $y = x + \sigma\varepsilon$ ($\varepsilon \sim \mathcal{N}(0, I_2)$) adds a pure normal direction $y_2 \sim \mathcal{N}(0, \sigma^2)$ independent of $x$. The noisy $\log p(y)$ contours form **concentric circles** around $(-1, 0)$ and $(+1, 0)$ at small $\sigma$ (merging into a single elliptical peak for $\sigma > 1$), while the one-shot Tweedie jump $\mathbb{E}[x \mid y] = y + \sigma^2\nabla_y\log p(y) = (\tanh(y_1/\sigma^2),\, 0)$ kills $y_2$ completely and maps every point onto the convex hull $[-1, 1] \times \{0\}$:

![2D concentric contours and Tweedie jumps for M = {(-1, 0), (+1, 0)}](./figures/tweedie_two_point_2d.png)

*(Figures generated by [tweedie_two_point_plots.jl](./tweedie_two_point_plots.jl).)*
