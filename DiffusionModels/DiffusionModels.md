# Diffusion Models and Flow Matching

*Convention: $t \in [0, 1]$ with $p_0$ the simple noise distribution (e.g. $\mathcal{N}(0, I)$), $q_1$ the true data distribution, and $p_1$ the model/path endpoint approximating $q_1$. (Diffusion papers often use the opposite convention, $t = 0$ data to $t = T$ noise.)*

## Normalising Flows

Normalising Flows model a data distribution $q_1(x)$ by learning an invertible $\phi: \mathbb{R}^D \to \mathbb{R}^D$ with $p_1 = [\phi]_\#(p_0)$ where $p_0$ is e.g. Gaussian noise. If we know $\phi$, then given any $x_0 \sim p_0$ we have not only $x_1 = \phi(x_0)$ but also
$$
p_1(x_1) = \frac{p_0(x_0)}{|\mathrm{det}(\nabla_x\phi(x_0))|}
$$

### Continuous Normalising Flows (CNFs)

Composing $K$ residual flow layers $\phi_k(x) = x + \delta\, u_k(x)$ with $\delta = 1/K$ is forward Euler discretisation (a ResNet with skip connections). Taking $K \to \infty$ gives an ODE
$$
\frac{dx_t}{dt} = u_t(x_t), \qquad x_t = \phi_t(x_0)
$$
whose solutions are fixed points of the Picard operator $x_t = x_0 + \int_0^t u_s(x_s)\,ds$; by Picard–Lindelöf (Banach fixed-point theorem), $u_t$ being continuous in $t$ and Lipschitz in $x$ guarantees unique non-crossing trajectories and hence invertibility of $\phi_t$.

Given a velocity field $u_t(x)$ and $p_0(x)$, the **continuity (transport) equation** governs the evolution of $p_t(x)$ at a fixed spatial point $x$ (partial derivative holding $x$ fixed):
$$
\frac{\partial p_t(x)}{\partial t} + \nabla_x \cdot (p_t(x)u_t(x)) = 0
$$
Taking the *total* derivative along a trajectory $x_t = \phi_t(x_0)$ cancels the advection term $-\langle \nabla_x p_t, u_t \rangle$ against $\langle \nabla_x p_t, \dot{x}_t \rangle$, yielding
$$
\frac{d}{dt}\log p_t(x_t) = -(\nabla_x \cdot u_t)(x_t) \quad\implies\quad \log p_1(x_1) = \log p_0(x_0) - \int_0^1 (\nabla_x \cdot u_t)(x_t)\,dt
$$
Note that in $D \ge 2$, the continuity equation is a consistency constraint rather than a unique definition of $u_t$ given $p_t$: adding any field $v_t$ with divergence-free flux $\nabla_x \cdot (p_t v_t) = 0$ (e.g. a rotation on an isotropic Gaussian) leaves $p_t$ unchanged.

## Diffusion Models

Diffusion models comprise denoising steps to allow sampling from $q_1$ but don't directly compute $p_1(x)$, solving an easier version of the problem, which is why they are used for hard real-world applications. However a diffusion model implies a continuous normalising flow. In the $t \in [0, 1]$ convention ($t = 1$ data, $t = 0$ noise), the noising SDE runs backward from $t = 1$ to $t = 0$ ($\mathrm{d}t < 0$):
$$
dx_t = f(x_t,t)\,dt + g(t)\,d\bar{w}_t \qquad (t: 1 \to 0)
$$
The score function is $s(x, t) = \nabla_{x}\log p_t(x)$ for $t \in [0, 1]$. If $p_1 = q_1$ is the data distribution and $p_t$ is induced by the noising SDE, then by the Fokker–Planck equation the same marginal path $p_t$ satisfies the continuity equation with the probability flow ODE
$$
\frac{dx_t}{dt} = u_t(x_t) = f(x_t, t) + \tfrac{g(t)^2}{2}s(x_t, t)
$$
*(The $+$ sign reflects $t$ increasing from noise to data; in the reversed convention where noising runs forward $0 \to T$, this is $f - \frac{g^2}{2}s$ integrated from $T$ to $0$.)* Integrating this forward from $t = 0$ to $t = 1$ gives $\phi$.

## Flow Matching (FM)

Training CNFs by maximum likelihood requires simulating the ODE at every step. **Flow Matching** instead trains $u_\theta(t, x)$ simulation-free by regressing onto a vector field $u_t(x)$ that generates a probability path $p_t$ from $p_0$ to $p_1 \approx q_1$:
$$
\mathcal{L}_{\text{FM}}(\theta) = \mathbb{E}_{t \sim \mathcal{U}[0,1],\, x \sim p_t}\!\left[\|u_\theta(t, x) - u_t(x)\|^2\right]
$$
This is intractable directly because we don't know $u_t(x)$ or $p_t(x)$.

### Conditional Flow Matching (CFM)

**Bottom-up recipe (how it works in practice):**
1. **Pick a simple conditional path** $\phi_t(x_0 \mid x_1)$ from a noise point $x_0 \sim p_0$ to a data point $x_1 \sim q_1$, e.g. an affine Gaussian flow $\phi_t(x_0 \mid x_1) = \mu_t(x_1) + \sigma_t(x_1)x_0$ (with straight-line interpolation $x_t = (1-t)x_0 + t x_1$ as the simplest case).
2. **Differentiate in $t$ to get the conditional velocity:**
   $$u_t(x \mid x_1) \triangleq \left.\frac{d}{dt}\phi_t(x_0 \mid x_1)\right|_{x_0 = \phi_t^{-1}(x \mid x_1)}$$
   For the affine Gaussian path this is $u_t(x \mid x_1) = \frac{\dot{\sigma}_t(x_1)}{\sigma_t(x_1)}(x - \mu_t(x_1)) + \dot{\mu}_t(x_1)$; for straight lines it is simply $\dot{x}_t = x_1 - x_0$.
3. **Regress $u_\theta(t, x_t)$ onto $u_t(x_t \mid x_1)$ by MSE** over random $t \sim \mathcal{U}[0, 1]$, $x_0 \sim p_0$, $x_1 \sim q_1$, with $x_t = \phi_t(x_0 \mid x_1)$:
   $$\mathcal{L}_{\text{CFM}}(\theta) = \mathbb{E}_{t,\, x_1 \sim q_1,\, x_t \sim p_t(\cdot \mid x_1)}\!\left[\|u_\theta(t, x_t) - u_t(x_t \mid x_1)\|^2\right] = \mathbb{E}_{t,\, x_0 \sim p_0,\, x_1 \sim q_1}\!\left[\|u_\theta(t, x_t) - \dot{\phi}_t(x_0 \mid x_1)\|^2\right]$$
4. **Sample** by drawing $x_0 \sim p_0$ and integrating $\frac{dx_t}{dt} = u_\theta(t, x_t)$ from $t = 0$ to $t = 1$.

**Why step 3 learns the right marginal vector field for step 4:**
Define the marginal probability path as a mixture over data samples $x_1 \sim q_1$:
$$
p_t(x) = \int q_1(x_1)\, p_t(x \mid x_1)\,dx_1
$$
with $p_0(x \mid x_1) = p_0(x)$ and $p_1(x \mid x_1) = \mathcal{N}(x;\, x_1, \sigma_{\min}^2 I) \xrightarrow{\sigma_{\min} \to 0} \delta_{x_1}(x)$ (so $p_1$ is a slightly smoothed version of $q_1$, approaching $q_1$ as $\sigma_{\min} \to 0$).

For *any* conditional vector field $u_t(x \mid x_1)$ satisfying the continuity equation for $p_t(x \mid x_1)$, the posterior-weighted average (analogous to EM responsibilities)
$$
u_t(x) = \int u_t(x \mid x_1)\,\frac{p_t(x \mid x_1) q_1(x_1)}{p_t(x)}\,dx_1 = \mathbb{E}_{x_1 \sim p_{1 \mid t}(\cdot \mid x)}\!\left[u_t(x \mid x_1)\right]
$$
satisfies the continuity equation for the marginal path $p_t(x)$. Because the MSE minimiser is the posterior expectation and the joint factorises either way as $p_t(x)\,p_{1 \mid t}(x_1 \mid x) = q_1(x_1)\,p_t(x \mid x_1)$, $\mathcal{L}_{\text{CFM}}(\theta)$ and $\mathcal{L}_{\text{FM}}(\theta)$ have the exact same gradients—avoiding any need to compute the intractable posterior $p_{1 \mid t}$ or normaliser $p_t(x)$.

### Affine Gaussian Flows

The standard choice of conditional flow maps $x_0 \sim p_0 = \mathcal{N}(0, I)$ by an **affine transform** (scaling + translation, like the VAE reparameterisation trick):
$$
\phi_t(x_0 \mid x_1) = \sigma_t(x_1)\, x_0 + \mu_t(x_1)
$$
with smooth schedules $\mu_t(x_1) \in \mathbb{R}^D$ and $\sigma_t(x_1) > 0$ satisfying the boundary conditions $\mu_0 = 0, \sigma_0 = 1$ (so $p_0(\cdot \mid x_1) = \mathcal{N}(0, I)$) and $\mu_1 = x_1, \sigma_1 = \sigma_{\min}$ (so $p_1(\cdot \mid x_1) = \mathcal{N}(x_1, \sigma_{\min}^2 I) \to \delta_{x_1}$).

Because affine maps preserve Gaussianity and invert trivially as $\phi_t^{-1}(x \mid x_1) = \frac{x - \mu_t(x_1)}{\sigma_t(x_1)}$, we get both a closed-form conditional density $p_t(x \mid x_1) = \mathcal{N}(x;\, \mu_t(x_1), \sigma_t(x_1)^2 I)$ and a closed-form velocity field:

- **Lagrangian form** (following a noise sample $x_0$ along $x_t = \sigma_t x_0 + \mu_t$):
  $$\frac{dx_t}{dt} = \dot{\sigma}_t(x_1)\, x_0 + \dot{\mu}_t(x_1)$$
- **Eulerian form** (substituting $x_0 = \frac{x - \mu_t(x_1)}{\sigma_t(x_1)}$):
  $$u_t(x \mid x_1) = \frac{\dot{\sigma}_t(x_1)}{\sigma_t(x_1)}\bigl(x - \mu_t(x_1)\bigr) + \dot{\mu}_t(x_1)$$

Geometrically, $\dot{\mu}_t$ translates the Gaussian cloud toward $x_1$ while $\frac{\dot{\sigma}_t}{\sigma_t}(x - \mu_t)$ contracts it radially inward toward $\mu_t$ with zero swirl. In CFM training, regressing $u_\theta(t, x_t)$ directly onto the Lagrangian velocity $\dot{\sigma}_t x_0 + \dot{\mu}_t$ avoids dividing by $\sigma_t$, so $\sigma_{\min} = 0$ is numerically well-behaved.

**Two key schedules:**
- **Linear / Conditional OT:** $\mu_t(x_1) = t x_1$, $\sigma_t(x_1) = 1 - (1 - \sigma_{\min})t$. Gives constant-speed straight lines $x_t = (1 - (1 - \sigma_{\min})t)x_0 + t x_1$ with velocity $\dot{x}_t = x_1 - (1 - \sigma_{\min})x_0$ (or $u_t(x \mid x_1) = \frac{x_1 - (1 - \sigma_{\min})x}{1 - (1 - \sigma_{\min})t}$). At $\sigma_{\min} = 0$, $x_t = (1-t)x_0 + t x_1$ and $\dot{x}_t = x_1 - x_0$.
- **Variance-Preserving (VP) Diffusion:** $\mu_t(x_1) = \alpha_t x_1$, $\sigma_t(x_1) = \sqrt{1 - \alpha_t^2}$ ($\alpha_0 = 0 \to \alpha_1 = 1$). Preserves variance along the path, but produces curved trajectories requiring more ODE steps at inference time.

**Crossing-paths caveat:** Although conditional paths for a *single* $x_1$ are straight and non-crossing, sampling $x_0 \sim p_0$ and $x_1 \sim q_1$ independently causes paths targeting *different* data points to cross. Since the marginal ODE cannot have crossing trajectories, averaging conflicting conditional velocities bends the marginal paths and increases CFM gradient variance—motivating Optimal Transport (OT) couplings to pair $x_0$ and $x_1$.

### Couplings & Mini-batch Optimal Transport

Generalising the CFM conditioning variable from $z = x_1$ (**one-sided**) to both endpoints $z = (x_0, x_1)$ (**two-sided**) sampled from a joint **coupling** $\pi(x_0, x_1)$ with marginals $p_0$ and $q_1$ (allowing non-Gaussian $p_0$ and correlated pairings $\pi \neq p_0 \otimes q_1$) gives:
$$
\mathcal{L}_{\text{CFM}}(\theta) = \mathbb{E}_{t \sim \mathcal{U}[0,1],\, (x_0, x_1) \sim \pi(x_0, x_1)}\!\left[\|u_\theta(t, x_t) - (x_1 - x_0)\|^2\right], \qquad x_t = (1 - t)x_0 + t x_1
$$
The **Optimal Transport (OT) coupling** chooses $\pi$ to minimise total squared travel distance,
$$
\pi^* \in \arg\inf_{\pi \in \Pi(p_0, q_1)} \int \|x_1 - x_0\|_2^2\,d\pi(x_0, x_1)
$$
which eliminates crossing straight-line paths (uncrossing intersecting segments strictly lowers total squared length), yielding straighter marginal ODE trajectories and lower training variance.

**Mini-batch OT:** Since exact continuous OT is intractable, at each training step we draw $B$ samples $\{x_0^{(i)}\}_{i=1}^B \sim p_0$ and $\{x_1^{(j)}\}_{j=1}^B \sim q_1$, form the $B \times B$ cost matrix $C_{ij} = \|x_1^{(j)} - x_0^{(i)}\|_2^2$, and find a transport plan $\gamma \in \mathbb{R}_{\ge 0}^{B \times B}$ with uniform marginals $\gamma \mathbf{1} = \gamma^\top \mathbf{1} = \frac{1}{B}\mathbf{1}$ (rewiring which $x_0^{(i)}$ pairs with which $x_1^{(j)}$, while keeping the conditional paths straight lines):

- **Exact linear assignment (Hungarian / EMD):** minimises $\sum_{i,j} C_{ij}\gamma_{ij}$ directly, returning a sparse 1-to-1 permutation. Costs $O(B^3)$ worst-case on CPU—fast and exact for small/moderate batches ($B \lesssim 256\text{--}512$).
- **Sinkhorn algorithm (entropic OT):** adds an entropy regularisation penalty $\varepsilon > 0$ so the problem becomes strictly convex:
  $$
  \gamma_\varepsilon^* = \arg\min_{\gamma \in \Pi(\frac{1}{B}\mathbf{1},\, \frac{1}{B}\mathbf{1})} \sum_{i,j} C_{ij}\gamma_{ij} + \varepsilon \sum_{i,j} \gamma_{ij}(\log \gamma_{ij} - 1)
  $$
  By Lagrange multipliers, the unique optimum has the diagonal scaling form $\gamma_\varepsilon^* = \mathrm{diag}(a)\,K\,\mathrm{diag}(b)$ with Gibbs kernel $K_{ij} = \exp(-C_{ij}/\varepsilon)$, found by alternating row/column normalisations (with $r = c = \frac{1}{B}\mathbf{1}$):
  $$
  a \leftarrow \frac{r}{K b}, \qquad b \leftarrow \frac{c}{K^\top a}
  $$
  *(elementwise division; run in log-space for numerical stability at small $\varepsilon$)*. Each iteration is just two $O(B^2)$ matrix-vector products, so it **parallelises on GPUs** and scales much better than Hungarian for large $B$. Training pairs $(x_0^{(i')}, x_1^{(j')})$ are then sampled from the resulting soft plan $\gamma_\varepsilon^*$: smaller $\varepsilon$ sharpens $\gamma_\varepsilon^*$ toward the exact 1-to-1 permutation (slower convergence), while larger $\varepsilon$ converges faster but blurs pairings back toward independent sampling.

## Proof: Push-Forward Flows Satisfy the Continuity Equation

Given any smooth invertible flow $\phi_t$ (either marginal $\phi_t$, or conditional $\phi_t(\cdot \mid x_1)$ with $x_1$ held fixed) with push-forward density $p_t = [\phi_t]_\# p_0$ and velocity defined by $\frac{d}{dt}\phi_t(x_0) = u_t(\phi_t(x_0))$, the pair $(p_t, u_t)$ satisfies the continuity equation automatically.

### Method 1: Test functions + integration by parts
For any smooth, compactly supported test function $f: \mathbb{R}^D \to \mathbb{R}$, the push-forward definition gives
$$
\int_{\mathbb{R}^D} f(x)\, p_t(x)\,dx = \int_{\mathbb{R}^D} f\bigl(\phi_t(x_0)\bigr)\, p_0(x_0)\,dx_0
$$
Differentiating both sides with respect to $t$:
- **LHS:** $\int f(x)\,\frac{\partial p_t(x)}{\partial t}\,dx$.
- **RHS:** apply the chain rule, substitute $\dot{\phi}_t(x_0) = u_t(\phi_t(x_0))$, push forward $x = \phi_t(x_0)$ back to $p_t$, and integrate by parts (boundary terms vanish by compact support):
  $$
  \begin{aligned}
  \frac{d}{dt}\int f\bigl(\phi_t(x_0)\bigr)\, p_0(x_0)\,dx_0
  &= \int \left\langle \nabla f\bigl(\phi_t(x_0)\bigr),\, u_t\bigl(\phi_t(x_0)\bigr) \right\rangle p_0(x_0)\,dx_0 \\
  &= \int \langle \nabla f(x),\, u_t(x) \rangle\, p_t(x)\,dx \\
  &= -\int f(x)\,\nabla_x \cdot \bigl(u_t(x)\, p_t(x)\bigr)\,dx
  \end{aligned}
  $$
Equating LHS and RHS gives $\int f(x)\bigl[\frac{\partial p_t(x)}{\partial t} + \nabla_x \cdot (u_t(x)\,p_t(x))\bigr]\,dx = 0$ for all such $f$, hence
$$
\frac{\partial p_t(x)}{\partial t} + \nabla_x \cdot \bigl(u_t(x)\, p_t(x)\bigr) = 0
$$
*(This weak-form proof avoids Jacobians and remains valid in the distributional sense even as $\sigma_{\min} \to 0$.)*

### Method 2: Change-of-variables + Jacobi's formula
Let $x_t = \phi_t(x_0)$ and $J_t(x_0) \triangleq \nabla_{x_0}\phi_t(x_0)$. From change-of-variables, $\log p_t(x_t) = \log p_0(x_0) - \log|\det J_t(x_0)|$. Differentiating $J_t$ in $t$ gives $\dot{J}_t(x_0) = \nabla_{x_0}(u_t(\phi_t(x_0))) = (\nabla_x u_t)(x_t)\,J_t(x_0)$. By Jacobi's formula $\frac{d}{dt}\log|\det J_t| = \mathrm{Tr}(J_t^{-1}\dot{J}_t)$ and cyclicity of trace:
$$
\frac{d}{dt}\log p_t(x_t) = -\mathrm{Tr}\!\left(J_t^{-1}(\nabla_x u_t)(x_t)\,J_t\right) = -(\nabla_x \cdot u_t)(x_t)
$$
Multiplying by $p_t(x_t)$ and expanding the total derivative $\frac{d}{dt}p_t(x_t) = \frac{\partial p_t}{\partial t} + \langle \nabla_x p_t, u_t \rangle$ gives
$$
\frac{\partial p_t}{\partial t} = -p_t(\nabla_x \cdot u_t) - \langle \nabla_x p_t, u_t \rangle = -\nabla_x \cdot (u_t p_t)
$$
