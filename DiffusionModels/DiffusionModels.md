# Diffusion Models

## Normalising Flows

Normalising Flows is concerned with modeling a data distribution $p_0(x)$ by learning an invertible $\phi: \mathbb{R}^D \to \mathbb{R}^D$ with $p_0 = [\phi]_\#(p_T)$ where $p_T$ is e.g. Gaussian noise.  If we know this then given any $x_T \sim p_T$ we have not only $x_0 = \phi(x_T)$ but also
$$
p_0(x_0) = \frac{p_T(x_T)}{|\mathrm{det}(\nabla_x\phi(x_T))|}
$$
Diffusion models comprise denoising steps to allow sampling from $p_0$ but don't directly compute $p_0(x)$ so they solve an easier version of the problem, which is why they are used for the hard real-world applications.  However a diffusion model implies a normalising flow.  For a diffusion model
$$
dx_t = f(x_t,t)dt + g(t)dw_t
$$
<!-- The reverse process is -->
<!-- $$ -->
<!-- dx_t = \left(f(x_t, t) - g(t)^2\nabla_{x_t}\log p_t(x_t)\right)dt + g(t)d\bar{\omega}_t -->
<!-- $$ -->
The score function is $s(x, t) = \nabla_{x}\log p_t(x)$ as $t\in [0,T]$.  Given any velocity field $v(x, t)$ and any $p_0(x)$ then the continuity equation determines the evolution of the density in time, $p_t(x)$, and is
$$
\frac{\partial p_t(x)}{\partial t} + \nabla_x \cdot (p_t(x)v(x,t)) = 0
$$
If $p_0$ is given as the data distribution and $p_t(x_t)$ is given by the forward SDE then it can be shown by Fokker Plank that
$$
\frac{dx}{dt} = v(x, t) = f(x, t) - \tfrac{g(t)^2}{2}s(x, t)
$$
Integrating this from $T$ to $0$ gives $\phi$.
