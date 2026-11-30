

## Example of symmetry/conservation for ReLU scaling

The neural network function is:

$$
f_{W}(x) = w_2^{T}\sigma(W_{1}x)
$$

where $w_2\in \mathbb{R}^m$ and $W_1\in \mathbb{R}^{m \times d}$ and $x\in\mathbb{R}^d$

For training data $(x_i, y_i)_{i=1}^n$ the loss is defined as:

$$
L(W) = \frac{1}{n}\sum_{i=1}^{n}\left(f_{W}(x_{i}) - y_{i}\right)^{2}
$$

Then for $\epsilon\in\mathbb{R}$

$$
g_{\epsilon}(W) = (e^{\epsilon}W_{1}, e^{-\epsilon}w_{2})
$$

is a network symmetry.  Formally, $\mathbb{R}_{>0}$ acts as a Lie group of symmetries under the action $a\cdot W =  (aW_1, a^{-1}w_2)$ .  So the loss is invariant under this action.

$$
L(g_{\epsilon}(W)) = L(W)
$$

Define ("infinitesimal generator of the Lie group"):

$$
X(W) := \left.\frac{d}{d\epsilon} g_{\epsilon}(W)\right|_{\epsilon=0} = (W_{1}, -w_{2})
$$

Using invariance and chain rule:

$$
\left<\nabla_{W}L(W),  X(\theta)\right> = \left.\frac{d}{d\epsilon} L(g_{\epsilon}(W))\right|_{\epsilon=0} =  \left.\frac{d}{d\epsilon}L(W)\right|_{\epsilon=0} = 0
$$

The lhs is:

$\left<\frac{\partial L}{\partial W_1}, W_1\right> - \left<\frac{\partial L}{\partial w_2}, w_2\right>$

so

$\left<\frac{\partial L}{\partial W_1}, W_1\right> = \left<\frac{\partial L}{\partial w_2}, w_2\right>$

Now define:

$$
S(W) = \tfrac{1}{2}\|W_{1}\|_{F}^{2} - \tfrac{1}{2}\|w_{2}\|^{2}
$$

and consider its derivative along gradient flow $\frac{dW}{dt} = -\nabla_W(L(W))$

By the product rule and above definitions/results:

$$
\frac{d}{dt}S(W_{1}(t), w_{2}(t)) = \left<\frac{\partial S}{\partial W_{1}}, \frac{d W_{1}}{dt}\right> +  \left<\frac{\partial S}{\partial w_{2}}, \frac{d w_{2}}{dt}\right> =
\left<W_{1}, -\frac{\partial L}{\partial W_{1}}\right> +  \left<-w_{2}, -\frac{\partial L}{\partial w_{2}}\right> = 0
$$

So $S$ is constant along gradient flow.


* Gradient-Flow Noether Theorem

If $L(W)$ is invariant under $g_{\epsilon}$ then in general:

$$
\left<\nabla_{W}L(W),  X(\theta)\right> = 0
$$

and any function $S(W)$ satisfying $\nabla_WS(W) = X(W)$ is conserved along gradient flow:

$$
\frac{d}{dt}S(W(t)) = 0
$$
