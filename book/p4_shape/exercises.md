(p4-ex)=
# Exercises for Part IV

These exercises use the boundary velocity $V = \partial X/\partial\theta$, the normal velocity
$V\cdot n$, the Hadamard formula {eq}`p4-02-hadamard` and the implicit route
{eq}`p4-03-implicit`. The normal $n$ points out of the solid.

:::{exercise}
:label: p4-ex-ex-moving-g

Let $J(\theta) = \int_{\Omega(\theta)}g(x,\theta)\dd x$ with $g$ continuously differentiable in
both arguments. Show that
$\partial_\theta J = \int_\Omega\partial_\theta g\dd x + \int_\Gamma g\,V\cdot n\dd s$. Apply
this to $J(c) = \int_{\Omega}|x-c|^2\dd x$ for a disc $\Omega$ centred at $c$, and explain the
result.
:::

:::{solution} p4-ex-ex-moving-g
:class: dropdown

In the proof of {prf:ref}`p4-02-thm-hadamard`, $g(T_t(x), \theta+t) = g(x,\theta) + t(\nabla g\cdot V + \partial_\theta g) + o(t)$,
which adds $\int_\Omega\partial_\theta g$. For the disc, $\partial_cg = -2(x-c)$ integrates to
zero over the disc, and $\int_\Gamma|x-c|^2n\dd s = r^2\int_\Gamma n\dd s = 0$. So
$\partial_cJ = 0$, as it must: $J$ is the polar moment of the disc about its own centre, which
does not depend on where the disc is.
:::

:::{exercise}
:label: p4-ex-ex-perimeter

For a smooth closed curve, the perimeter changes as
$\partial_\theta L = \int_\Gamma\kappa\,V\cdot n\dd s$, with $\kappa$ the curvature (positive
for a convex solid). Verify this for the circle and all three CylinderChannel parameters.
Why is there no tangential term?
:::

:::{solution} p4-ex-ex-perimeter
:class: dropdown

For the circle $\kappa = 1/r$. With $V_r\cdot n = 1$: $\int_\Gamma\tfrac1r\dd s = 2\pi = \partial_r(2\pi r)$.
With $V_{c_x}\cdot n = n_x$: $\tfrac1r\int_\Gamma n_x\dd s = 0$, and similarly for $c_y$; translation
does not change the perimeter. A tangential velocity only relabels points
({prf:ref}`p4-01-lem-intrinsic`), and on a closed curve it changes the length by
$\int_\Gamma\partial_s(V\cdot\tau)\dd s = 0$.
:::

:::{exercise}
:label: p4-ex-ex-box

Let $\Omega$ be the box with half sizes $(a_1, a_2)$ and its SDF $\phi_B$ from Part II.
Compute the implicit normal velocity $-\partial_{a_1}\phi_B$ on each of the four edges (away
from the corners) and use the Hadamard formula to find $\partial_{a_1}A$. Compare with
$A = 4a_1a_2$.
:::

:::{solution} p4-ex-ex-box
:class: dropdown

On the right and left edges the nearest-point structure gives
$\phi_B = |x_1-c_1| - a_1$ near the edge, so $-\partial_{a_1}\phi_B = 1$; on the top and bottom
edges $\phi_B = |x_2-c_2| - a_2$ near the edge, so $-\partial_{a_1}\phi_B = 0$. The Hadamard
integral is $1\cdot2a_2 + 1\cdot2a_2 = 4a_2 = \partial_{a_1}(4a_1a_2)$. The four corners have
zero length and do not contribute, although the normal velocity is undefined there.
:::

:::{exercise}
:label: p4-ex-ex-closed

Show that $\int_\Gamma n\dd s = 0$ for every closed Lipschitz curve, and deduce that the area
of any shape is invariant under the translation velocities $V = e_x, e_y$. Then show, using
{prf:ref}`p4-02-prop-circle`, that `shape_gradient` with $g = 1$ returns exactly zero (up to
rounding) for the CylinderChannel translation parameters at every $n\ge2$.
:::

:::{solution} p4-ex-ex-closed
:class: dropdown

For a constant vector $e$, $\int_\Gamma e\cdot n\dd s = \int_\Omega\nabla\cdot e\dd x = 0$. For the
discrete sum, $V_{c_x}\cdot n = \cos a_i$ and the weights are all equal, so the sum is
$w\sum_i\cos(2\pi i/n) = 0$ for $n\ge2$, a sum of the real parts of the $n$-th roots of unity.
The logged values are of order $10^{-17}$ to $10^{-16}$, which is rounding in a sum of 2000
terms of size $10^{-4}$.
:::

:::{exercise}
:label: p4-ex-ex-ellipse-quad

Sample the ellipse $x = a\cos s$, $y = b\sin s$ at $s_i = 2\pi i/n$ (not equally spaced in arc
length) and use chord weights to approximate its perimeter. Argue that the error is still
$O(n^{-2})$, and explain why it is not exponentially small even though the curve is analytic.
:::

:::{solution} p4-ex-ex-ellipse-quad
:class: dropdown

The chord between consecutive points has length
$|X(s_{i+1})-X(s_i)| = |X'(\bar s)|\Delta s\,(1 + O(\Delta s^2))$ with $\bar s$ the midpoint, so
the chord sum is a midpoint-type rule for $\int|X'(s)|\dd s$ with a relative perturbation of
order $\Delta s^2$ in every term. The periodic midpoint rule itself converges exponentially for
an analytic integrand {cite}`trefethen2014`, but the systematic chord shortening, the same
effect as $\sin(\pi/n)/(\pi/n)$ for the circle, contributes $O(n^{-2})$ and dominates.
:::
