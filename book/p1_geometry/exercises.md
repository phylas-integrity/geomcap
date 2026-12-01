(p1-ex)=
# Exercises for Part I

These exercises use the material of {doc}`01_parameters`, {doc}`02_brep`, {doc}`03_naca4`
and {doc}`04_polylines`. Where an exercise asks for a computation, a few lines of NumPy or JAX
with the geomcap functions named in those chapters suffice.

:::{exercise}
:label: p1-ex-ex-ellipse

Design a parameter space for an elliptical cylinder in the DFG channel
$[0, 2.2]\times[0, 0.41]$ m, with $\theta = (c_x, c_y, a, b)$ (centre and semi-axes along
$x$ and $y$). Choose a box $\Theta$ containing the nominal value $(0.2, 0.2, 0.05, 0.05)$ such
that every ellipse in it keeps a clearance of at least $0.08$ m to each channel wall, and
prove that it does.
:::

:::{solution} p1-ex-ex-ellipse
:class: dropdown

The axis-aligned ellipse occupies $[c_x - a, c_x + a]\times[c_y - b, c_y + b]$, so the four
clearances are $c_x - a$, $2.2 - c_x - a$, $c_y - b$ and $0.41 - c_y - b$, all affine in
$\theta$. As in {prf:ref}`p1-01-prop-cylinder-box`, their minima over a box are attained at
corners. One valid choice is $c_x\in[0.15, 0.25]$, $c_y\in[0.15, 0.25]$,
$a, b\in[0.04, 0.07]$: then $c_x - a\ge 0.08$, $2.2 - c_x - a\ge 1.88$, $c_y - b\ge 0.08$ and
$0.41 - c_y - b\ge 0.09$. In geomcap this would be
`ParamSpace((Param("cx", 0.2, 0.15, 0.25, "m"), Param("cy", 0.2, 0.15, 0.25, "m"),
Param("a", 0.05, 0.04, 0.07, "m"), Param("b", 0.05, 0.04, 0.07, "m")))`.
:::

:::{exercise}
:label: p1-ex-ex-te-angle

Compute the included angle of a symmetric NACA 4-digit section at its closed trailing edge,
as a function of $t$, from {eq}`p1-03-yt`. Evaluate it for NACA 0012.
:::

:::{solution} p1-ex-ex-te-angle
:class: dropdown

Differentiating {eq}`p1-03-yt`,
$y_t'(1) = 5t\,(0.2969/2 - 0.1260 - 2\cdot0.3516 + 3\cdot0.2843 - 4\cdot0.1036)
= 5t\,(-0.24225) = -1.21125\,t$. The upper surface approaches the trailing edge with slope
$-1.21125\,t$ and the lower surface with the opposite slope, so the included angle is
$2\arctan(1.21125\,t)$. For $t = 0.12$ this is $2\arctan(0.14535)\approx 0.289$ rad, about
$16.5^\circ$. The trailing edge is a genuine corner, which is why it is a vertex of the
medial axis in Part II.
:::

:::{exercise}
:label: p1-ex-ex-ngon

Use the shoelace formula to show that the regular $N$-gon inscribed in a circle of radius
$r$ has area $A_N = \tfrac{N}{2}r^2\sin(2\pi/N)$, and that
$\pi r^2 - A_N = \tfrac{2\pi^3}{3}\,\tfrac{r^2}{N^2} + O(N^{-4})$. Compare the order with the
NACA area table of {doc}`03_naca4`.
:::

:::{solution} p1-ex-ex-ngon
:class: dropdown

With $v_i = r(\cos\phi_i, \sin\phi_i)$, $\phi_i = 2\pi i/N$, each shoelace term is
$r^2(\cos\phi_i\sin\phi_{i+1} - \cos\phi_{i+1}\sin\phi_i) = r^2\sin(2\pi/N)$, so
$A_N = \tfrac N2 r^2\sin(2\pi/N)$. With $\sin u = u - u^3/6 + O(u^5)$ and $u = 2\pi/N$,
$A_N = \pi r^2 - \tfrac N2 r^2\,\tfrac{8\pi^3}{6N^3} + O(N^{-4}) = \pi r^2 - \tfrac{2\pi^3}{3}\tfrac{r^2}{N^2}
+ O(N^{-4})$. The error is second order in $1/N$, the same order observed for the
cosine-spaced NACA polygons, which are polygons inscribed in a curve that is smooth in the
parameter $\beta$.
:::

:::{exercise}
:label: p1-ex-ex-centroid

Using Green's theorem as in {prf:ref}`p1-04-prop-shoelace`, derive the centroid of a
counter-clockwise polygon,

$$
\bar x = \frac{1}{6A}\sum_i (x_i + x_{i+1})(x_iy_{i+1} - x_{i+1}y_i),\qquad
\bar y = \frac{1}{6A}\sum_i (y_i + y_{i+1})(x_iy_{i+1} - x_{i+1}y_i).
$$

How does the centroid of a NACA section move when $\alpha$ changes?
:::

:::{solution} p1-ex-ex-centroid
:class: dropdown

$A\bar x = \int_\Omega x\dd x = \tfrac12\oint x^2\dd y$ by Green's theorem with the field
$(0, x^2/2)$. On segment $i$, $x = x_i + t\Delta x$ and $\dd y = \Delta y\dd t$, so
$\tfrac12\int_0^1(x_i + t\Delta x)^2\Delta y\dd t = \tfrac16\Delta y\,(x_i^2 + x_ix_{i+1} + x_{i+1}^2)$.
Expanding, $\Delta y\,(x_i^2 + x_ix_{i+1} + x_{i+1}^2)$ and
$(x_i + x_{i+1})(x_iy_{i+1} - x_{i+1}y_i)$ differ by $x_{i+1}^2y_{i+1} - x_i^2y_i$, which
sums to zero around the closed loop. Summing over the segments therefore gives the formula
for $\bar x$; $\bar y$ follows in the same way with the field $(-y^2/2, 0)$. A rotation is affine, so it maps the
centroid to the centroid: the centroid rotates clockwise by $\alpha$ about the quarter chord
with every other point of the section, by {eq}`p1-03-rotation`.
:::

:::{exercise}
:label: p1-ex-ex-scale

Let all vertices of a closed polyline be scaled about the origin, $v_i\mapsto\lambda v_i$
with $\lambda>0$. Show that `resample_closed_polyline` commutes with the scaling, so that the
derivative of the resampled points with respect to $\lambda$ at $\lambda = 1$ is $X_k$
itself. What is the normal velocity $V\cdot n$ of a resampled point on a segment whose
outward normal is $\nu$?
:::

:::{solution} p1-ex-ex-scale
:class: dropdown

All lengths scale by $\lambda$: $\ell_i\mapsto\lambda\ell_i$, $s_i\mapsto\lambda s_i$,
$L\mapsto\lambda L$ and $\sigma_k\mapsto\lambda\sigma_k$. The segment indices $j_k$ and the
fractions $\tau_k$ are therefore unchanged, and
$X_k\mapsto\lambda v_{j_k} + \tau_k(\lambda v_{j_k+1} - \lambda v_{j_k}) = \lambda X_k$. Hence
$\partial X_k/\partial\lambda = X_k$ at $\lambda = 1$, and its normal component is
$X_k\cdot\nu$, the signed distance from the origin to the line of the segment. Integrated
over the boundary, $\oint X\cdot\nu\dd s = 2A$ (the divergence theorem with the field $x$),
which agrees with $\tfrac{\dd}{\dd\lambda}\lambda^2A = 2A$ at $\lambda = 1$, a first
instance of the Hadamard formula of Part IV.
:::

:::{exercise}
:label: p1-ex-ex-two-routes

The NACA section can be turned into a closed polyline in two ways: (a) `naca4_points(theta,
n)` with large $n$, or (b) `naca4_points(theta, 200)` resampled by arc length to $n$
points. Both give $n$ points. Explain which one satisfies $\phi = 0$ for
`Naca4().sdf()` and why the other one does not, and estimate the size of $|\phi|$ for the
wrong one from the chord-sagitta formula $\kappa h^2/8$ with $h\approx 0.016$ (the largest
segment of the 200-point polygon) and $\kappa$ of order one away from the leading edge.
:::

:::{solution} p1-ex-ex-two-routes
:class: dropdown

`Naca4().sdf()` is the polygon SDF of the 200-point polygon. Route (b) puts points on that
polygon, so $\phi$ is zero up to round-off ({prf:ref}`p1-04-prop-on-polyline`). Route (a)
puts points on the analytic curve, which lies outside the inscribed polygon between its
vertices by up to the sagitta. With $h\approx 0.016$ and $\kappa\sim 1$, $\kappa h^2/8\approx
3\times10^{-5}$; near the leading edge the curvature is larger but the segments are much
shorter. The numerical check of {doc}`04_polylines` measured $6\times10^{-5}$, the same order.
:::
