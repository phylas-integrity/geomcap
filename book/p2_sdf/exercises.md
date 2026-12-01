(p2-ex)=
# Exercises for Part II

These exercises use the material of {doc}`01_eikonal`, {doc}`02_polygon_sdf`,
{doc}`03_booleans` and {doc}`04_medial_axis`. The geomcap functions named in those chapters
(`circle_sdf`, `box_sdf`, `polygon_sdf`, the booleans, `rotate`, `safe_norm`) are enough for
the computational parts.

:::{exercise}
:label: p2-ex-ex-segment-sdf

The *capsule* (stadium) is the set of points within distance $\rho$ of the segment $[a, b]$.
Show that its signed distance is $\phi(x) = \operatorname{dist}(x, [a,b]) - \rho$, using
{prf:ref}`p2-02-lem-segment`. Where is its medial axis, and what is $\nabla\phi$ off it?
:::

:::{solution} p2-ex-ex-segment-sdf
:class: dropdown

The capsule is the union of the discs of radius $\rho$ centred on the segment, and its
boundary is the set of points at distance exactly $\rho$ from the segment. For $x$ at
distance $\delta$ from the segment with nearest point $q$, the nearest boundary point is
$q + \rho\,(x - q)/|x - q|$, at distance $|\delta - \rho|$, and $x$ is inside iff
$\delta\le\rho$; this is the disc argument of {doc}`01_eikonal` with the centre replaced by
$q$. Hence $\phi = \delta - \rho$. The medial axis is the segment $[a, b]$ itself, where the
nearest point is not unique (two points on opposite sides, or a whole arc at the ends). Off
it, $\nabla\phi = (x - q)/|x - q|$, the same as the gradient of the distance to the segment.
:::

:::{exercise}
:label: p2-ex-ex-halfplane-union

Let $A$ be the half-plane $y\le 0$ and $B$ the half-plane $x\le 0$, so that $A\cup B$ is
the plane minus the open first quadrant. Compute the exact signed distance of $A\cup B$ in
the third quadrant ($x<0$, $y<0$) and compare it with $\min(\phi_A, \phi_B) = \min(y, x)$.
Where is the error largest?
:::

:::{solution} p2-ex-ex-halfplane-union
:class: dropdown

The boundary of $A\cup B$ is the two positive half-axes, which meet at the origin. A point
$(x, y)$ in the third quadrant has the origin as its nearest boundary point (the half-axes
start there and point away), so $\phi_\cup = -\sqrt{x^2 + y^2}$, while
$\min(\phi_A,\phi_B) = \min(x, y)$, which is $-\max(|x|,|y|)$. The ratio
$\sqrt{x^2+y^2}/\max(|x|,|y|)$ is largest, $\sqrt2$, on the diagonal $x = y$: the minimum
underestimates the depth by up to a factor $\sqrt2$, in agreement with
{prf:ref}`p2-03-thm-union` (3).
:::

:::{exercise}
:label: p2-ex-ex-smooth-gradient

For the smooth union of two half-planes whose boundaries cross at angle $\gamma$ (so the
outward normals $n_A$ and $n_B$ make angle $\gamma$), find the minimum of
$|\nabla\operatorname{smin}_k(\phi_A,\phi_B)|$ over the plane. Check the result for the two
discs of {doc}`03_booleans` against the minimum printed
in the numerical check there, where the circles cross with outward normals at $60^\circ$.
:::

:::{solution} p2-ex-ex-smooth-gradient
:class: dropdown

By {prf:ref}`p2-03-prop-smin`, $\nabla\operatorname{smin}_k = h\,n_A + (1-h)\,n_B$ with
$h\in[0,1]$, whose squared length is $h^2 + (1-h)^2 + 2h(1-h)\cos\gamma$. It is minimal at
$h = \tfrac12$, on the line $\phi_A = \phi_B$, with value $\sqrt{(1+\cos\gamma)/2} =
|\cos(\gamma/2)|$. For two half-planes this minimum is attained along the whole bisector. For
the discs, the outward normals at a crossing point, $(\pm0.5, 0.866)$, make an angle of
$60^\circ$, so near the crossing the formula gives $\cos 30^\circ\approx0.866$. But the line
$\phi_A = \phi_B$ (the $y$-axis) lies in the blend all along, and towards the centre of the
overlap the two normals become opposite: at the origin $n_A = (1, 0)$ and $n_B = (-1, 0)$,
so the gradient of the smooth union vanishes there. The minimum over the plane is therefore
0, at the origin. The numerical check found $0.030$ as the minimum over its random points,
consistent with this.
:::

:::{exercise}
:label: p2-ex-ex-reflex

The star of {doc}`02_polygon_sdf` has 7 convex and 7 reflex vertices. Using
{prf:ref}`p2-04-prop-vertex`, predict which of its vertices carry an interior and which an
exterior branch of the medial axis, and compare with the left panel of the figure in
{doc}`04_medial_axis`.
:::

:::{solution} p2-ex-ex-reflex
:class: dropdown

The tips (radius 1) are convex, with interior angle well below $\pi$, so each carries an
interior branch along its bisector, running towards the centre. The inner vertices (radius
0.45) are reflex from the inside, so each carries an exterior branch along the bisector of
the notch, running outward. The figure shows exactly 7 interior branches meeting at the
centre and 7 exterior rays in the notches.
:::

:::{exercise}
:label: p2-ex-ex-nan

A user writes the SDF of an ellipse-like shape as
`phi = lambda x: jnp.linalg.norm(x / jnp.array([2.0, 1.0])) - 1.0` and evaluates
`jax.grad(phi)` on a grid that contains the origin. What happens at the origin, and what
two things would you change? (Consider both the NaN and the eikonal property.)
:::

:::{solution} p2-ex-ex-nan
:class: dropdown

At the origin the argument of the norm is zero and `jnp.linalg.norm` has a NaN gradient
there, as in the numerical check of {doc}`04_medial_axis`; any sum over the grid that
includes this gradient becomes NaN. First, use `safe_norm` instead, which gives the
conventional zero gradient. Second, the function is not a signed distance at all: it is a
circle's SDF composed with a non-uniform scaling, whose gradient has length between $1/2$ and
$1$ ({doc}`03_booleans`). It has the right zero set, but the mask built from it would have a
transition layer whose width varies around the boundary by a factor of two. For an exact
distance, build the ellipse as a polygon and use `polygon_sdf`.
:::

:::{exercise}
:label: p2-ex-ex-orientation-free

`polygon_sdf` does not require a particular orientation. Prove that reversing the vertex order
does not change $\phi$, by following the orientation sign $o$ and the sign of $e\times w$ in
{eq}`p2-02-perp` under the reversal.
:::

:::{solution} p2-ex-ex-orientation-free
:class: dropdown

Reversing the order maps each edge $[v_k, v_{k+1}]$ to the edge $[v_{k+1}, v_k]$, so the set
of segments, the distances and the even-odd count are unchanged. For the perpendicular
branch, the edge vector becomes $e' = -e$ and its start point $v_{k+1}$, so
$w' = p - v_{k+1} = w - e$ and $e'\times w' = -e\times(w - e) = -e\times w$. The shoelace
area changes sign, so $o' = -o$. The product $-o'\,e'\times w'/|e'| = -o\,e\times w/|e|$ is
unchanged. The numerical check of {doc}`02_polygon_sdf` confirms this on three polygons in
both orientations.
:::
