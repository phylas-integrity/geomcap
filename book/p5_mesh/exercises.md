(p5-ex)=
# Exercises for Part V

These exercises use the definitions and results of chapters {ref}`p5-01` to {ref}`p5-04`.
Exercises marked *(code)* are meant to be done with geomcap and NumPy in a notebook.

:::{exercise}
:label: p5-ex-ex-naca-rules

*(code)* Write a list of `PatchRule`s for a hypothetical NACA fluid domain in a box
$[-4, 6]\times[-4, 4]$ m extruded over $z\in[0, w]$, with patches `inlet` ($x = -4$), `outlet`
($x = 6$), `walls` ($y = \pm4$), `front`, `back`, and `body` for everything else. Which rule
kind must `body` use, where must it go in the list, and what does
{prf:ref}`p5-01-prop-order` say about your list?
:::

:::{solution} p5-ex-ex-naca-rules
:class: dropdown

The aerofoil's faces are neither planes perpendicular to an axis nor circular cylinders, so
`body` has to be a catch-all: `PatchRule("body", "any")`. It matches every face, so it must
come last; with it, every face matches at least two names (its own and `body`), and the
hypothesis of {prf:ref}`p5-01-prop-order` fails by construction. The list is order dependent
and correct only in the order given. The price is the one noted in chapter {ref}`p5-01`: a
face that should have been an inlet but is slightly off the plane will silently become `body`
instead of `_untagged`. (geomcap does not build this domain: `Naca4.fluid_brep()` returns
`None`, and Route B names the patches in snappyHexMesh.)
:::

:::{exercise}
:label: p5-ex-ex-tol

Gmsh imports a STEP file whose length unit is millimetres but is told the target unit is
metres incorrectly, so all coordinates come out 1000 times too large. What happens in
`classify_face` with the default rules, and what would happen in the volume gate?
:::

:::{solution} p5-ex-ex-tol
:class: dropdown

The `back` rule ($z = 0$) still matches the back face, but every other plane rule fails
($z = 1000w$ instead of $w$, $x = 2200$ instead of $2.2$, and so on), and the cylinder rule
fails because the distances are $1000r$. Those faces go to `_untagged`, which gate 2 detects.
Independently the volume would be $10^9$ times too large, which gate 3 detects at once; decision
`L3-002` makes exactly this argument for why a unit mismatch cannot pass silently.
:::

:::{exercise}
:label: p5-ex-ex-cap

*(code)* A "cap" tetrahedron has vertices $(0,0,0)$, $(1,0,0)$, $(0,1,0)$ and $(1/3, 1/3, t)$.
Compute its scaled Jacobian as a function of $t$ with `mesh_quality`, and compare the rate at
which it tends to zero with that of the sliver of {prf:ref}`p5-02-ex-sliver-family`. Is the
cap distinguishable from the sliver by its scaled Jacobian alone?
:::

:::{solution} p5-ex-ex-cap
:class: dropdown

The volume is $t/6$ (base area $1/2$, height $t$), so $6V = t$. As $t\to0$ the edge lengths
tend to positive limits; the largest corner product is at $(1,0,0)$ and at $(0,1,0)$, where
the edges have lengths $1$, $\sqrt2$ and $\sqrt{5/9 + t^2}$, with product tending to
$\sqrt{10}/3$. Hence $\operatorname{SJ}\approx\sqrt2\,t\cdot 3/\sqrt{10} = 3t/\sqrt5$, linear in
$t$ like the sliver's $2\sqrt2\,z$. The scaled Jacobian cannot tell the two apart: in both,
all edges and all faces stay bounded away from zero. What differs is the dihedral angles. In
the cap the apex projects inside the opposite face, so the three dihedral angles at the base
edges tend to $0$ and the three at the apex edges tend to $\pi$; in the sliver the four
vertices project onto the corners of a square, so the two dihedral angles at the diagonals
$ab$ and $cd$ tend to $\pi$ and the other four tend to $0$.
:::

:::{exercise}
:label: p5-ex-ex-order

The volume errors of the cylinder solid at $h = 0.005$ and $h = 0.0025$ m are
$1.2334\times10^{-3}$ and $3.1880\times10^{-4}$ relative (chapter {ref}`p5-03`). Predict the error at
$h = 0.00125$ m assuming exact second order, and compare with the logged
$7.7758\times10^{-5}$. What observed order does the logged value imply?
:::

:::{solution} p5-ex-ex-order
:class: dropdown

Second order predicts $3.1880\times10^{-4}/4 = 7.970\times10^{-5}$, 2.5 % above the logged
value. The observed order is $\ln(3.1880\times10^{-4}/7.7758\times10^{-5})/\ln 2 = 2.036$, the
value the gate logged.
:::

:::{exercise}
:label: p5-ex-ex-hole

A closed, consistently oriented triangle surface of genus 0 has $V$ vertices. Show that it has
exactly $2V - 4$ triangles and $3V - 6$ edges. Then remove $k$ triangles that share no edge with
one another; how do $B$ and $\chi$ change?
:::

:::{solution} p5-ex-ex-hole
:class: dropdown

$\chi = V - E + F = 2$ and $3F = 2E$ give $V - F/2 = 2$, so $F = 2V - 4$ and $E = 3V - 6$.
Removing a triangle that shares no edge with another removed triangle turns its three edges
into boundary edges and removes one face, keeping $V$ and $E$: so $B = 3k$ and
$\chi = 2 - k$. This matches $\chi = 2 - 2g - b$ with $g = 0$ and $b = k$ boundary loops, provided
the removed triangles also share no vertex (otherwise two loops touch at a vertex and the
vertex is no longer manifold).
:::
