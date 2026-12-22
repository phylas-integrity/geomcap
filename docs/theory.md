# Theory in brief

This page states the definitions and equations geomcap implements and points to the chapter of
the [theory book](https://phylas-integrity.github.io/geomcap/theory/) that derives and
tests each one. The book's notebooks are committed with their outputs, and its bibliography
([`book/references.bib`](https://github.com/phylas-integrity/geomcap/blob/main/book/references.bib))
is the only source of the references below.

## Parameters and geometry

A geometry is a point `theta` in a box-bounded parameter space `Theta` (class `ParamSpace`),
with a nominal value and a unit for each coordinate. The shipped shapes are the circular
cylinder `theta = (cx, cy, r)` of the DFG 2D-1 benchmark (Schäfer et al., 1996) and the NACA
4-digit section `theta = (m, p, t, alpha)` (Jacobs et al., 1933). The solid is an extrusion
of a planar region `Omega(theta)` along z. The exact B-rep is built by OCCT; the differentiable
representation is the signed distance function below. Book: part I.

## Signed distance function

`phi(x, theta)` is the distance from `x` to the boundary of `Omega(theta)`, negative inside:

```text
phi(x) = -dist(x, dOmega)   for x in Omega,        phi(x) = +dist(x, dOmega)   otherwise.
```

Away from the medial axis it satisfies the eikonal equation `|grad phi| = 1`. For a circle
`phi = |x - c| - r`. For a closed polygon the distance is the minimum over edges, and the sign
comes from the winding number (Hormann and Agathos, 2001). Unions, intersections and
differences are `min`, `max` and `max(a, -b)`, with smooth variants for differentiation. The
non-differentiable set of `phi` is the medial axis, which the book treats explicitly.
Reference for level-set methods: Osher and Fedkiw (2003). Book: part II.

## Smoothed solid mask

```text
chi(x, theta) = (1 - tanh(phi(x, theta) / eps)) / 2,        eps = 1.5 h.
```

`chi` is 1 in the solid, 0 in the fluid, and differentiable in `theta` through `phi`. Its
integral over a grid is a quadrature of the solid area with an error that falls at second order
in `h` when `eps` scales with `h` ([tutorial 1](tutorial/01-parameters-to-mask.md)). Book: part III.

## Shape derivatives

For a functional `J(theta) = integral over Gamma of g ds` or a domain integral, the Hadamard
structure theorem (Sokolowski and Zolésio, 1992; Delfour and Zolésio, 2011) reduces the
derivative to a boundary integral of the normal velocity of the boundary:

```text
dJ/dtheta_j = integral_Gamma  g * (V_j . n)  ds,             V_j = dX/dtheta_j,
V_n,j = -(d phi / d theta_j) / |grad phi|   on phi = 0.
```

geomcap computes `V_n` twice, from the explicit boundary parametrisation `X(theta)` and from
the implicit relation with `phi`, and the tests require the two to agree
([tutorial 2](tutorial/02-shape-derivatives.md)). Book: part IV.

## Meshing

Surface and tetrahedral meshes come from Gmsh (Geuzaine and Remacle, 2009) with
patches tagged by geometric rules (`plane`, `cylinder`, `any`); a fallback for leaky surfaces
uses TetWild (Hu et al., 2020). Tetrahedron quality is reported with algebraic metrics
(Knupp, 2001), and the volume of the mesh is checked against the B-rep. Book: part V.

## Flow and the benchmark

The solver is OpenFOAM (Weller et al., 1998) running the steady incompressible
Navier-Stokes equations with SIMPLE-type pressure-velocity coupling (Patankar and Spalding,
1972; Van Doormaal and Raithby, 1984). The inflow is the parabolic profile
`U(y) = 4 U_max y (H - y) / H^2`, and force coefficients are
`C = 2 F / (rho U_mean^2 D)` with `F` the force per unit depth, as in the benchmark. The
reference values and the observed convergence orders are in [Validation](validation.md).
Book: part VI.

## Uncertainty quantification

Priors are products of independent marginals centred on the nominal value, built from explicit
tolerances: normal, normal truncated at `k` sigma, or uniform. For the truncated normal the
variance of the distribution actually sampled is `sigma^2 v(k)` with
`v(k) = 1 - 2 k phi_N(k) / (2 Phi_N(k) - 1)`, where `phi_N` and `Phi_N` are the standard
normal density and distribution function. Samples are scrambled Sobol points
(Sobol, 1967; Owen, 1997; Joe and Kuo, 2008) mapped through the inverse CDF. Monte Carlo
moments carry percentile-bootstrap intervals (Efron, 1979; Efron and Tibshirani, 1993). The
first-order estimate uses central differences of `J` at the prior mean:

```text
mean J ~ J(theta_bar),    Var J ~ g^T Sigma g,    g_i = (J(theta_bar + h_i e_i) - J(theta_bar - h_i e_i)) / (2 h_i),
```

and the variance share of parameter `i` is `g_i (Sigma g)_i / (g^T Sigma g)`. Book: part VII,
[tutorial 3](tutorial/03-shape-uncertainty.md).

## Data exchange

GLB stores positions as float32. A float64 field `v` is written as the pair
`hi = float32(v)`, `lo = float32(v - float64(hi))` and restored as `hi + lo`, an error-free
splitting in the sense of Dekker (1971). Book: part VIII.

## References

Only works that appear in the book's bibliography are cited.

- Delfour, M. C. and Zolésio, J.-P. (2011). *Shapes and Geometries*. SIAM.
- Dekker, T. J. (1971). A floating-point technique for extending the available precision. *Numerische Mathematik*.
- Efron, B. (1979). Bootstrap methods: another look at the jackknife. *The Annals of Statistics*.
- Efron, B. and Tibshirani, R. J. (1993). *An Introduction to the Bootstrap*. Springer.
- Geuzaine, C. and Remacle, J.-F. (2009). Gmsh: a 3-D finite element mesh generator with built-in pre- and post-processing facilities. *Int. J. Numer. Methods Eng.*
- Hormann, K. and Agathos, A. (2001). The point in polygon problem for arbitrary polygons. *Computational Geometry*.
- Hu, Y., Schneider, T., Wang, B., Zorin, D. and Panozzo, D. (2020). Fast tetrahedral meshing in the wild. *ACM Trans. Graph.*
- Jacobs, E. N., Ward, K. E. and Pinkerton, R. M. (1933). The characteristics of 78 related airfoil sections from tests in the variable-density wind tunnel. NACA report.
- Joe, S. and Kuo, F. Y. (2008). Constructing Sobol sequences with better two-dimensional projections. *SIAM J. Sci. Comput.*
- Knupp, P. M. (2001). Algebraic mesh quality metrics. *SIAM J. Sci. Comput.*
- Osher, S. and Fedkiw, R. (2003). *Level Set Methods and Dynamic Implicit Surfaces*. Springer.
- Owen, A. B. (1997). Scrambled net variance for integrals of smooth functions. *The Annals of Statistics*.
- Patankar, S. V. and Spalding, D. B. (1972). A calculation procedure for heat, mass and momentum transfer in three-dimensional parabolic flows. *Int. J. Heat Mass Transfer*.
- Schäfer, M., Turek, S., Durst, F., Krause, E. and Rannacher, R. (1996). Benchmark computations of laminar flow around a cylinder. In *Flow Simulation with High-Performance Computers II*. Vieweg.
- Sobol', I. M. (1967). On the distribution of points in a cube and the approximate evaluation of integrals. *USSR Comput. Math. Math. Phys.*
- Sokolowski, J. and Zolésio, J.-P. (1992). *Introduction to Shape Optimization*. Springer.
- Van Doormaal, J. P. and Raithby, G. D. (1984). Enhancements of the SIMPLE method for predicting incompressible fluid flows. *Numerical Heat Transfer*.
- Weller, H. G., Tabor, G., Jasak, H. and Fureby, C. (1998). A tensorial approach to computational continuum mechanics using object-oriented techniques. *Computers in Physics*.
