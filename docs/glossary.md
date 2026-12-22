# Glossary

**B-rep.** Boundary representation: a solid described by its bounding faces, edges and
vertices. geomcap builds B-reps with OCCT through build123d and OCP.

**Boundary velocity.** `dX/dtheta`: how a point on the boundary moves when a parameter
changes. Its component along the normal, `V_n`, is what changes the shape.

**Bridge.** `geomcap.bridges.cfdlab`: the plain-array interface for external JAX solvers.

**C_D, C_L.** Drag and lift coefficients, `2 F / (rho U_mean^2 D)` with `F` the force per
unit depth, as in the DFG 2D-1 benchmark.

**DFG 2D-1.** The laminar flow around a circular cylinder in a channel from the 1995 DFG
benchmark (Schäfer et al., 1996); geomcap validates its Route A against the published `C_D`
and `C_L`.

**Delta method (first order).** Approximating the variance of `J(theta)` by
`grad J^T Sigma grad J`.

**Eikonal equation.** `|grad phi| = 1`, satisfied by a distance function away from its medial
axis.

**GLB.** The binary form of glTF 2.0. geomcap writes positions as float32 and any number of
float64 fields as a high and low float32 pair.

**Level.** A refinement level of the Route A mesh: every cell count of level 0 times `2**level`.

**Mask (chi).** The smoothed solid indicator `(1 - tanh(phi / eps)) / 2`.

**Medial axis.** The set of points with more than one nearest boundary point. The distance
function is not differentiable there.

**Patch.** A named group of boundary faces (`inlet`, `outlet`, `walls`, `body`, `front`,
`back`), assigned by geometric `PatchRule`s.

**Prior.** Here: independent marginals on the parameters built from explicit tolerances.

**Route A / Route B.** The two OpenFOAM meshing routes: a parametric O-grid built with
classy_blocks, and snappyHexMesh around an STL.

**SDF.** Signed distance function `phi(x, theta)`, negative inside the solid.

**Shape gradient.** `dJ/dtheta` computed as a boundary integral of a shape-derivative
density against the normal boundary velocity.

**Sobol sequence.** A low-discrepancy sequence on the unit cube. geomcap uses the scrambled
version with a fixed seed.

**Theta.** The parameter vector of a geometry, ordered by its `ParamSpace`.
