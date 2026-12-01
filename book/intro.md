# geomcap: theory

This book explains the mathematics behind [geomcap](https://phylas-integrity.github.io/geomcap/),
a pipeline that turns a vector of shape parameters $\theta$ into everything a simulation needs:
an exact boundary representation, a differentiable signed distance function, tagged meshes,
a validated flow solution and uncertainty estimates over manufacturing tolerances.

The user guide tells you *how* to call geomcap. Here we ask *why* it works: why the signed
distance function has unit gradient, why the smoothed mask converges at second order, why two
different formulas for the boundary velocity must agree, and how much we can trust a force
coefficient or a standard deviation computed from a handful of solves.

## How to read this book

Each part starts from a concrete question about geomcap and builds the theory needed to answer
it. A chapter follows the same rhythm throughout:

1. **Motivation.** What problem are we solving, and where does it appear in the code?
2. **Definitions and results.** Stated in numbered blocks, so they can be referred to later.
3. **Proofs or derivations.** Short, and complete for the case geomcap uses.
4. **A numerical check.** An executed cell that compares the result with geomcap itself, or with
   a measurement recorded when geomcap was validated.
5. **Remarks.** Limitations, generalisations and things we have not tested.

Every part ends with a page of exercises.

Each page can be downloaded as a Jupyter notebook or printed to PDF with the buttons at the top.
The notebooks import geomcap; install it with `uv sync --group book` from a clone of the
repository. Code cells use only the light, pure-JAX parts of the package and committed data in
`book/data/`; nothing in this book starts a mesher or a flow solver.

## Conventions in one paragraph

Lengths are in metres and angles in radians. The signed distance $\phi(x,\theta)$ is negative
inside the solid and positive in the fluid. The unit normal $n = \nabla\phi/|\nabla\phi|$
points from the solid into the fluid. The smoothed indicator is
$\chi = \tfrac12\bigl(1-\tanh(\phi/\varepsilon)\bigr)$, equal to one inside the solid. The
components of $\theta$ are ordered by the shape's `ParamSpace`; for the DFG cylinder,
$\theta = (c_x, c_y, r)$. The full list is in {doc}`appendix/notation`.
