# Writing for the geomcap theory book

The theory book lives in `book/` and is published at
<https://phylas-integrity.github.io/geomcap/theory/>. It is built with Jupyter Book 1.x
(Sphinx and sphinx-book-theme). This file is the style guide; it is not part of the book.

The reference chapter is `book/p2_sdf/01_eikonal.ipynb` ("The eikonal property and exact
SDFs"). When in doubt, copy what it does.

## 1. Files and building

| Item | Rule |
|---|---|
| Chapter format | `.ipynb` with outputs committed. Markdown cells use MyST syntax. |
| Pages without code | Exercises pages and appendices may be MyST `.md`. |
| Location | `book/<part dir>/<NN>_<slug>.ipynb`, listed by stem (no extension) in `book/_toc.yml`. |
| Replacing a stub | Delete `<stem>.md` and add `<stem>.ipynb` with the same stem; `_toc.yml` does not change. |
| Data | Small JSON or CSV under `book/data/<area>/`, copied unchanged from a validation log. |
| Figures | Drawn by a code cell in the chapter. Do not commit separate image files. |

Install and build from the repository root:

```bash
uv sync --group book                                   # geomcap + book toolchain
uv run --group book python book/tools/run_notebooks.py book/p2_sdf/01_eikonal.ipynb
uv run --only-group book jupyter-book build book/      # what CI runs; output in book/_build/html
```

The build must finish without warnings from your chapter. Delete `book/_build/` if a stale
cache confuses the build.

**Authoring tip.** It is easiest to write a chapter as a MyST markdown notebook and convert it:
`uv run --group book jupytext --to ipynb chapter.md -o chapter.ipynb`, then run
`run_notebooks.py` on it. Commit only the `.ipynb`. To edit later, convert back with
`jupytext --to myst`, edit, convert again and re-execute.

## 2. Execution

* CI never executes notebooks (`execute_notebooks: "off"`). You execute locally with
  `book/tools/run_notebooks.py` and commit the outputs. This keeps the docs job light (it does
  not install geomcap) and keeps numbers in the published text identical to the committed ones.
* Each cell must finish in **under 30 s** on a laptop CPU; `run_notebooks.py` enforces this.
* Cells may import only light, pure code: `geomcap.diff`, the JAX parts of `geomcap.shapes`
  (`sdf`, `boundary_points`, `naca4_points`, `ParamSpace`), `geomcap.bridges.cfdlab`,
  `geomcap.uq` (priors, `sobol_thetas`, `mc_moments`, `first_order` on analytic functions), plus
  NumPy, SciPy, JAX and matplotlib. Also allowed, for their pure NumPy helpers only:
  `geomcap.core.mesh` (`Mesh`, `PatchRule`, `classify_face`), `geomcap.core.types`,
  `geomcap.discretize.mesh_util` (`tet_signed_volumes`, `tet_boundary_faces`, `edge_counts`),
  `geomcap.discretize.volume.mesh_quality` and the constants and dictionary helpers of
  `geomcap.discretize.foam_case`. Importing these modules loads no mesher, CAD or solver
  back-end; `tests/contract/test_import_isolation.py` enforces that. Calling their meshing or
  solver functions is still forbidden (next rule).
* **Never** run OpenFOAM, Gmsh, OCP/build123d, pytetwild or Docker from a cell, and never call
  `brep()`, `fluid_brep()`, `surface_mesh`, `volume_mesh`, `write_case`, `materialise` or `solve`.
  Where a chapter needs solver or mesher results, copy the log file into `book/data/` and read
  it. The first markdown cell that uses it names the original path, e.g.
  "copied from `runs/logs/l4/test_route_a_monotone_convergence.json`".
* Notebooks run with their own folder as working directory: read data as
  `Path("../data/<area>/<file>.json")`.
* Do not add the `book/data/` copy if the same file is already there.

## 3. Structure of a chapter

1. A label and a title: `(p2-01)=` on the line above `# Title`.
2. **Motivation** (no heading): one to three paragraphs. What question does geomcap raise, and
   where in the code does it appear? End with what the chapter will do.
3. Numbered sections (`##`), short. Typically: definitions, the main result, its proof or
   derivation, the geomcap implementation, a **Numerical check**, **Remarks**, **Exercises**.
4. Sections are numbered automatically; do not type numbers into headings.
5. Length: 1500 to 3500 words of prose plus code. Split a chapter rather than exceed this.

Tone: an informal, pedagogical "we". Motivation first, then precise statements. Prefer a
short complete argument for the case geomcap uses over a general theorem quoted without proof.
Say what is assumed. No marketing words, no exclamation marks, British spelling as in the rest
of the documentation (discretisation, parametrisation).

## 4. Definitions, theorems and proofs

Use the `sphinx-proof` directives with colon fences. Every block gets a label.

```markdown
:::{prf:definition} Signed distance function
:label: p2-01-def-sdf

Let $\Omega\subset\R^2$ be closed ...
:::

:::{prf:theorem} Eikonal property
:label: p2-01-thm-eikonal

...
:::

:::{prf:proof}
...
:::
```

Available kinds: `definition`, `theorem`, `lemma`, `proposition`, `corollary`, `remark`,
`example`, `algorithm`, `assumption`, `notation`, `proof`. Refer to a block with
``{prf:ref}`p2-01-thm-eikonal` ``.

Exercises use `sphinx-exercise`; give each a solution in a dropdown:

```markdown
:::{exercise}
:label: p2-01-ex-annulus

...
:::

:::{solution} p2-01-ex-annulus
:class: dropdown

...
:::
```

## 5. Equations and cross-references

* Inline math `$...$`, display math `$$ ... $$`. MathJax 3 renders both.
* Number an equation by labelling it; it is numbered within its chapter, e.g. (5.3):

  ```markdown
  $$
  \phi_{\text{disc}}(x) = |x-c| - r
  $$ (p2-01-circle)
  ```

  and refer to it with ``{eq}`p2-01-circle` ``. Leave unreferenced equations unlabelled.
* **Labels** are `<part>-<chapter>-<kind>-<name>` in lower case: part `p1` to `p8` or `app`,
  chapter the two-digit file number (`ex` on exercises pages). Kinds: `def`, `thm`, `lem`,
  `prop`, `cor`, `rem`, `ex`, `alg`; equations have no kind. Labels must be unique in the book.
* Another chapter: ``{doc}`../p3_indicator/02_area_convergence` `` or its label
  ``{ref}`p3-02` ``.
* Macros available everywhere: `\R` (real numbers), `\grad` (nabla), `\dd` (thin space and
  upright d, for integrals: `\int_\Omega f \dd x`).

## 6. Notation

These match `docs/conventions.md`; do not deviate.

| Symbol | Meaning |
|---|---|
| $\theta\in\R^d$ | shape parameters, ordered by the shape's `ParamSpace`; for `CylinderChannel` $\theta = (c_x, c_y, r)$, for `Naca4` $\theta = (m, p, t, \alpha)$ |
| $\Omega$, $\Gamma = \partial\Omega$ | the solid and its boundary (2D cross-section) |
| $\phi(x,\theta)$ | signed distance, **negative inside the solid**, positive in the fluid |
| $n = \nabla\phi/\lvert\nabla\phi\rvert$ | unit normal, pointing **from the solid into the fluid** |
| $\chi = \tfrac12\bigl(1-\tanh(\phi/\varepsilon)\bigr)$ | smoothed indicator, 1 in the solid; default $\varepsilon = 1.5h$ |
| $h$ | grid or mesh spacing |
| $V = \partial X/\partial\theta$ | boundary velocity of boundary points $X$, shape `(n, 3, d)` |
| $V\cdot n$ | normal velocity; implicit route $-\partial_\theta\phi/\lvert\nabla\phi\rvert$ |
| $C_D$, $C_L$ | drag and lift coefficients, $C = 2F/(\rho U_{\text{mean}}^2 D)$ per unit depth |
| $J$ | a scalar output (functional or quantity of interest) |
| $\Sigma$ | covariance of the prior on $\theta$ |

Units are SI and angles are radians. Vectors are not bold. Write $\nabla$ for the spatial
gradient and $\partial_\theta$ or $\partial/\partial\theta_j$ for parameter derivatives.

## 7. Citing code and data

* Code: path and object with `::`, in backticks: `geomcap/diff/sdf.py::polygon_sdf`. Cite the
  function every time a formula describes what geomcap does.
* Decisions: [`docs/decisions/L2.md`](https://github.com/phylas-integrity/geomcap/blob/070f4eb/docs/decisions/L2.md) entry `L2-001`, or [`DECISIONS.md`](https://github.com/phylas-integrity/geomcap/blob/070f4eb/DECISIONS.md) `D-008`.
* Validation logs: their original path, `runs/logs/l2/test_eikonal_circle.json`, plus the copy
  in `book/data/` that the notebook reads.
* Tests: `tests/l2_diff/test_gate_eikonal.py::test_eikonal_circle`.

## 8. References

* Bibliography: `book/references.bib`, rendered by `sphinxcontrib-bibtex` on the
  bibliography page. Cite with ``{cite}`schaefer1996` `` (author-year) or ``{cite:p}`...` ``.
* **Every entry must be verified** before it is added: look up its DOI record at
  `https://api.crossref.org/works/<doi>` (or the publisher's page when there is no DOI) and
  copy authors, title, venue, volume, pages and year from that record. Never add an entry from
  memory. Include the `doi` field whenever one exists.
* Keys are `<first author surname><year>` in lower-case ASCII (`schaefer1996`).
* Prefer textbooks and original papers. Cite a reference for results we state without proof.

## 9. Rules

1. **No number without a source.** Every number in the text comes from a cell output in the
   same chapter or from a cited file (log, decision record, report). Copy numbers exactly.
2. **Formulas match the code.** If a formula describes geomcap, it must agree with the cited
   function, constant for constant and sign for sign. If you find a mismatch, report it; do not
   adapt the text silently.
3. **Untested claims are remarks.** Anything not proved in the chapter, not cited, and not
   checked by a cell goes in a `prf:remark` or the Remarks section and says so ("we have not
   measured this").
4. **No solver at execution time** (section 2).
5. Figures: matplotlib only, labelled axes with units, readable in greyscale where possible,
   and a sentence in the text saying what is plotted and where the data come from.
6. Each part ends with an exercises page (`exercises.md` or `.ipynb`) of 4 to 8 exercises,
   each with a dropdown solution. Exercises inside chapters are welcome too.
7. No personal data, local paths or tool-specific notes in published files.
