# Review record of the theory book

An independent mathematical review of every page of the theory book (Parts I to VIII, the
exercises pages and the appendix), carried out after the four parts had been written. It
checked definitions, statements, proofs and constants; the agreement of formulas with the
code they describe; the numbers against their data files; the notation; the references; and
the cross-references and build. This file records what was found and what was changed. It is
not part of the published book.

Severity: **CRITICAL** = a wrong result that a reader would rely on; **MAJOR** = a false
statement of a theorem, or a wrong explanation of a measured effect; **MINOR** = a wrong
number, an imprecise statement or an inconsistency that does not change a conclusion.

## Issues and fixes

No CRITICAL issue was found.

| # | Chapter | Severity | What was wrong | Fix |
|---|---|---|---|---|
| 1 | IV.4 Worked examples | MAJOR | The NACA shape-gradient error of $\mathrm dA/\mathrm d\alpha$ (about $2\times10^{-5}$) and $\mathrm dA/\mathrm dp$ (about $2\times10^{-7}$) was described as not decreasing from $n = 500$ to $4000$, with an unknown mechanism. Measured at 80 values of $n$ from 250 to 64000, the error decreases like $1/n$ on average (band RMS of the $\alpha$-error $1.2\times10^{-4}$ for $250\le n<1000$, $2.8\times10^{-6}$ for $16000\le n<64000$) but fluctuates by more than an order of magnitude between neighbouring $n$ (from $-2.4\times10^{-4}$ to $2.0\times10^{-4}$ for $400\le n\le600$). An exact panel-by-panel decomposition shows that only panels containing a polygon vertex contribute; the 28 panels with vertices near the leading edge dominate the $\alpha$-error; the trailing-edge convention L2-003 adds a deterministic $-0.0146/n$; panels without a vertex contribute about $10^{-15}$. Neither the one-sided average at the trailing edge nor a polygon refined with $n$ removes the error. | Four executed cells added (a NumPy model of `shape_gradient`, checked against it to $2\times10^{-15}$; the sweep; the decomposition; the two variants), the remark `p4-04-rem-vertices` rewritten as a measured explanation, the figure and the Remarks updated; VIII.2's accuracy statement aligned. |
| 2 | VIII.1 glTF precision | MAJOR | The hi/lo theorem assumed $2^{-100}\le\lvert v\rvert$ and claimed that the residual and $\mathrm{lo}$ are then normal float32 numbers. The residual is a multiple of $\operatorname{ulp}_{64}(v)$, which is below the smallest normal float32 $2^{-126}$ when $\lvert v\rvert<2^{-74}$, so item 2 fails as stated on $[2^{-100}, 2^{-74})$. | Hypothesis changed to $2^{-74}\le\lvert v\rvert$ with the reason; the remark now says that the final bound of item 3 still holds down to $2^{-102}$. |
| 3 | V.3 Volume convergence | MAJOR | Theorem `p5-03-thm-order`, bound (p5-03-hbound): chords of length at most $h<2r$ do not imply $\alpha_i\le2\arcsin(h/2r)$ if one central angle exceeds $\pi$ (for $h = r$, the inscribed triangle with angles $5\pi/3, \pi/6, \pi/6$ has all chords $\le h$ and a relative deficit of 0.98, above the bound 0.18). The proof already used $\alpha_i\le\pi$. | Hypothesis "every $\alpha_i\le\pi$ (the centre lies in $P$)" added to the statement. |
| 4 | VIII.1 glTF precision | MINOR | Pressure bullet: for $\lvert d\rvert\in[2^{-9},2^{-8})$ half a float32 ulp is $2^{-33}$, not $2^{-32}$ (and $2^{-34}$, not $2^{-33}$, one binade lower); the measured $2^{-33}$ is the bound, not half of it. | Bullet corrected. |
| 5 | I.2 B-reps | MINOR | Birthday bound $N^2/2^{65}$ for $N = 10^6$ was quoted as "below $10^{-10}$"; it is $2.7\times10^{-8}$. | "about $3\times10^{-8}$". |
| 6 | I.4 Polylines, exercise `p1-04-ex-figure-eight` | MINOR | The solution named the wrong triangles ("bottom" and "top"; the edge $(0,0)$-$(1,0)$ is not part of the polyline). The lobes are the left triangle $(0.5,0.5),(0,1),(0,0)$, counter-clockwise, and the right one $(0.5,0.5),(1,1),(1,0)$, clockwise. | Solution corrected. |
| 7 | III.1 Tanh mask | MINOR | "falls by roughly a factor of ten for each quarter step": the table shows factors from 5 to 10. | "a factor of five to ten". |
| 8 | III.2 Area convergence | MINOR | "matches to between five and nine significant digits": the relative differences are $4\times10^{-7}$ to $9\times10^{-6}$. | "five and six". |
| 9 | III.3 Mask derivatives | MINOR | After `p3-03-prop-average` (three bounded $s$-derivatives) the text claimed an $O(\varepsilon^4)$ error, which needs a fourth. | Made conditional on one more bounded derivative. |
| 10 | III.3 Mask derivatives | MINOR | Remark `p3-03-rem-discrete` gave the lattice error of the gradient as "a few parts in $10^6$"; from the table it is $1\times10^{-7}$ ($r$) to $4\times10^{-5}$ ($c_y$) relative. | Range corrected. |
| 11 | VI.4 Forces | MINOR | "a wrong `Aref` ($D$ instead of $Dw$) would change $C_D$ by a factor $1/w = 100$" read as multiplying by 100; it divides by 100 (as the exercise solution states). | "would divide $C_D$ by $1/w = 100$". |
| 12 | VI.5 Mesh convergence | MINOR | "half of the predicted remaining change happens on meshes finer than any computed" has no basis: with $r^p = 1.5$ the predicted remaining change is $2\varepsilon_{21}$ and all of it lies below $h_1$. | Sentence replaced. |
| 13 | VI.5 Mesh convergence | MINOR | The CFD accuracy study was described as "under way"; it is published (`docs/studies/cfd-accuracy.md`). | Paragraph updated with its level-3 result (order 0.829 from levels 1-2-3, Richardson 5.578965) and its finding on the `bounded` hypothesis. |
| 14 | VII.4 Moment approximation | MINOR | "geomcap reports no second-order variance" is out of date: `geomcap/uq/moments.py::second_order` (added after v0.1.0) reports the diagonal part of (p7-04-quad-var). | Remark describes `second_order`, the omitted cross terms and its Gaussian default fourth moment. |
| 15 | VIII.2 Bridge contract | MINOR | NACA accuracy "does not decrease reliably with $n$" (see item 1); the VJP cost was stated as independent of $N$. | Both sentences corrected. |
| 16 | Appendix, notation | MINOR | $V$ was given shape `(n, 2, d)`; the code and IV.1 use `(n, 3, d)`. The Euler formula was given as $V-E+F = 2-2G$ although I.2 uses $V-E+F-(L-F) = 2(S-G)$. $U(y)$ was attributed to VI.2 (defined in VI.1). $\varepsilon$ was called a half-width. | Rows corrected. |
| 17 | Appendix, notation | MINOR | The table of symbols with several meanings missed many reused letters: $\varepsilon$ (mask width, fTetWild envelope, Richardson differences, noise bound), $n$, $L$, $P$, $S$, $\tau$, $R$, $\kappa$, $\rho$, $\beta$, $\delta$, $d$, $u$, $t$, $m$, $M$, $\ell$, $a$, $A$, $e$, $q$, and further meanings of $k$, $H$, $\alpha$, $J$, $g$, $h$, $w$, $\sigma$. | Table extended. No chapter uses one symbol for two meanings without context. |
| 18 | `CONTRIBUTING-book.md` | MINOR | Same `(n, 2, d)` shape as item 16. | Corrected. |
| 19 | IV.2, IV.4 | MINOR | Two cross-references to exercises rendered as the raw label ("Exercise p3-03-ex-delta"). | Given explicit link text. |

## Investigation of the NACA shape-gradient error (item 1)

The candidates were the trailing-edge vertex with $V\cdot n = 0$ (L2-003), the arc-length
resampling of the fixed 200-vertex polyline, and the leading-edge clustering of vertices.
A NumPy re-implementation of `shape_gradient` for $g = 1$, which reproduces it to
$2\times10^{-15}$ at $n = 500, 1000, 2000, 4000$, allows many values of $n$. Findings, all from
the executed cells of IV.4:

* The error is not a plateau. Its RMS over bands of $n$ decreases like $1/n$; the four values
  at $n = 500$ to $4000$ happen to look flat because the sequence fluctuates strongly.
* The mechanism is the trapezoid rule across polygon vertices, where $V\cdot n$ jumps. The
  leading-edge vertices, with the largest turning angles, dominate the $\alpha$-error.
* L2-003 contributes exactly $-0.0146/n$ to $\mathrm dA/\mathrm d\alpha$, which decreases with
  $n$. Refining the polygon with $n$ does not remove the error either.
* There is no code bug. An edge-wise quadrature (vertices among the nodes) is exact for
  $g = 1$; see the list for the conductor below.

## Items for the conductor (decisions beyond the book)

1. **Optional quadrature improvement.** For polygonal geometries, `shape_gradient` could
   integrate edge by edge, with the polygon's vertices among the nodes. That would remove the
   $O(1/n)$ erratic vertex error of item 1 (exact for $g = 1$ and for $g$ linear on edges). This
   is a design change to a frozen contract function, not a bug fix.
2. **Decision L5-001** calls the scrambling "Owen scrambling"; scipy 1.18.1 uses LMS plus a
   digital shift (already noted in VII.2, remark `p7-02-rem-naming`). The decision record
   should be corrected.
3. **Decision L4** lists two untested hypotheses for the low observed order; the CFD accuracy
   study has since tested the `bounded` one (no effect, $\le10^{-12}$). The record could point
   to the study.
4. **Reference values.** `CD_REF = 5.5795` and `CL_REF = 0.0106` are attributed to
   Schäfer et al. (1996). The CFD study quotes the benchmark's $C_D$ band $[5.57, 5.59]$; it
   should be confirmed which source gives the four-digit values, and `docs/conventions.md`
   cited accordingly. The book's chapters only use them as reference values.

## Verified correct

Re-derived independently, with the constants and signs checked:

* I: pack/unpack bijection; cylinder-box clearance 0.09 m; NACA closed trailing edge,
  leading-edge radius $(5\cdot0.2969\,t)^2/2$, area formula and its Jacobian
  $\sec\vartheta - s\vartheta'$, symmetric area $0.680883\,t$, clockwise rotation and its effect
  on the leading and trailing edges; shoelace formula and its gradient; resampled points on the
  polyline; Euler-Poincaré counts of the three solids; extrusion formulas; all exercise
  solutions except item 6.
* II: the eikonal property and its proof (Lipschitz bound, unit rate towards the nearest
  point, uniqueness); disc and box SDFs; point-segment distance; the polygon sign rule
  (perpendicular branch agrees with even-odd for simple polygons) and affine smoothness through
  $\phi = 0$; union/intersection exactness and bounds; the smooth minimum closed form
  $\min - (k-\lvert\delta\rvert)_+^2/(4k)$ and its derivatives; transforms; medial-axis
  statements; `safe_norm` gradients.
* III: the logistic representation and $\operatorname{Var}S = \pi^2\varepsilon^2/12$; the disc
  mask area $\pi r^2 + \pi^3\varepsilon^2/12 - R_\varepsilon$ with
  $0\le R_\varepsilon\le\tfrac{\pi\varepsilon^2}{2}e^{-2r/\varepsilon}$; the radius-derivative
  corollary; the Steiner proposition and its tail bounds; the sharp-box constant
  $(\pi+4)/(2\pi)$; the convex-polygon exercise ($\sum\tan(\beta_i/2)$); the Allen-Cahn
  identity; $\mathbb ES^4 = 7\pi^4\varepsilon^4/240$; the closed-form gate gradients
  ($1.205\pi\varrho^2 + 12.5\pi\varrho^4$); the Fourier factor in the Poisson-summation remark;
  the sine-profile exercise ($\varepsilon' \approx 3.76h$).
* IV: the intrinsic normal velocity; the implicit velocity formula
  $V\cdot n = -\partial_\theta\phi/\lvert\nabla\phi\rvert$ and the exact agreement of the two
  routes on polygon edges; the Hadamard formula by change of variables; the chord factor
  $\sin(\pi/n)/(\pi/n)$ and the logged $-1.29\times10^{-7}$ at $n = 2000$; the Bessel-function
  closed forms; exercises.
* V: the scaled-Jacobian corner lemma, normalisation, sign and invariance properties; the
  regular, Kuhn ($1/\sqrt3$) and sliver ($2\sqrt2z/(1+2z^2)$) values; the centroid-depth bound;
  the edge-counting identity; the inscribed-polygon deficit and the bound
  $\tfrac23\arcsin^2(h/2r)$ (with the hypothesis of item 3); the circumscribed exercise.
* VI: Poiseuille profile, $U_{\text{mean}} = \tfrac23U_{\max}$, $\mathrm{Re} = 20$; wall
  traction; `forceCoeffs` equivalence; SIMPLE and SIMPLEC statements (plain SIMPLE with
  $\alpha_p = 1$ passes an error of $10^6$ at iteration 11 of the model); Richardson
  extrapolation, observed order $0.585$, Richardson value $5.575901$, GCI $1.92\times10^{-3}$
  and $4.62\times10^{-3}$, the asymptotic-ratio exercise; all exercise arithmetic.
* VII: truncated-normal moments $v(k)$, $m_4(k)$ and $v(4) = 0.998929$; the inverse CDF;
  Monte Carlo error; Koksma's inequality for $d = 1$ (proof) and the one-dimensional
  star-discrepancy formula; van der Corput $ND^*_N = 1$; the percentile-interval proposition;
  $\operatorname{Var}s^2$ and $\operatorname{SE}(s)\approx\tfrac\sigma2\sqrt{(\kappa-1)/n}$; the
  identity $\mathbb Es^2 = \tfrac{n}{n-1}(\sigma^2 - \operatorname{Var}\bar J)$; the delta method,
  the bias $c\,\Sigma_{rr}$ of the quadratic test function and the quadratic variance formula;
  finite-difference error bounds and $h_{\text{opt}} = (3\varepsilon/M_3)^{1/3}$; variance
  contributions as conditional variances; all exercise arithmetic.
* VIII: Sterbenz's lemma and the hi/lo bound $(2^{-48}+2^{-52})\lvert v\rvert$ (on the corrected
  range); the gate's $2^{-33}$, $2^{-41}$ and $2^{-27}$; the position bound; exercises.

Formulas checked against the code (all agree): `circle_sdf`, `box_sdf`, `safe_norm`,
`polygon_sdf` (perpendicular branch, interior test, even-odd tie rule, `argmin`, chunk size
2048 and padding), `polygon_area`, `resample_closed_polyline`, the smooth booleans, `rotate`,
`translate`, `scale_sdf`, `indicator` and `EPS_PER_H`, `normals` and
`normal_velocity_implicit` (zero where $\nabla\phi = 0$), `explicit_velocity`,
`boundary_weights`, `shape_gradient`, `naca4_points` (coefficients, camber, surfaces, ordering,
rotation), `naca4_boundary_points`, `cylinder_boundary_points`, `inlet_velocity`,
`force_coefficient`, `theta_key`, `PatchRule.matches` and `classify_face`, `mesh_quality`,
`tetwild_from_surface` (envelope, orientation swap), `edge_counts`, `write_fields` boundary
conditions, `force_function_objects`, `mc_moments`, `first_order`, `sobol_thetas` and its
constants, `IndependentPrior.cov`, `write_glb`.

Numbers checked against `book/data/` and the original logs: every data file in `book/data/`
equals its original under `runs/logs/` field by field. Spot-checked numbers include the
L1 areas and volumes, the eikonal maxima, the mask-area table, $\mathrm dA/\mathrm dr$ at
$h = r/40$, the NACA FD-gate gradient $\partial_pJ = -1.70\times10^{-4}$, the circle and NACA
shape-gradient logs, the scaled-Jacobian table, the gate-3 volumes and orders, the gate-5
boundary edges, envelope, volume errors ($6.7\times10^{-4}$, $1.7\,\%$) and
`output_boundary_watertight`, the 128 body triangles of the gate-1 surface, the `gmsh` route of
every gate 2 to 4 mesh, the Route A coefficients, the finest-level tolerances and the 646
first-phase iterations, the radius sweep, the force split, the sampler statistics, the
bootstrap coverages, the first-order study values, the FD step scan and the L5-003 values.

Notebooks re-executed with `book/tools/run_notebooks.py` before any change, with identical
text output: I.3, II.2, III.2, IV.4, VI.3, VII.2, VIII.1. Every notebook changed by this review
was re-executed afterwards.

Build: `jupyter-book build book/ --warningiserror` passes with no warnings; no broken
`{ref}`, `{doc}` or `{eq}` link and no duplicate label.

References: every cited key resolves. The DOI records of `schaefer1996`, `roache1997`,
`owen1997`, `matousek1998`, `vandoormaal1984`, `hormann2001`, `trefethen2014` and `dekker1971`
were compared with Crossref (authors, title, venue, volume, pages, year): all agree. The cited
works support the statements they are attached to as far as their abstracts and contents show,
with the open point of item 4 for the conductor.
