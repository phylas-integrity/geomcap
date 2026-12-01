(app-notation)=
# Notation and conventions

This appendix collects the symbols used in the book. The conventions agree with the user
guide's [Conventions](https://phylas-integrity.github.io/geomcap/conventions/) page, which is
normative for the code; where the book needs a symbol the code does not name, it is listed
here with the chapter that introduces it. In the "Where" columns, I.1 means Part I,
chapter 1, and so on.

## Conventions

| Item | Convention |
|---|---|
| Units | SI throughout: metres, seconds, kilograms. Angles in radians. |
| Precision | float64 everywhere; `import geomcap` enables JAX's 64-bit mode. |
| Axes | Right-handed. 2D cross-sections lie in the $x$-$y$ plane and are extruded along $+z$ from $z = 0$ (patch `back`) to $z = w$ (patch `front`), with $w = 0.01$ m by default. |
| Sign of $\phi$ | Negative inside the solid, zero on its boundary, positive in the fluid. |
| Normal | $n = \nabla\phi/\lvert\nabla\phi\rvert$ points from the solid into the fluid. |
| Indicator | $\chi = \tfrac12\bigl(1-\tanh(\phi/\varepsilon)\bigr)$ is 1 in the solid; default $\varepsilon = 1.5h$. |
| Parameter order | $\theta$ is ordered by the shape's `ParamSpace`: $(c_x, c_y, r)$ for `CylinderChannel`, $(m, p, t, \alpha)$ for `Naca4`. |
| NACA incidence | Positive $\alpha$ is nose up, a rotation about the quarter chord $(0.25, 0)$. |
| Force coefficients | $C = 2F/(\rho\,U_{\text{mean}}^2D)$ per unit depth. |
| Vectors | Not bold. $\nabla$ is the spatial gradient; $\partial_\theta$, $\partial/\partial\theta_j$ or $\nabla_\theta$ are derivatives with respect to the parameters. |
| Equations | Numbered per chapter, e.g. (32.4) is the fourth numbered equation of chapter 32. |

The macros `\R`, `\grad` and `\dd` used in the sources stand for $\R$, $\nabla$ and the
upright differential in $\int_\Omega f\dd x$.

## Shapes and parameters (Parts I and II)

| Symbol | Meaning | Where |
|---|---|---|
| $\theta\in\R^d$, $d$ | shape parameter vector and its dimension | {doc}`I.1 <../p1_geometry/01_parameters>` |
| $\Theta$ | admissible parameter set (the box of validity bounds) | {doc}`I.1 <../p1_geometry/01_parameters>` |
| $\ell_i$, $u_i$ | lower and upper validity bound of $\theta_i$ (not a prior) | {doc}`I.1 <../p1_geometry/01_parameters>` |
| $c_x$, $c_y$, $r$ | cylinder centre and radius, m; nominal $(0.2, 0.2, 0.05)$ | {doc}`I.1 <../p1_geometry/01_parameters>` |
| $m$, $p$, $t$, $\alpha$ | NACA maximum camber, its chordwise position, thickness (fractions of chord), incidence (rad) | {doc}`I.3 <../p1_geometry/03_naca4>` |
| $y_t$, $y_c$ | NACA thickness distribution and camber line | {doc}`I.3 <../p1_geometry/03_naca4>` |
| $S$, $w$ | 2D cross-section and extrusion depth, $\Omega = S\times[0,w]$ in 3D | {doc}`I.2 <../p1_geometry/02_brep>` |
| $V$, $E$, $F$, $L$, $S$, $G$ | vertices, edges, faces, loops, shells and genus in the Euler-Poincaré formula $V-E+F-(L-F) = 2(S-G)$ | {doc}`I.2 <../p1_geometry/02_brep>` |
| $v_i$, $M$ | vertices and number of vertices of a closed polyline | {doc}`I.4 <../p1_geometry/04_polylines>` |
| $\Omega$, $\Gamma = \partial\Omega$ | the solid and its boundary | {doc}`II.1 <../p2_sdf/01_eikonal>` |
| $d(x)$ | unsigned distance from $x$ to $\Gamma$ | {doc}`II.1 <../p2_sdf/01_eikonal>` |
| $\phi(x,\theta)$ | signed distance function | {doc}`II.1 <../p2_sdf/01_eikonal>` |
| $c$, $a$, $q$ | box centre, half sizes and $q = \lvert x-c\rvert - a$ in the box SDF | {doc}`II.1 <../p2_sdf/01_eikonal>` |

## Indicators and shape sensitivity (Parts III and IV)

| Symbol | Meaning | Where |
|---|---|---|
| $\chi$ | smoothed indicator (mask) of the solid | {doc}`III.1 <../p3_indicator/01_tanh_mask>` |
| $\varepsilon$ | mask width parameter, default $1.5h$ | {doc}`III.1 <../p3_indicator/01_tanh_mask>` |
| $h$ | grid spacing (Parts III, IV) or mesh size (Parts V, VI) | {doc}`III.1 <../p3_indicator/01_tanh_mask>` |
| $H_\varepsilon$, $w_\varepsilon$ | the profile $t\mapsto\frac12(1-\tanh(t/\varepsilon))$ and its weight $-H_\varepsilon'$ | {doc}`III.1 <../p3_indicator/01_tanh_mask>` |
| $\mathbf 1_\Omega$ | sharp indicator of $\Omega$ | {doc}`III.1 <../p3_indicator/01_tanh_mask>` |
| $g$ | integrand of a domain functional $J = \int_\Omega g\dd x$ | {doc}`III.3 <../p3_indicator/03_mask_derivatives>`, {doc}`IV.2 <../p4_shape/02_hadamard>` |
| $X$, $X(\sigma,\theta)$ | boundary points, parametrised by $\sigma\in\mathbb T = \R/\mathbb Z$ | {doc}`IV.1 <../p4_shape/01_boundary_velocity>` |
| $V = \partial X/\partial\theta$ | boundary velocity, array shape `(n, 3, d)` (the $z$-rows are zero); $V_j$ its $j$-th column | {doc}`IV.1 <../p4_shape/01_boundary_velocity>` |
| $V\cdot n$ | normal velocity; implicit route $-\partial_\theta\phi/\lvert\nabla\phi\rvert$ | {doc}`IV.1 <../p4_shape/01_boundary_velocity>`, {doc}`IV.3 <../p4_shape/03_explicit_implicit>` |
| $w_i$ | boundary quadrature weights | {doc}`IV.2 <../p4_shape/02_hadamard>` |
| $T_t$, $\Omega(t)$ | a family of domain transformations and the moved domains | {doc}`IV.2 <../p4_shape/02_hadamard>` |

## Meshing and flow (Parts V and VI)

| Symbol | Meaning | Where |
|---|---|---|
| $R_i$, $\tau$ | patch rules and their tolerance $\tau = 10^{-6}$ m | {doc}`V.1 <../p5_mesh/01_patch_tagging>` |
| $J$ (Part V) | Jacobian matrix of the affine map of a tetrahedron | {doc}`V.2 <../p5_mesh/02_tet_quality>` |
| $\operatorname{SJ}(T)$ | scaled Jacobian of a tetrahedron $T$ | {doc}`V.2 <../p5_mesh/02_tet_quality>` |
| $\chi$ (Part V) | Euler characteristic of a surface mesh, $\chi = V - E + F$ | {doc}`V.4 <../p5_mesh/04_fallback>` |
| $L$, $H$ | channel length 2.2 m and height 0.41 m | {doc}`VI.1 <../p6_flow/01_navier_stokes>` |
| $u$, $P$, $p$ | velocity, pressure, kinematic pressure $p = P/\rho$ | {doc}`VI.1 <../p6_flow/01_navier_stokes>` |
| $\rho$, $\mu$, $\nu$ | density 1, dynamic and kinematic viscosity, $\nu = 10^{-3}$ | {doc}`VI.1 <../p6_flow/01_navier_stokes>` |
| $U(y)$, $U_{\text{mean}}$, $U_{\max}$ | inlet profile, its mean 0.2 and maximum 0.3 m/s | {doc}`VI.1 <../p6_flow/01_navier_stokes>` |
| $D$, $\mathrm{Re}$ | reference diameter 0.1 m, Reynolds number $U_{\text{mean}}D/\nu = 20$ | {doc}`VI.1 <../p6_flow/01_navier_stokes>` |
| $F_D$, $F_L$; $C_D$, $C_L$ | drag and lift forces; their coefficients | {doc}`VI.4 <../p6_flow/04_forces>` |
| $\alpha_u$, $\alpha_p$ | under-relaxation factors in SIMPLE | {doc}`VI.3 <../p6_flow/03_simple>` |
| $a_P$, $a_N$, $\phi_f$, $S_f$ | finite-volume coefficients, face flux and face area vector | {doc}`VI.3 <../p6_flow/03_simple>` |
| $p$ (Part VI, ch. 5), $F_s$ | observed order of convergence and GCI safety factor | {doc}`VI.5 <../p6_flow/05_mesh_convergence>` |

## Uncertainty quantification (Part VII)

| Symbol | Meaning | Where |
|---|---|---|
| $\bar\theta$ | nominal parameters, equal to the prior mean for geomcap's symmetric priors | {doc}`VII.1 <../p7_uq/01_priors>` |
| $s_i$ | scale of the marginal of $\theta_i$: normal standard deviation before truncation, or uniform half-width | {doc}`VII.1 <../p7_uq/01_priors>` |
| $k$ | truncation of the normal at $\pm k s_i$; default 4 | {doc}`VII.1 <../p7_uq/01_priors>` |
| $\varphi$, $\Phi$ | standard normal density and distribution function (not the SDF $\phi$) | {doc}`VII.1 <../p7_uq/01_priors>` |
| $P_k$ | $2\Phi(k)-1$ | {doc}`VII.1 <../p7_uq/01_priors>` |
| $v(k)$, $m_4(k)$ | second and fourth moment of the standard normal truncated at $\pm k$ | {doc}`VII.1 <../p7_uq/01_priors>` |
| $\Sigma$ | covariance of the prior actually sampled (truncated), diagonal in geomcap | {doc}`VII.1 <../p7_uq/01_priors>` |
| $F_i$, $F_i^{-1}$ | distribution function of the $i$-th marginal and its inverse (`ppf`) | {doc}`VII.2 <../p7_uq/02_monte_carlo_qmc>` |
| $N$ | number of Monte Carlo or quasi-Monte Carlo samples | {doc}`VII.2 <../p7_uq/02_monte_carlo_qmc>` |
| $u$, $g(u)$ | point of the unit cube and the integrand $J(F_1^{-1}(u_1),\dots)$ | {doc}`VII.2 <../p7_uq/02_monte_carlo_qmc>` |
| $D_N^*$, $V_{\mathrm{HK}}$ | star discrepancy and Hardy–Krause variation | {doc}`VII.2 <../p7_uq/02_monte_carlo_qmc>` |
| $\hat\mu_N$, $\hat\sigma_N$ | sample mean and standard deviation (`ddof=1`) | {doc}`VII.2 <../p7_uq/02_monte_carlo_qmc>` |
| $\hat F_n$, $B$, $\alpha$ | empirical distribution, number of bootstrap resamples, $1 -$ confidence level | {doc}`VII.3 <../p7_uq/03_bootstrap>` |
| $s$, $\kappa$ (Part VII, ch. 3) | sample standard deviation and kurtosis $\mu_4/\sigma^4$ | {doc}`VII.3 <../p7_uq/03_bootstrap>` |
| $\delta$ | $\theta - \bar\theta$ | {doc}`VII.4 <../p7_uq/04_moment_approximation>` |
| $g$, $H$ (Part VII) | gradient and Hessian of $J$ with respect to $\theta$ at $\bar\theta$ | {doc}`VII.4 <../p7_uq/04_moment_approximation>` |
| $g^h_i$, $H^h_{ii}$, $h_i$ | central-difference gradient, second difference and half-step | {doc}`VII.4 <../p7_uq/04_moment_approximation>` |
| $\mu_{\mathrm{FO}}$, $\sigma^2_{\mathrm{FO}}$, $\mu_{\mathrm{SO}}$ | first-order mean and variance, second-order mean | {doc}`VII.4 <../p7_uq/04_moment_approximation>` |
| $c_i$ | variance contribution $g_i(\Sigma g)_i$ | {doc}`VII.5 <../p7_uq/05_variance_contributions>` |

## Symbols with more than one meaning

The book follows the notation of each field, so a few letters do double duty. The context,
and the tables above, always decide.

| Symbol | Meanings |
|---|---|
| $\phi$, $\varphi$ | $\phi$ is the signed distance function; $\phi_f$ is a face flux in SIMPLE; $\varphi$ is the standard normal density |
| $\chi$ | smoothed indicator (Parts III, IV); Euler characteristic (Part V) |
| $\varepsilon$ | mask width (Parts III, IV, VIII); fTetWild envelope $\varepsilon_{\text{abs}}$, $\varepsilon_{\text{rel}}$ (V.4); successive differences $\varepsilon_{21}$, $\varepsilon_{32}$ (VI.5); bound on the evaluation noise (VII.4) |
| $n$ | unit normal; number of boundary points or polygon vertices; sample size (VII.3) |
| $p$ | NACA camber position; query point (II.2); kinematic pressure; observed order of convergence |
| $r$ | cylinder radius; grid refinement ratio in the GCI ({doc}`VI.5 <../p6_flow/05_mesh_convergence>`) |
| $J$ | scalar output (functional); Jacobian matrix of a tetrahedron (Part V); the rotation by $90^\circ$ (IV.1, exercise) |
| $g$ | integrand of a domain functional (Parts III, IV); integrand on the unit cube (VII.2); gradient of $J$ (VII.3 to VII.5) |
| $h$ | grid or mesh size; segment length or station step of a polyline (I.3, I.4); finite-difference half-step $h_i$ (Part VII) |
| $H$ | channel height; Hessian of $J$ (Part VII); the operator $H(u)$ of SIMPLE (VI.3); $H_\varepsilon$ is the mask profile |
| $V$ | boundary velocity; number of vertices; volume of a tetrahedron |
| $L$ | perimeter of a polygon or curve (I.4, III.2); number of loops (I.2); channel length (Part VI) |
| $P$ | polygon perimeter (I.2, IV.1); an inscribed polygon (V.3); pressure (Part VI); $P_k = 2\Phi(k)-1$ and a point set (Part VII) |
| $S$ | 2D cross-section and number of shells (I.2); the logistic random variable (Part III); face area vector $S_f$ (VI.3) |
| $\sigma$ | boundary parameter (Part IV); target arc length $\sigma_k$ (I.4); standard deviation of the logistic variable (Part III); a standard deviation (Part VII) |
| $s$ | arc length or offset variable; prior scale $s_i$ and sample standard deviation (Part VII) |
| $\tau$ | segment fraction $\tau_k$ (I.4, IV.3); unit tangent (IV.1); patch-rule tolerance (V.1); wall shear stress (VI.1, exercise) |
| $R$ | clockwise rotation $R(a,b)$ (I.4); remainder $R_\varepsilon$ (III.2); patch rules $R_i$ (V.1); convergence ratio (VI.5) |
| $c$ | centre of a disc or box; coefficient of the quadratic test function and variance contributions $c_i$ (Part VII) |
| $\kappa$ | curvature (Parts I, III, IV); kurtosis (VII.3) |
| $\rho$ | leading-edge radius $\rho_{\text{LE}}$ (I.3); reach and rounding radius (III.2); radius in the centroid bound (V.1); density (Part VI); correlation (VII.5, exercise) |
| $\beta$ | cosine-spacing angle (I.3); interior angle at a vertex (II.4); exterior angles $\beta_i$ (III.2, exercise) |
| $\delta$ | an offset or step; $b-a$ in the smooth minimum (II.3); local discrepancy $\delta(a)$ (VII.2); $\theta-\bar\theta$ (VII.4) |
| $d$ | number of parameters; distance $d(x)$ (Part II); vector $d_f$ joining cell centres (VI.3) |
| $u$ | upper bounds $u_i$ (I.1); unit roundoff (III.3, VIII.1); velocity (Part VI); point of the unit cube (VII.2) |
| $t$ | NACA thickness; segment parameter (II.2); argument of $H_\varepsilon(t)$ (Part III); step in $T_t$ (IV.2) |
| $m$, $M$ | NACA maximum camber; edge multiplicity $m(e)$ (V.4); $N = 2^m$ (VII.2); number of polygon vertices $M$; derivative bounds $M_3$, $M_4$ (VII.4) |
| $\ell$ | validity bounds $\ell_i$ (I.1); segment or chord lengths (I.4, V.3); a length scale (IV.4) |
| $a$, $A$ | box half sizes and segment start point (Part II); NACA thickness coefficients $a_i$; coefficients $a_P$, $a_N$ (VI.3); area; system matrix $A$ (VI.3) |
| $e$ | edge vector $e_k$ (Part II); unit vectors $e_j$; relative difference $e_a$ (VI.5); evaluation noise (VII.4) |
| $q$ | $\lvert x-c\rvert - a$ in the box SDF (II.1); foot point (II.2); quantiles $q_p$ (VII.3) |
| $k$ | blend radius of the smooth booleans (II.3); truncation of the normal prior; an index |
| $\alpha$ | NACA incidence; central angles $\alpha_i$ and arc span (V.1, V.3); under-relaxation $\alpha_u$, $\alpha_p$; $1-$ confidence level |
| $w$ | extrusion depth; mask weight $w_\varepsilon$; quadrature weights $w_i$; $p - a$ in the segment distance (II.2); chord length (IV.4) |
