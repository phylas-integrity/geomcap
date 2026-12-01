(p6-ex)=
# Exercises for Part VI

These exercises use chapters {ref}`p6-01` to {ref}`p6-05`. Numbers quoted from the validation
logs are those printed in the chapters; exercises marked *(code)* are meant for a notebook.

:::{exercise}
:label: p6-ex-ex-scaling

Show that if $(u, p)$ solves the steady kinematic Navier-Stokes equations with viscosity $\nu$
in a domain $\Omega$, then $\tilde u(x) = \lambda u(x/L)$, $\tilde p(x) = \lambda^2p(x/L)$ solves them in
the scaled domain $L\Omega$ with viscosity $\tilde\nu = \lambda L\nu$. Conclude that two DFG-like
set-ups with the same geometry ratios and the same Reynolds number have the same $C_D$.
:::

:::{solution} p6-ex-ex-scaling
:class: dropdown

Derivatives scale as $\nabla\tilde u = (\lambda/L)(\nabla u)(x/L)$ and
$\Delta\tilde u = (\lambda/L^2)(\Delta u)(x/L)$. Then $(\tilde u\cdot\nabla)\tilde u = (\lambda^2/L)(u\cdot\nabla)u$,
$\nabla\tilde p = (\lambda^2/L)\nabla p$ and $\tilde\nu\Delta\tilde u = \lambda L\nu\cdot(\lambda/L^2)\Delta u =
(\lambda^2/L)\nu\Delta u$: every term of the momentum equation is multiplied by $\lambda^2/L$, and the
divergence by $\lambda/L$, so both equations hold. The boundary data scale the same way. The force
per unit depth scales as (pressure) $\times$ (length) $= \lambda^2L$, and the coefficient
$2F'/(\rho U^2D)$ with $U\to\lambda U$, $D\to LD$ is unchanged. $\mathrm{Re} = UD/\nu$ is unchanged too,
which is the statement.
:::

:::{exercise}
:label: p6-ex-ex-lift-sign

The cylinder sits 5 mm *below* the channel centre line, and geomcap's lift is positive
(upwards). Give a plausible physical argument for the sign, and say why it is only plausible
until one has computed it.
:::

:::{solution} p6-ex-ex-lift-sign
:class: dropdown

The gap above the cylinder (from $y = 0.25$ to $0.41$, 0.16 m) is wider than the gap below
(from $0$ to $0.15$, 0.15 m), but the inflow is faster near the centre line, so the flux
through each gap and the resulting pressure distribution depend on both the gap widths and the
profile, as well as on the wall shear on both sides. A simple argument can therefore be made for
either sign; only a computation (or the benchmark reference, $C_L = 0.0106 > 0$) settles it.
That is also why a small, sign-sensitive quantity like $C_L$ is a good test of a solver.
:::

:::{exercise}
:label: p6-ex-ex-relax

*(code)* In the model problem of chapter {ref}`p6-03`, find the largest pressure relaxation
factor $\alpha_p$ (to 0.05) for which SIMPLE with $\alpha_u = 0.7$ still converges, and the value of
$\alpha_p$ that minimises the number of iterations. Compare with the rule of thumb
$\alpha_p = 1 - \alpha_u$.
:::

:::{solution} p6-ex-ex-relax
:class: dropdown

Run `solve(0.7, ap, False)` for `ap` in `np.arange(0.05, 1.01, 0.05)` and record which runs
converge and how many iterations they take. The answer depends on the model (grid, viscosity,
forcing), so we do not quote numbers here. What the chapter's table already shows is that
$\alpha_p = 1$ diverges and $\alpha_p = 0.3 = 1 - \alpha_u$ converges (in 79 iterations), so the
stable window ends somewhere between; the sweep locates the end and shows whether the rule of
thumb is near the optimum for this model. It is a rule of thumb, not a theorem.
:::

:::{exercise}
:label: p6-ex-ex-units

A user copies geomcap's case to water ($\rho = 1000$ kg/m$^3$, $\nu = 10^{-6}$ m$^2$/s) and scales the
inlet so that $\mathrm{Re} = 20$ with $D = 0.1$ m. What is $U_{\text{mean}}$, which settings of
`forceCoeffs` must change, and does $C_D$ change?
:::

:::{solution} p6-ex-ex-units
:class: dropdown

$U_{\text{mean}} = \mathrm{Re}\,\nu/D = 20\cdot10^{-6}/0.1 = 2\times10^{-4}$ m/s. `magUInf` must be set to
$2\times10^{-4}$ and `rhoInf` to $1000$, because OpenFOAM's incompressible pressure is kinematic and
the forces are multiplied by `rhoInf`. With both changed, $C_D$ is the same as before by the
scaling argument of the first exercise on this page, up to the iteration and
round-off errors of the new solve.
:::

:::{exercise}
:label: p6-ex-ex-two-grid

Using only levels 1 and 2 of the Route A drag ($5.588796$ and $5.584499$) and *assuming* the
formal order $p = 2$, compute the two-grid GCI with $F_s = 3$. Does the band contain the
reference value $5.5795$? Compare with the three-grid analysis of chapter {ref}`p6-05`.
:::

:::{solution} p6-ex-ex-two-grid
:class: dropdown

$e_a = (5.588796 - 5.584499)/5.584499 = 7.695\times10^{-4}$ and $r^p - 1 = 3$, so
$\mathrm{GCI} = 3\cdot7.695\times10^{-4}/3 = 7.695\times10^{-4}$, a band of $\pm0.0043$ around $5.5845$, from
$5.5802$ to $5.5888$. The reference $5.5795$ lies just *outside* it. The three-grid analysis
found $p\approx0.58$, so assuming $p = 2$ underestimates the remaining error; the safety factor 3
did not compensate fully here. This is an example of why the observed order matters.
:::

:::{exercise}
:label: p6-ex-ex-sensitivity

The relative sensitivity of the drag to the radius is about $1.155$ (chapter {ref}`p6-02`) and
the GCI of $C_D$ on the finest level is about $0.19\,\%$. Roughly how large a change of the radius
produces a change of $C_D$ equal to the GCI? Why is this comparison relevant for the
uncertainty study of Part VII, and why is it not the whole story?
:::

:::{solution} p6-ex-ex-sensitivity
:class: dropdown

$\Delta C_D/C_D\approx1.155\,\Delta r/r$, so $\Delta C_D/C_D = 0.0019$ needs
$\Delta r/r\approx0.0017$, i.e. $\Delta r\approx0.08$ mm at $r = 0.05$ m. Prior standard deviations of the
radius much larger than this produce drag variations that dominate the discretisation
uncertainty. It is not the whole story because the uncertainty study works with *differences*
of $C_D$ between parameter values on one mesh, and those share most of the discretisation error;
the GCI of $C_D$ itself overstates the error of such differences (an unmeasured claim, as noted
in chapter {ref}`p6-05`).
:::
