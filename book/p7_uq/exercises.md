(p7-ex)=
# Exercises for Part VII

These exercises use the notation of Part VII: $\theta$ with prior mean $\bar\theta$ and
covariance $\Sigma$, an output $J(\theta)$ with gradient $g$, and the truncation factors
$v(k)$ and $m_4(k)$ of {prf:ref}`p7-01-prop-moments`.

:::{exercise}
:label: p7-ex-k2

A user asks for a normal prior on the radius with $s_r = 0.5$ mm, truncated at $k = 2$
instead of geomcap's default 4. Compute $v(2)$, the actual standard deviation of the prior,
and the support. Which one-line call builds this prior in geomcap?
:::

:::{solution} p7-ex-k2
:class: dropdown

With $\varphi(2) = 0.05399$ and $\Phi(2) = 0.97725$, $P_2 = 0.95450$ and
$v(2) = 1 - 4\varphi(2)/P_2 = 1 - 0.21596/0.95450 \approx 0.7737$. The standard deviation is
$0.5\sqrt{0.7737}\approx 0.440$ mm, 12 % below $s_r$, and the support is
$[0.049, 0.051]$ m. In geomcap:
`priors.truncated_normal(space, {"cx": 0.0, "cy": 0.0, "r": 0.0005}, k=2.0)` (with the
centre held fixed). Its `cov()` contains $0.0005^2 \cdot 0.7737$, not $0.0005^2$
(decision L5-003).
:::

:::{exercise}
:label: p7-ex-boot-mean

Show that the bootstrap distribution of the mean has variance
$\frac{1}{n}\cdot\frac{n-1}{n}s^2$, where $s^2$ is the sample variance with `ddof=1`. What
does this imply for the bootstrap standard error of the mean at $n = 64$?
:::

:::{solution} p7-ex-boot-mean
:class: dropdown

A bootstrap draw $x^*$ from $\hat F_n$ has mean $\bar x$ and variance
$\hat\sigma^2 = \frac1n\sum_i(x_i-\bar x)^2 = \frac{n-1}{n}s^2$. The $n$ draws are
independent given the data, so $\operatorname{Var}^*(\bar x^*) = \hat\sigma^2/n$. The bootstrap
standard error is therefore $\sqrt{(n-1)/n}\,s/\sqrt n$, smaller than the usual $s/\sqrt n$ by
the factor $\sqrt{63/64}\approx 0.992$ at $n = 64$; with $B$ finite, `mean_se_boot` scatters
around this value.
:::

:::{exercise}
:label: p7-ex-elasticity

Let $J = C\,r^p$ with $r$ having mean $\bar r$ and standard deviation $\sigma_r$. Show that the
first-order relative standard deviation of $J$ is $|p|\,\sigma_r/\bar r$. Use the elasticity
1.155 of {doc}`05_variance_contributions` and the default prior to estimate the part of the
standard deviation of $C_D$ due to the radius, and compare with
$\sqrt{c_r}$ from the study.
:::

:::{solution} p7-ex-elasticity
:class: dropdown

$g = pC\bar r^{p-1}$, so $\sigma_{\mathrm{FO}}/J(\bar r) = |p|\bar r^{-1}\sigma_r$. More
generally, for any $J$ the first-order relative standard deviation due to $r$ is the
elasticity $e = (\bar r/J)\,\partial_rJ$ times $\sigma_r/\bar r$. Here
$\sigma_r = 0.0005\sqrt{v(4)}\approx 0.0004997$ m, so $\sigma_r/\bar r\approx 0.9995$ %, and
$1.155\times 0.9995\,\%\times 5.5888\approx 0.0645$. The study's contribution
$c_r = 4.163\times10^{-3}$ gives $\sqrt{c_r}\approx 0.0645$, the same number, as it must:
both are $|g_r|\sigma_r$.
:::

:::{exercise}
:label: p7-ex-step-noise

L5-007 used the conservative noise level $\varepsilon = 3.98\times10^{-6}$. The cubic fit
shows that the actual noise is nearer $10^{-7}$. Recompute $h_{\mathrm{opt}}$ and the error
bound {eq}`p7-04-step` for the radius with $\varepsilon = 10^{-7}$ and $M_3 = 9.06\times10^4$
m$^{-3}$. Should geomcap change its step?
:::

:::{solution} p7-ex-step-noise
:class: dropdown

$h_{\mathrm{opt}} = (3\times10^{-7}/9.06\times10^4)^{1/3}\approx 1.49\times10^{-4}$ m, with
bound $9.06\times10^4(1.49\times10^{-4})^2/6 + 10^{-7}/1.49\times10^{-4}\approx
3.4\times10^{-4} + 6.7\times10^{-4}\approx 1.0\times10^{-3}$ m$^{-1}$, about $8\times10^{-6}$ of
$\partial_rC_D\approx129$ m$^{-1}$. At the chosen $h = 5\times10^{-4}$ m the bound with this
$\varepsilon$ is $3.8\times10^{-3} + 2\times10^{-4}$, about $3\times10^{-5}$ relative. Both
are negligible against the statistical uncertainty of the study, so there is no reason to
change the step; a smaller step would only make the estimate more sensitive to the noise
level, which is not known precisely.
:::

:::{exercise}
:label: p7-ex-units

Show that the variance contributions $c_i = g_i^2\Sigma_{ii}$ (diagonal $\Sigma$) do not
depend on the units in which each parameter is measured, while the gradient entries do.
Why does this make the fractions, and not the gradient, the right thing to compare across
parameters?
:::

:::{solution} p7-ex-units
:class: dropdown

If $\theta_i$ is rescaled as $\theta_i' = a\theta_i$, then $g_i' = g_i/a$ and
$\Sigma_{ii}' = a^2\Sigma_{ii}$, so $c_i' = c_i$. The gradient compares the effect of a unit
change, and the units (metres, radians, dimensionless thickness) are not comparable between
parameters; the contribution compares the effect of each parameter's actual scatter, in the
units of $J^2$, which is the same for all of them.
:::

:::{exercise}
:label: p7-ex-not-power

`sobol_thetas` warns (through scipy) if $n$ is not a power of two. Take $n = 48$, the first
48 points of a 64-point Sobol design. Show that in each coordinate, 16 of the 64 strata
$[c/64, (c+1)/64)$ are empty. Is the estimate of the mean still unbiased with scrambling?
:::

:::{solution} p7-ex-not-power
:class: dropdown

The first 64 points put exactly one point in each of the 64 strata of every coordinate
({doc}`02_monte_carlo_qmc`), so any 48 of them occupy 48 strata and leave 16 empty. Which
ones depends on the order of generation, so the design is no longer balanced. With
scrambling, every point is still marginally uniform on the cube, so the equal-weight
estimate remains unbiased; what is lost is the variance reduction that comes from the
balance. The 32-point and 64-point prefixes are balanced; 48 is not.
:::
