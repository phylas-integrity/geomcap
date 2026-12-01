(p3-ex)=
# Exercises for Part III

These exercises use the mask profile $H_\varepsilon(t) = \tfrac12(1-\tanh(t/\varepsilon))$, the
logistic variable $S$ with $\operatorname{Var}S = \sigma^2 = \pi^2\varepsilon^2/12$
({prf:ref}`p3-01-lem-logistic`) and the layer-cake identity {eq}`p3-01-layercake`. All SDFs
are exact.

:::{exercise}
:label: p3-ex-ex-sine

Level-set methods often use the compactly supported profile
$H(t) = 1$ for $t<-\varepsilon$, $H(t) = \tfrac12 - \tfrac{t}{2\varepsilon} - \tfrac{1}{2\pi}\sin(\pi t/\varepsilon)$
for $|t|\le\varepsilon$, and $H(t) = 0$ for $t>\varepsilon$ (written here with the solid at
$t<0$).

1. Show that $-H'$ is an even probability density.
2. Compute its variance and the resulting mask-area error for a disc.
3. For which width $\varepsilon'$ does this profile give the same area error as the tanh mask
   with $\varepsilon = 1.5h$?
:::

:::{solution} p3-ex-ex-sine
:class: dropdown

1. $-H'(t) = \tfrac{1}{2\varepsilon}(1+\cos(\pi t/\varepsilon))\ge0$ on $[-\varepsilon,\varepsilon]$,
   it is even, and its integral is $\tfrac{1}{2\varepsilon}\cdot2\varepsilon = 1$.
2. $\int_{-\varepsilon}^{\varepsilon}\tfrac{s^2}{2\varepsilon}\dd s = \varepsilon^2/3$ and, with
   $u = \pi s/\varepsilon$, $\int_{-\varepsilon}^{\varepsilon}s^2\cos(\pi s/\varepsilon)\dd s
   = (\varepsilon/\pi)^3\int_{-\pi}^{\pi}u^2\cos u\dd u = -4\varepsilon^3/\pi^2$. Hence
   $\operatorname{Var} = \varepsilon^2(1/3-2/\pi^2)\approx0.1307\,\varepsilon^2$. The proof of
   {prf:ref}`p3-02-thm-disc` carries over unchanged (with no remainder once
   $\varepsilon\le r$, since the support is compact), so the area error is
   $\pi\varepsilon^2(1/3-2/\pi^2)$.
3. Equal variances: $\varepsilon'^2(1/3-2/\pi^2) = \pi^2(1.5h)^2/12$ gives
   $\varepsilon' = 1.5h\sqrt{(\pi^2/12)/(1/3-2/\pi^2)}\approx3.76h$. The two profiles then have the
   same smoothing error; their grid errors differ, because the sine profile's density has a
   jump in its first derivative at $\pm\varepsilon'$ while the logistic density is analytic.
:::

:::{exercise}
:label: p3-ex-ex-perimeter

Show that $\int_{\R^2}|\nabla\chi|\dd x = \int w_\varepsilon(\phi)\dd x$ equals the perimeter
$2\pi r$ of a disc, up to exponentially small terms. What is the corresponding statement for a
shape with the parallel areas of {prf:ref}`p3-02-prop-steiner`?
:::

:::{solution} p3-ex-ex-perimeter
:class: dropdown

$|\nabla\chi| = w_\varepsilon(\phi)|\nabla\phi| = w_\varepsilon(\phi)$. By the coarea formula
(or by differentiating {eq}`p3-01-layercake` with respect to a constant shift of $\phi$),
$\int w_\varepsilon(\phi)\dd x = \mathbb E[a'(S)]$ where $a(s) = |\{\phi\le s\}|$. For the disc
$a'(s) = 2\pi(r+s)$ for $s>-r$, so the integral is $2\pi r$ up to a term of order
$\varepsilon e^{-2r/\varepsilon}$. In general $a'(s) = L + 2\pi s$ for $s\ge-\rho$, and
$\mathbb E[L+2\pi S] = L$: the smeared perimeter has *no* $O(\varepsilon^2)$ error at all.
:::

:::{exercise}
:label: p3-ex-ex-sphere

In three dimensions, find the mask volume of a ball of radius $r$ with its exact SDF. Is the
smoothing error independent of $r$, as in two dimensions? What does this mean for
$\dd V_\varepsilon/\dd r$?
:::

:::{solution} p3-ex-ex-sphere
:class: dropdown

$a(s) = \tfrac43\pi(r+s)^3$ for $s\ge-r$, so
$V_\varepsilon = \tfrac43\pi\,\mathbb E[(r+S)^3] = \tfrac43\pi r^3 + 4\pi r\sigma^2$ up to
exponentially small terms (the odd moments vanish). The error $4\pi r\sigma^2 = \pi^3r\varepsilon^2/3$
grows with $r$: in 3D the second-order term is proportional to the integrated mean curvature,
not to a topological constant. Consequently
$\dd V_\varepsilon/\dd r = 4\pi r^2 + 4\pi\sigma^2$ carries an $O(\varepsilon^2)$ error, unlike
$\dd A_\varepsilon/\dd r$ in 2D. geomcap's masks are two-dimensional sections, so this case
does not arise there.
:::

:::{exercise}
:label: p3-ex-ex-richardson

Show that for a disc $\tfrac13\bigl(4A_{\varepsilon/2} - A_\varepsilon\bigr) = \pi r^2$ up to
exponentially small terms. Would the same extrapolation remove the error of the grid sums in
{doc}`02_area_convergence`, if the grid is refined with $\varepsilon$?
:::

:::{solution} p3-ex-ex-richardson
:class: dropdown

$A_\varepsilon = \pi r^2 + c\varepsilon^2$ with $c = \pi^3/12$, so
$4A_{\varepsilon/2}-A_\varepsilon = 4\pi r^2 + c\varepsilon^2 - \pi r^2 - c\varepsilon^2 = 3\pi r^2$.
For the grid sums with $\varepsilon = 1.5h$ the smoothing part is removed in the same way, and
what remains is the extrapolated lattice error $\tfrac13(4e_{h/2}-e_h)$. With the measured
lattice residuals, which behave roughly like $h^{3/2}$ and are $10^{-12}$ to $10^{-11}$ m$^2$
at $r/h = 20$ to $80$, the extrapolated area is correct to about that level.
:::

:::{exercise}
:label: p3-ex-ex-centroid

Show that the mask of a disc has its centroid exactly at the centre:
$\int x\,\chi\dd x\big/\int\chi\dd x = c$. Then compute $\partial_{c_x}$ of the first moment
$\int x\,\chi\dd x$ and compare with the Hadamard formula $\int_\Gamma x\,n_x\dd s$.
:::

:::{solution} p3-ex-ex-centroid
:class: dropdown

$\chi(x) = H_\varepsilon(|x-c|-r)$ is symmetric under $x-c\mapsto-(x-c)$, so
$\int(x-c)\chi\dd x = 0$. Then $\int x\chi = cA_\varepsilon$ and
$\partial_{c_x}\int x_1\chi = A_\varepsilon = \pi r^2 + \pi^3\varepsilon^2/12$. The sharp value is
$\int_\Gamma x_1n_x\dd s = \int_\Omega\partial_{x_1}x_1\dd x = \pi r^2$ (divergence theorem). The
difference is the smoothing error, as in {prf:ref}`p3-03-prop-average`.
:::

:::{exercise}
:label: p3-ex-ex-forward

Repeat the step-size analysis of {doc}`03_mask_derivatives` for the forward difference
$(J(\theta+\delta e_j)-J(\theta))/\delta$. What is the optimal step, and what relative
accuracy can one expect for the disc functional? Why does the gate use central differences?
:::

:::{solution} p3-ex-ex-forward
:class: dropdown

The error is $\tfrac\delta2\partial_j^2J + O(u|J|/\delta)$, minimised at
$\delta^\ast\sim\sqrt{2u|J|/|\partial_j^2J|}$, with a minimum error of order
$\sqrt{u|J||\partial_j^2J|}$, i.e. a relative accuracy of roughly $\sqrt u\approx10^{-8}$ for a
well-scaled problem. Central differences reach about $u^{2/3}\approx2\times10^{-11}$, which is
what the measurements show; that leaves room for the gate's tolerance $10^{-5}$ to be strict
without being sensitive to the step.
:::
