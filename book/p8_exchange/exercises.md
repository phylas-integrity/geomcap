(p8-ex)=
# Exercises for Part VIII

These exercises use the floating-point model {eq}`p8-01-round`, the hi/lo split of
{prf:ref}`p8-01-thm-split` and the bridge contract of {doc}`02_bridge_contract`.

:::{exercise}
:label: p8-ex-ex-three

Extend the split to three float32 parts: $\mathrm{hi} = \operatorname{fl}_{32}(v)$,
$\mathrm{mid} = \operatorname{fl}_{32}(v-\mathrm{hi})$, $\mathrm{lo} = \operatorname{fl}_{32}(v-\mathrm{hi}-\mathrm{mid})$.
What relative accuracy does $\mathrm{hi}+\mathrm{mid}+\mathrm{lo}$ have, and is it worth it for float64
input?
:::

:::{solution} p8-ex-ex-three
:class: dropdown

Each stage gains 24 bits, so the representation error is at most about $2^{-72}|v|$. But a
float64 value has only 53 significant bits: after two stages the residual $d - \mathrm{lo}$ is
already a multiple of $\operatorname{ulp}_{64}(v)$ of at most $53-48 = 5$ significant bits,
which the third part captures exactly. Three parts therefore reproduce $v$ exactly (barring
underflow), at 50 % more storage than two parts, which are already accurate to $2^{-48}$.
:::

:::{exercise}
:label: p8-ex-ex-shift

A field $p\approx101325$ Pa varies by only $\pm50$ Pa. Instead of the split, one could store
$p - p_0$ in float32 with $p_0 = 101325$ kept in the metadata. Bound the error of this scheme
and compare it with the split.
:::

:::{solution} p8-ex-ex-shift
:class: dropdown

$|p-p_0|\le50<2^6$, so the float32 error is at most $2^{5-24} = 2^{-19}\approx1.9\times10^{-6}$ Pa,
assuming $p-p_0$ is computed exactly in float64 (it is, by Sterbenz's lemma, when $p$ and $p_0$
are within a factor two). That just misses a $10^{-6}$ gate, and its accuracy depends on the
field's range, whereas the split guarantees $2^{-48}|p|\approx3.6\times10^{-10}$ Pa for any field.
A generic viewer would also display $p-p_0$ rather than $p$.
:::

:::{exercise}
:label: p8-ex-ex-sum

Let $v$ be a float64 number with $2^e\le|v|<2^{e+1}$, and $\mathrm{hi}$, $\mathrm{lo}$ its split.
Show that $\mathrm{hi}$ and $\mathrm{lo}$ are integer multiples of $2^{e-52}$, and deduce that the
float64 sum $\mathrm{hi}+\mathrm{lo}$ is exact whenever $|\mathrm{hi}+\mathrm{lo}|<2^{e+1}$
({prf:ref}`p8-01-rem-exact`).
:::

:::{solution} p8-ex-ex-sum
:class: dropdown

$v$ is a multiple of $\operatorname{ulp}_{64}(v) = 2^{e-52}$. $\mathrm{hi}$ is a multiple of
$\operatorname{ulp}_{32}$ of its own binade, which is at least $2^{e-23}$, a multiple of
$2^{e-52}$. So $d = v-\mathrm{hi}$ is a multiple of $2^{e-52}$, and rounding $d$ to 24 bits gives a
multiple of a power of two that is at least the last bit of $d$, hence again a multiple of
$2^{e-52}$. The sum is then a multiple of $2^{e-52}$ of modulus below $2^{e+1}$, which needs at
most 53 significant bits, so it is a float64 number and the addition is exact.
:::

:::{exercise}
:label: p8-ex-ex-batch

Using the bridge, write (in words or code) a function that takes $k$ parameter vectors from a
UQ sampler and returns, for each, the mask area and its gradient, in one compiled call. What
are the output shapes for the NACA section?
:::

:::{solution} p8-ex-ex-batch
:class: dropdown

```python
def area(t):
    return jnp.sum(cfdlab.mask(grid, t, eps, geo)) * h * h

batched = jax.jit(jax.vmap(jax.value_and_grad(area)))
areas, grads = batched(thetas)          # thetas: (k, 4)
```

`geo`, `grid`, `h` and `eps` are closed over. For the NACA section `areas` has shape `(k,)`
and `grads` has shape `(k, 4)`.
:::

:::{exercise}
:label: p8-ex-ex-units

A solver works in millimetres. Which bridge inputs and outputs must it convert, and how do
the shape gradient and the mask change if it forgets?
:::

:::{solution} p8-ex-ex-units
:class: dropdown

`grid_xy` must be converted to metres before calling `mask` and `sdf_on_grid`, and the
returned $\phi$, points, $V$ for length parameters, and the weights are in metres. If the grid
is passed in millimetres, the mask is evaluated at points 1000 times too far away and is
essentially zero. In `shape_gradient` the density $g$ is per unit length along the boundary in
metres; a density given per millimetre multiplies the result by 1000. For `CylinderChannel`,
$\theta$ is itself in metres; for `Naca4` it is dimensionless with unit chord, so a solver whose
chord is not 1 m must scale the geometry itself.
:::
