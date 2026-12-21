---
jupytext:
  text_representation:
    extension: .md
    format_name: myst
    format_version: 0.13
    jupytext_version: 1.11.4
kernelspec:
  display_name: Python 3
  language: python
  name: python3
---

# What is the theory behind LRE?

Layerwise Richardson extrapolation (LRE) treats the noise scale of each
circuit layer as a separate variable {cite}`Russo_2024_LRE`. You can also
[group layers into chunks](lre-3-options.md#chunking-a-circuit-into-fewer-layers)
and use one variable per chunk.

## Choose the scale factors

Let $L$ be the number of layers or chunks and $d$ the degree of the
extrapolating polynomial. Each [unitary fold](zne-5-theory.md) adds two
copies of a layer, one inverted and one forward. With `fold_multiplier`
equal to $m$, the step between scale factors is $h = 2m$.

A folding pattern $\boldsymbol{\alpha}$ assigns a nonnegative integer
$\alpha_j$ to each layer $j$. Mitiq generates all patterns with
$|\boldsymbol{\alpha}| = \sum_{j=1}^L \alpha_j \le d$. Each pattern gives
one circuit with scale factors $\lambda_j = 1 + h\alpha_j$.

For example, with two layers, `degree=2`, and `fold_multiplier=1`, Mitiq
generates six circuits. The last column gives the weight for each circuit
in the order returned by {func}`.get_scale_factor_vectors`.

| Folding pattern | Scale factors | Weight |
| --- | --- | ---: |
| $(0, 0)$ | $(1, 1)$ | $3$ |
| $(1, 0)$ | $(3, 1)$ | $-3/2$ |
| $(0, 1)$ | $(1, 3)$ | $-3/2$ |
| $(2, 0)$ | $(5, 1)$ | $3/8$ |
| $(1, 1)$ | $(3, 3)$ | $1/4$ |
| $(0, 2)$ | $(1, 5)$ | $3/8$ |

In general, the [stars and bars formula](https://en.wikipedia.org/wiki/Stars_and_bars_%28combinatorics%29)
gives $N = \binom{L+d}{d}$ patterns. This is also the number of monomials
of total degree at most $d$ in $L$ variables.

## Extrapolate to zero noise

Let $z_i$ be the expectation value measured on circuit $i$. LRE estimates
the expectation value at zero noise as a weighted sum
$O_{\mathrm{LRE}} = \sum_{i=1}^N \eta_i z_i$. The weights must reproduce
the value of each monomial at zero. They sum to one for the constant
term and cancel every nonconstant term through degree $d$.

In the two-layer example, the monomials are
$1, \lambda_1, \lambda_2, \lambda_1^2, \lambda_1\lambda_2, \lambda_2^2$.
Evaluating them at each scale vector gives one row of the
{func}`.sample_matrix` $A$. For instance, the row for $(3, 1)$ is
$(1, 3, 1, 9, 3, 1)$.

With the constant term first, the weights satisfy
$A^T\boldsymbol{\eta} = (1, 0, \ldots, 0)^T$. Equivalently, replace row
$i$ of $A$ with $(1, 0, \ldots, 0)$ to obtain $B_i$. Then

$$
\eta_i = \frac{\det B_i}{\det A}.
$$

## How Mitiq computes the weights

The determinants can overflow even when the weights are small.
{func}`.multivariate_richardson_coefficients` computes the same weights
directly from the folding patterns, without building the sample matrix.

Rescale each coordinate to $x_j = (\lambda_j - 1)/h$. At a sampled
point, $x_j = \alpha_j$. Add one coordinate to make the sum equal to $d$.

$$
x_0 = d - \sum_{j=1}^L x_j, \qquad
\alpha_0 = d - |\boldsymbol{\alpha}|.
$$

These points lie on a simplex. For each pattern, the corresponding
Lagrange basis polynomial is

$$
P_{\boldsymbol{\alpha}}(x) =
\prod_{j=0}^L \binom{x_j}{\alpha_j}.
$$

Here $\binom{x}{k} = x(x-1)\cdots(x-k+1)/k!$ for $k>0$, and
$\binom{x}{0}=1$. At the pattern's own point every factor is one.
At any other sampled point, at least one coordinate is smaller than
$\alpha_j$ because the coordinates sum to the same total. That factor
is zero, so the polynomial selects exactly one circuit's result.

At zero noise, all $\lambda_j=0$, so $x_j=-1/h$ for $j\ge 1$ and
$x_0=d+L/h$. Evaluating the polynomial there gives the weight

$$
\eta_{\boldsymbol{\alpha}} =
\binom{d+L/h}{d-|\boldsymbol{\alpha}|}
\prod_{j=1}^L \binom{-1/h}{\alpha_j}.
$$

For example, the pattern $(1, 0)$ in the table has weight
$\binom{3}{1}\binom{-1/2}{1}\binom{-1/2}{0}=-3/2$.
Mitiq uses exact rational arithmetic until it converts each weight to a
floating-point number. Cancellation can still affect the final weighted sum.
