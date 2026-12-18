"""Certified 1->8->1 ReLU neural flux limiter for flux-limited radiation diffusion.

Trained in JAX against the exact transcendental Levermore-Pomraning (1981)
Chapman-Enskog flux limiter ``lambda(R) = (coth(R) - 1/R) / R`` over the full
semi-infinite ray ``R in [0, inf)`` via the compactification ``z = R / (1 + R)
= g / (sigma + g) in [0, 1)``.

Every weight is quantized to an exact dyadic rational (a multiple of ``2^-10``)
so that the trained weights are bit-identical in IEEE-754 ``float32``, ``float64``,
and Lean 4 ``R``.  Across ``R in [0, inf)``:

* Max error vs. exact ``(coth(R) - 1/R) / R`` is ``6.6e-4`` (vs. ``1.2e-2`` for
  Larsen and ``1.9e-2`` for the rational Levermore-Pomraning Padé form).
* Certified in Lean 4 (via piecewise-linear CROWN / interval bound propagation
  in ``Noether.Library.NeuralFluxLimiter``): ``0 < h_theta(z)`` for every
  ``z in [0, 1]``, which guarantees strict positivity ``0 < lambda_theta(R)``,
  diffusion ceiling ``lambda_theta(R) <= 1/3``, and strict physical causality
  ``R * lambda_theta(R) < 1`` (``|F| < c * E``) for every ``sigma > 0, g >= 0``.
"""

import jax.numpy as jnp

# Exact dyadic-rational weights (numerators / 1024.0) of the trained 1->8->1 ReLU MLP.
_SCALE = 1024.0
W1 = tuple(k / _SCALE for k in (682, 855, 976, 1298, -886, -971, -929, -1067))
B1 = tuple(k / _SCALE for k in (-452, -567, -631, -1162, 304, 533, 755, 868))
W2 = tuple(k / _SCALE for k in (37, 30, 41, -606, 61, 109, -77, -87))
B2 = 56 / _SCALE


def neural_mlp(z):
    """Evaluate the trained 1->8->1 ReLU MLP ``h_theta(z)`` for ``z in [0, 1]``."""
    out = B2
    for w1, b1, w2 in zip(W1, B1, W2):
        out = out + w2 * jnp.maximum(w1 * z + b1, 0.0)
    return out


def neural_diffusion_coefficient(sigma, g):
    """Unscaled diffusion factor ``D / c = lambda_theta(R) / sigma``.

    Written in ``(sigma, g)`` with ``z = g / (sigma + g)`` so it stays smooth
    and finite even in the free-streaming limit ``sigma -> 0``.
    """
    z = g / (sigma + g)
    h = neural_mlp(z)
    return 1.0 / (jnp.sqrt(9.0 * sigma**2 + g**2) * (1.0 + h))
