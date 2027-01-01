"""Small exact checks of the risk calculations, independent of the public datasets."""
from itertools import permutations, product

import numpy as np

from .bounds import cdf_risk, gain


def test_inverse_cdf_counterexample():
    q = np.array([[0, .5, .5], [.5, .5, 0]])
    (var, change), = cdf_risk(q, [np.zeros(2, dtype=int)], np.arange(2))
    np.testing.assert_allclose(var[0, 1], .5)
    np.testing.assert_allclose((var - change)[0, 1], 1.)


def test_inverse_cdf_enumerated():
    # Enumerate one of two equiprobable half-stratum midpoints per row.
    # All cell boundaries lie on the resulting grid.
    q = np.array([[1, 2, 3], [0, 2, 4], [4, 1, 1]]) / 6
    keys = [np.array([0, 0, 0]), np.array([0, 1, 0])]
    draws = []
    for labels in permutations(range(3)):
        for jitter in product([.25, .75], repeat=3):
            u = (np.array(labels) + jitter) / 3
            draws.append((q.cumsum(axis=1) <= u[:, None]).sum(axis=1))
    for key, (var, change) in zip(keys, cdf_risk(q, keys, np.arange(3)), strict=True):
        counts = np.array([np.eye(3)[np.array(draws)[:, key == g]].sum(axis=1)
                           for g in np.unique(key)])
        np.testing.assert_allclose(counts.var(axis=1), var - change, atol=1e-12)


def test_race_bound_enumerated():
    # Uniform on different supports. For fixed stratum labels the winners are
    # independent across rows, uniform among tied largest active labels.
    q = np.array([[1/3, 1/3, 1/3], [.5, .5, 0], [0, .5, .5]])
    keys = [np.array([0, 0, 0]), np.array([0, 1, 0]), np.arange(3)]
    conditional = []
    for perms in product(permutations(range(3)), repeat=3):
        labels = np.where(q > 0, np.asarray(perms).T, -1)
        winner = labels == labels.max(axis=1, keepdims=True)
        conditional.append(winner / winner.sum(axis=1, keepdims=True))
    p = np.array(conditional)
    np.testing.assert_allclose(p.mean(axis=0), q)
    for key, bound in zip(keys, gain(q, keys, np.arange(3)), strict=True):
        exact = 0.
        for g in np.unique(key):
            mask = key == g
            a = p[:, mask, :]
            variance = (a * (1 - a)).mean(axis=0).sum() + a.sum(axis=1).var(axis=0).sum()
            exact += (q[mask] * (1 - q[mask])).sum() - variance
        assert -1e-12 <= bound <= exact / len(q) + 1e-12
        assert (bound > 1e-12) == (len(np.unique(key)) < len(q))


def test_block_bound_and_tail():
    # For two fair binary outcomes each centered stratum mean is
    # (r + 1/2)/b - 1/2. Its variance is (b^2 - 1)/(12 b^2).
    for n in (1, 2, 7, 32, 33, 67):
        q = np.full((n, 2), .5)
        full, tail = divmod(n, 32)
        sizes = [32] * full + ([tail] if tail else [])
        lower = sum(2 * b * (b*b - 1) / (12 * b*b) for b in sizes) / n
        actual = sum(2 * (b/4 - (b+1)/12) for b in sizes if b > 1) / n
        value, = gain(q, [np.zeros(n, dtype=int)], np.arange(n))
        np.testing.assert_allclose(value, lower, atol=1e-12)
        assert value <= actual + 1e-12
