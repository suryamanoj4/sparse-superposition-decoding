"""Synthetic sparse key/value dictionaries.

The atom model is deliberately simple: every atom is a rank-one pair
``(k_i, v_i)`` with unit-norm, ``s``-sparse key and value vectors.

Two support families are provided:

``random``
    Supports are drawn independently and uniformly from all ``d`` coordinates.

``block``
    Coordinates are partitioned into blocks of size ``s``.  Atom ``i`` uses
    key block ``i % n_blocks`` and value block ``(i // n_blocks) % n_blocks``.
    This gives the disjoint-block regime used to test structured decoding; for
    ``s = 1`` it is the usual one-hot addressing regime.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np


@dataclass(frozen=True)
class AtomBatch:
    """A batch of sparse key/value atoms.

    Attributes
    ----------
    keys:
        ``(d, C)`` matrix whose columns are unit-norm keys.
    values:
        ``(d, C)`` matrix whose columns are unit-norm values.
    key_supports:
        ``(C, s)`` integer array of key support coordinates.
    value_supports:
        ``(C, s)`` integer array of value support coordinates.
    """

    keys: np.ndarray
    values: np.ndarray
    key_supports: np.ndarray
    value_supports: np.ndarray

    @property
    def d(self) -> int:
        return int(self.keys.shape[0])

    @property
    def num_atoms(self) -> int:
        return int(self.keys.shape[1])

    @property
    def sparsity(self) -> int:
        return int(self.key_supports.shape[1])


def _random_supports(rng: np.random.Generator, d: int, c: int, s: int) -> np.ndarray:
    if s == d:
        return np.tile(np.arange(d, dtype=np.int64), (c, 1))
    supports = np.empty((c, s), dtype=np.int64)
    for i in range(c):
        supports[i] = rng.choice(d, size=s, replace=False)
    return supports


def _block_supports(
    rng: np.random.Generator, d: int, c: int, s: int
) -> tuple[np.ndarray, np.ndarray]:
    if d % s != 0:
        raise ValueError(f"block mode requires d divisible by s, got d={d}, s={s}")
    n_blocks = d // s
    key_supports = np.empty((c, s), dtype=np.int64)
    value_supports = np.empty((c, s), dtype=np.int64)
    offsets = np.arange(s, dtype=np.int64)
    for i in range(c):
        key_block = i % n_blocks
        value_block = (i // n_blocks) % n_blocks
        key_supports[i] = key_block * s + offsets
        value_supports[i] = value_block * s + offsets
    return key_supports, value_supports


def _sparse_unit_vectors(
    rng: np.random.Generator,
    d: int,
    supports: np.ndarray,
    *,
    signs: bool = True,
) -> np.ndarray:
    c, s = supports.shape
    out = np.zeros((d, c), dtype=np.float64)
    cols = np.arange(c, dtype=np.int64)[:, None]
    if signs:
        vals = rng.choice(np.array([-1.0, 1.0]), size=(c, s))
    else:
        vals = rng.normal(size=(c, s))
    vals /= np.linalg.norm(vals, axis=1, keepdims=True)
    out[supports, cols] = vals
    return out


def sample_atoms(
    d: int,
    num_atoms: int,
    sparsity: int,
    *,
    mode: str = "random",
    seed: int | None = 0,
) -> AtomBatch:
    """Sample ``num_atoms`` unit-norm sparse key/value pairs.

    Parameters
    ----------
    d:
        State dimension.
    num_atoms:
        Number of atoms ``C``.
    sparsity:
        Number of nonzeros in each key and value.
    mode:
        ``"random"`` or ``"block"``.
    seed:
        RNG seed.
    """

    if d <= 0:
        raise ValueError("d must be positive")
    if num_atoms <= 0:
        raise ValueError("num_atoms must be positive")
    if not (1 <= sparsity <= d):
        raise ValueError("sparsity must be in [1, d]")
    if mode not in {"random", "block"}:
        raise ValueError(f"unknown mode: {mode}")

    rng = np.random.default_rng(seed)
    if mode == "random":
        key_supports = _random_supports(rng, d, num_atoms, sparsity)
        value_supports = _random_supports(rng, d, num_atoms, sparsity)
    else:
        key_supports, value_supports = _block_supports(rng, d, num_atoms, sparsity)

    keys = _sparse_unit_vectors(rng, d, key_supports)
    values = _sparse_unit_vectors(rng, d, value_supports)
    return AtomBatch(
        keys=keys,
        values=values,
        key_supports=key_supports,
        value_supports=value_supports,
    )


def bit_capacity(d: int, sparsity: int, bits_per_float: int = 32) -> float:
    """Bit-capacity estimate from the proposal.

    ``C_max ~= b d^2 / (2 s (log(d/s) + b))``.

    This is an estimate, not a theorem implementation; it is used only to
    overlay reference curves on the phase diagram.
    """

    if d <= 0 or not (1 <= sparsity <= d):
        raise ValueError("invalid d/sparsity")
    if sparsity == d:
        ratio = max(1.0, math.log2(d / sparsity) + bits_per_float)
        return bits_per_float * d * d / (2.0 * sparsity * ratio)
    ratio = math.log2(d / sparsity) + bits_per_float
    return bits_per_float * d * d / (2.0 * sparsity * ratio)
