"""State construction and probe design."""

from __future__ import annotations

import numpy as np


def build_state(keys: np.ndarray, values: np.ndarray) -> np.ndarray:
    """Build the additive linear-attention state ``S = sum_i v_i k_i^T``.

    Parameters
    ----------
    keys:
        ``(d, C)`` matrix of key columns.
    values:
        ``(d, C)`` matrix of value columns.

    Returns
    -------
    ``(d, d)`` state matrix.
    """

    if keys.ndim != 2 or values.ndim != 2:
        raise ValueError("keys and values must be 2-D")
    if keys.shape != values.shape:
        raise ValueError("keys and values must have the same shape")
    return values @ keys.T


def make_probes(
    d: int,
    num_probes: int,
    *,
    query: np.ndarray | None = None,
    rng: np.random.Generator | None = None,
    orthonormal: bool = True,
) -> np.ndarray:
    """Construct a ``(d, T)`` probe matrix.

    The first probe is always the query when ``query`` is supplied, so that
    ``Y[:, 0] = S q`` is exactly the standard readout.  The remaining probes
    are random directions.  When ``orthonormal`` is true they are
    orthonormalized against the query and each other, which makes the probe
    signatures well conditioned and keeps the first probe interpretable.
    """

    if d <= 0:
        raise ValueError("d must be positive")
    if not (1 <= num_probes <= d):
        raise ValueError("num_probes must be in [1, d]")
    if rng is None:
        rng = np.random.default_rng(0)
    if query is None:
        query = rng.normal(size=d)
    query = np.asarray(query, dtype=np.float64).reshape(d)
    norm = np.linalg.norm(query)
    if norm == 0:
        raise ValueError("query must be nonzero")
    query = query / norm

    probes = rng.normal(size=(d, num_probes))
    if num_probes > 1:
        probes[:, 1:] -= np.outer(query, query @ probes[:, 1:])
    if orthonormal:
        # Modified Gram-Schmidt with the query pinned as the first column.
        probes[:, 0] = query
        for j in range(1, num_probes):
            for k in range(j):
                probes[:, j] -= probes[:, k] * (probes[:, k] @ probes[:, j])
            n = np.linalg.norm(probes[:, j])
            if n < 1e-12:
                # Extremely unlikely with Gaussian draws; resample defensively.
                probes[:, j] = rng.normal(size=d)
                probes[:, j] -= probes[:, :j] @ (probes[:, :j].T @ probes[:, j])
                n = np.linalg.norm(probes[:, j])
            probes[:, j] /= n
    else:
        probes[:, 0] = query
        probes /= np.linalg.norm(probes, axis=0, keepdims=True)

    return probes


def probe_state(state: np.ndarray, probes: np.ndarray) -> np.ndarray:
    """Return ``Y = S Q`` with shape ``(d, T)``."""

    if state.ndim != 2 or state.shape[0] != state.shape[1]:
        raise ValueError("state must be square")
    if probes.ndim != 2 or probes.shape[0] != state.shape[0]:
        raise ValueError("probes must have shape (d, T)")
    return state @ probes
