"""Readout baselines and sparse decoders.

The decoders here operate on a probe matrix ``Y = S Q``.  ``Q[:, 0]`` is the
query, so ``Y[:, 0] = S q`` is the ordinary linear-attention readout.
"""

from __future__ import annotations

import numpy as np


def linear_readout(Y: np.ndarray) -> np.ndarray:
    """The standard one-probe readout ``S q``."""

    if Y.ndim != 2 or Y.shape[1] < 1:
        raise ValueError("Y must have shape (d, T) with T >= 1")
    return Y[:, 0].copy()


def soft_threshold(y: np.ndarray, lam: float) -> np.ndarray:
    """Elementwise soft thresholding."""

    if lam < 0:
        raise ValueError("lam must be nonnegative")
    return np.sign(y) * np.maximum(np.abs(y) - lam, 0.0)


def topk(y: np.ndarray, sparsity: int) -> np.ndarray:
    """Keep the ``sparsity`` largest-magnitude entries."""

    if not (1 <= sparsity <= y.size):
        raise ValueError("sparsity must be in [1, d]")
    out = np.zeros_like(y)
    idx = np.argsort(np.abs(y))[-sparsity:]
    out[idx] = y[idx]
    return out


def oracle_support_readout(y: np.ndarray, true_support: np.ndarray) -> np.ndarray:
    """Keep the entries on the true support; an oracle-sparsity baseline."""

    out = np.zeros_like(y)
    out[np.asarray(true_support, dtype=np.int64)] = y[np.asarray(true_support, dtype=np.int64)]
    return out


def block_address_readout(
    Y: np.ndarray,
    value_support: np.ndarray,
    *,
    key_dot: float = 1.0,
) -> np.ndarray:
    """Read one value block from a block-addressed state.

    This is the structured achievability baseline.  With disjoint key and value
    blocks, and a query equal to the target key, the target value block of
    ``S q`` contains the target value and no other atom.  The decoder therefore
    only needs to select the block; it does not need to demix a superposition.
    """

    if Y.ndim != 2 or Y.shape[1] < 1:
        raise ValueError("Y must have shape (d, T) with T >= 1")
    out = np.zeros(Y.shape[0], dtype=np.float64)
    support = np.asarray(value_support, dtype=np.int64)
    out[support] = Y[support, 0] / key_dot
    return out


def matrix_iht(
    Y: np.ndarray,
    keys: np.ndarray,
    probes: np.ndarray,
    sparsity: int,
    *,
    max_iters: int = 80,
    tol: float = 1e-8,
) -> np.ndarray:
    """Column-sparse iterative hard thresholding for ``Y = V A``.

    Each column of ``V`` is constrained to have at most ``sparsity`` nonzeros.
    This is a stronger decoder than matrix-OMP in the sense that it uses the
    value-sparsity prior during every iteration rather than only at refit time.
    It is still a local, non-convex method; it is included to test whether the
    one-probe wall is decoder-limited or information-limited.
    """

    if Y.ndim != 2 or keys.ndim != 2 or probes.ndim != 2:
        raise ValueError("Y, keys, and probes must be 2-D")
    if Y.shape[0] != keys.shape[0] or Y.shape[0] != probes.shape[0]:
        raise ValueError("dimension mismatch")
    if Y.shape[1] != probes.shape[1]:
        raise ValueError("Y and probes must have the same number of probes")
    if not (1 <= sparsity <= Y.shape[0]):
        raise ValueError("sparsity must be in [1, d]")

    d, c = keys.shape
    signatures = keys.T @ probes  # (C, T)
    lipschitz = float(np.linalg.norm(signatures, 2) ** 2)
    if lipschitz <= 1e-12:
        return np.zeros((d, c), dtype=np.float64)
    step = 1.0 / lipschitz
    target_norm = max(float(np.linalg.norm(Y)), 1e-12)

    V = np.zeros((d, c), dtype=np.float64)
    for _ in range(max_iters):
        residual = Y - V @ signatures
        if float(np.linalg.norm(residual)) <= tol * target_norm:
            break
        V = V + step * (residual @ signatures.T)
        # Column-wise hard threshold.  The supports of different atoms are
        # independent in the synthetic model.
        for j in range(c):
            V[:, j] = topk(V[:, j], sparsity)
    return V


def matrix_omp(
    Y: np.ndarray,
    keys: np.ndarray,
    probes: np.ndarray,
    *,
    max_atoms: int | None = None,
    tol: float = 1e-10,
    ridge: float = 1e-10,
) -> tuple[np.ndarray, np.ndarray]:
    """Matrix OMP for ``Y = V A`` with known candidate keys.

    Each candidate atom ``i`` has a known probe signature
    ``A[i] = Q^T k_i`` and an unknown value column ``v_i``.  The algorithm
    greedily selects the atom whose signature best explains the residual, then
    re-fits all selected value columns by least squares.

    Parameters
    ----------
    Y:
        ``(d, T)`` probe responses.
    keys:
        ``(d, C)`` candidate key columns.  In the synthetic experiment this is
        the oracle key set; in MQAR it would be the key vocabulary.
    probes:
        ``(d, T)`` probe matrix.
    max_atoms:
        Maximum number of atoms to select.  Defaults to ``C``.
    tol:
        Relative residual tolerance for early stopping.
    ridge:
        Small Tikhonov term for the least-squares refit.

    Returns
    -------
    V_hat:
        ``(d, C)`` estimated value columns.  Unselected columns are zero.
    selected:
        Candidate indices in selection order.
    """

    if Y.ndim != 2 or keys.ndim != 2 or probes.ndim != 2:
        raise ValueError("Y, keys, and probes must be 2-D")
    if Y.shape[0] != keys.shape[0] or Y.shape[0] != probes.shape[0]:
        raise ValueError("dimension mismatch")
    if Y.shape[1] != probes.shape[1]:
        raise ValueError("Y and probes must have the same number of probes")

    d, c = keys.shape
    num_probes = probes.shape[1]
    if max_atoms is None:
        max_atoms = c
    max_atoms = min(max_atoms, c)

    signatures = keys.T @ probes  # (C, T)
    norms = np.sum(signatures * signatures, axis=1)
    valid = norms > 1e-12

    V_hat = np.zeros((d, c), dtype=np.float64)
    residual = Y.astype(np.float64, copy=True)
    selected: list[int] = []
    selected_mask = np.zeros(c, dtype=bool)
    target_norm = max(float(np.linalg.norm(Y)), 1e-12)

    for _ in range(max_atoms):
        if float(np.linalg.norm(residual)) <= tol * target_norm:
            break

        # Correlation of each candidate signature with the residual.
        proj = residual @ signatures.T  # (d, C)
        scores = np.sum(proj * proj, axis=0) / np.maximum(norms, 1e-12)
        scores[~valid | selected_mask] = -np.inf
        if not np.isfinite(scores).any():
            break
        i = int(np.argmax(scores))
        if not np.isfinite(scores[i]):
            break

        selected.append(i)
        selected_mask[i] = True

        # Refit all selected atoms jointly: Y ~ V_S A_S.
        A_S = signatures[selected]  # (k, T)
        gram = A_S @ A_S.T
        gram.flat[:: gram.shape[0] + 1] += ridge
        V_S = np.linalg.solve(gram, A_S @ Y.T).T  # (d, k)
        residual = Y - V_S @ A_S
        V_hat[:, selected] = V_S

    return V_hat, np.asarray(selected, dtype=np.int64)


def recover_target(
    decoder: str,
    Y: np.ndarray,
    *,
    keys: np.ndarray,
    probes: np.ndarray,
    target_index: int,
    sparsity: int,
    threshold_scale: float,
) -> np.ndarray:
    """Dispatch a decoder and return its estimate of one target value."""

    d = Y.shape[0]
    if decoder == "linear":
        return linear_readout(Y)
    if decoder == "soft_threshold":
        # Interference standard deviation is roughly sqrt(C / d); the scale is
        # exposed so the phase diagram can report threshold sensitivity.
        c = keys.shape[1]
        lam = threshold_scale * np.sqrt(c / d)
        return soft_threshold(Y[:, 0], lam)
    if decoder == "topk":
        return topk(Y[:, 0], sparsity)
    if decoder == "oracle_support":
        raise ValueError("oracle_support requires the true support; use recover_target_oracle")
    if decoder == "matrix_omp":
        V_hat, selected = matrix_omp(Y, keys, probes, max_atoms=keys.shape[1])
        if target_index in selected:
            return V_hat[:, target_index].copy()
        return np.zeros(d, dtype=np.float64)
    if decoder == "matrix_omp_1probe":
        V_hat, selected = matrix_omp(
            Y[:, :1], keys, probes[:, :1], max_atoms=keys.shape[1]
        )
        if target_index in selected:
            return V_hat[:, target_index].copy()
        return np.zeros(d, dtype=np.float64)
    if decoder == "matrix_iht":
        V_hat = matrix_iht(Y, keys, probes, sparsity)
        return V_hat[:, target_index].copy()
    if decoder == "block_address":
        raise ValueError("block_address requires the true value block; use the task")
    raise ValueError(f"unknown decoder: {decoder}")


def recover_target_oracle(
    Y: np.ndarray,
    *,
    true_support: np.ndarray,
    true_value: np.ndarray,
) -> np.ndarray:
    """Oracle baselines: true value and true-support projection."""

    return true_value.copy()
