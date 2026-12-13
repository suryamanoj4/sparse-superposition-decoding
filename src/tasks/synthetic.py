"""Synthetic associative-memory trials for the phase diagram."""

from __future__ import annotations

from dataclasses import dataclass
import time

import numpy as np

from src.codes import sample_atoms
from src.decoders import (
    block_address_readout,
    matrix_iht,
    matrix_omp,
    oracle_support_readout,
    recover_target,
)
from src.metrics import recovery_metrics
from src.states import build_state, make_probes


DEFAULT_DECODERS = (
    "linear",
    "soft_threshold",
    "topk",
    "matrix_omp_1probe",
    "matrix_omp",
    "matrix_iht",
    "oracle_support",
    "oracle_value",
)

BLOCK_DECODERS = DEFAULT_DECODERS + ("block_address",)


@dataclass(frozen=True)
class TrialSpec:
    d: int
    num_atoms: int
    sparsity: int
    num_probes: int
    mode: str = "random"
    seed: int = 0
    threshold_scale: float = 1.0
    max_atoms: int | None = None


def _max_atoms(spec: TrialSpec) -> int:
    if spec.max_atoms is not None:
        return min(spec.max_atoms, spec.num_atoms)
    # The target atom is normally selected early.  Capping the greedy path
    # keeps the phase sweep tractable while still allowing enough deflation to
    # expose the multi-probe effect; full recovery remains available via
    # ``max_atoms=C``.
    return min(spec.num_atoms, max(8, 2 * spec.num_probes))


def run_trial(spec: TrialSpec) -> list[dict[str, float]]:
    """Run one synthetic trial and return one row per decoder."""

    atoms = sample_atoms(
        spec.d,
        spec.num_atoms,
        spec.sparsity,
        mode=spec.mode,
        seed=spec.seed,
    )
    state = build_state(atoms.keys, atoms.values)

    rng = np.random.default_rng(spec.seed + 10_000)
    query = atoms.keys[:, 0]
    probes = make_probes(
        spec.d,
        spec.num_probes,
        query=query,
        rng=rng,
        orthonormal=True,
    )
    Y = state @ probes

    true_value = atoms.values[:, 0]
    true_support = atoms.value_supports[0]
    target_index = 0
    interference = Y[:, 0] - true_value

    rows: list[dict[str, float]] = []
    decoders = BLOCK_DECODERS if spec.mode == "block" else DEFAULT_DECODERS
    for decoder in decoders:
        start = time.perf_counter()
        selected_count = 0
        if decoder == "oracle_support":
            estimate = oracle_support_readout(Y[:, 0], true_support)
        elif decoder == "oracle_value":
            estimate = true_value.copy()
        elif decoder == "block_address":
            estimate = block_address_readout(Y, true_support)
        elif decoder == "matrix_iht":
            V_hat = matrix_iht(
                Y,
                atoms.keys,
                probes,
                spec.sparsity,
                max_iters=60,
            )
            estimate = V_hat[:, target_index].copy()
        elif decoder == "matrix_omp":
            V_hat, selected = matrix_omp(
                Y,
                atoms.keys,
                probes,
                max_atoms=_max_atoms(spec),
            )
            selected_count = int(selected.size)
            estimate = V_hat[:, target_index].copy() if target_index in selected else np.zeros(spec.d)
        elif decoder == "matrix_omp_1probe":
            V_hat, selected = matrix_omp(
                Y[:, :1],
                atoms.keys,
                probes[:, :1],
                max_atoms=_max_atoms(spec),
            )
            selected_count = int(selected.size)
            estimate = V_hat[:, target_index].copy() if target_index in selected else np.zeros(spec.d)
        else:
            estimate = recover_target(
                decoder,
                Y,
                keys=atoms.keys,
                probes=probes,
                target_index=target_index,
                sparsity=spec.sparsity,
                threshold_scale=spec.threshold_scale,
            )
        elapsed = time.perf_counter() - start

        metrics = recovery_metrics(
            estimate,
            true_value,
            true_support,
            spec.sparsity,
        )
        rows.append(
            {
                "d": spec.d,
                "C": spec.num_atoms,
                "C_over_d": spec.num_atoms / spec.d,
                "s": spec.sparsity,
                "T": spec.num_probes,
                "mode": spec.mode,
                "seed": spec.seed,
                "decoder": decoder,
                "rel_err": metrics["rel_err"],
                "cosine": metrics["cosine"],
                "exact": metrics["exact"],
                "support_f1": metrics["support_f1"],
                "interference_norm": float(np.linalg.norm(interference)),
                "selected_count": float(selected_count),
                "seconds": elapsed,
            }
        )
    return rows
