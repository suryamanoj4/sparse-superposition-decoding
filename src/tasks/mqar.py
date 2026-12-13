"""Static many-query associative recall (MQAR-style) trials.

This is the readout-level MQAR benchmark: a fixed set of queried key-value
pairs plus unqueried distractor pairs is written into one matrix state, and
each query key is decoded from the same state.  It isolates the readout
question from sequence modelling and learned code heads; the learned MQAR
harness in the proposal is the next step.
"""

from __future__ import annotations

from dataclasses import dataclass
import time

import numpy as np

from src.codes import sample_atoms
from src.decoders import (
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


@dataclass(frozen=True)
class MQARSpec:
    d: int
    num_pairs: int
    num_distractors: int
    sparsity: int
    num_probes: int
    mode: str = "random"
    seed: int = 0
    query_limit: int | None = None
    threshold_scale: float = 1.0
    max_atoms: int | None = None


def _query_indices(spec: MQARSpec) -> range:
    if spec.query_limit is None:
        return range(spec.num_pairs)
    return range(min(spec.num_pairs, spec.query_limit))


def _max_atoms(spec: MQARSpec) -> int:
    total = spec.num_pairs + spec.num_distractors
    if spec.max_atoms is not None:
        return min(spec.max_atoms, total)
    return min(total, max(8, 2 * spec.num_probes))


def run_trial(spec: MQARSpec) -> list[dict[str, float]]:
    """Run one static MQAR trial and return one row per (query, decoder)."""

    total_atoms = spec.num_pairs + spec.num_distractors
    atoms = sample_atoms(
        spec.d,
        total_atoms,
        spec.sparsity,
        mode=spec.mode,
        seed=spec.seed,
    )
    state = build_state(atoms.keys, atoms.values)

    rows: list[dict[str, float]] = []
    for query_index in _query_indices(spec):
        rng = np.random.default_rng(spec.seed * 10_000 + query_index)
        probes = make_probes(
            spec.d,
            spec.num_probes,
            query=atoms.keys[:, query_index],
            rng=rng,
            orthonormal=True,
        )
        Y = state @ probes

        true_value = atoms.values[:, query_index]
        true_support = atoms.value_supports[query_index]
        interference = Y[:, 0] - true_value

        for decoder in DEFAULT_DECODERS:
            start = time.perf_counter()
            selected_count = 0
            if decoder == "oracle_support":
                estimate = oracle_support_readout(Y[:, 0], true_support)
            elif decoder == "oracle_value":
                estimate = true_value.copy()
            elif decoder == "matrix_iht":
                V_hat = matrix_iht(
                    Y,
                    atoms.keys,
                    probes,
                    spec.sparsity,
                    max_iters=60,
                )
                estimate = V_hat[:, query_index].copy()
            elif decoder == "matrix_omp":
                V_hat, selected = matrix_omp(
                    Y,
                    atoms.keys,
                    probes,
                    max_atoms=_max_atoms(spec),
                )
                selected_count = int(selected.size)
                estimate = (
                    V_hat[:, query_index].copy()
                    if query_index in selected
                    else np.zeros(spec.d)
                )
            elif decoder == "matrix_omp_1probe":
                V_hat, selected = matrix_omp(
                    Y[:, :1],
                    atoms.keys,
                    probes[:, :1],
                    max_atoms=_max_atoms(spec),
                )
                selected_count = int(selected.size)
                estimate = (
                    V_hat[:, query_index].copy()
                    if query_index in selected
                    else np.zeros(spec.d)
                )
            else:
                estimate = recover_target(
                    decoder,
                    Y,
                    keys=atoms.keys,
                    probes=probes,
                    target_index=query_index,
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
                    "num_pairs": spec.num_pairs,
                    "num_distractors": spec.num_distractors,
                    "C": total_atoms,
                    "C_over_d": total_atoms / spec.d,
                    "s": spec.sparsity,
                    "T": spec.num_probes,
                    "mode": spec.mode,
                    "seed": spec.seed,
                    "query_index": query_index,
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
