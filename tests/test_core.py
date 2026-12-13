from __future__ import annotations

import unittest

import numpy as np

from src.codes import sample_atoms
from src.decoders import block_address_readout, matrix_iht, matrix_omp, soft_threshold
from src.states import build_state, make_probes
from src.tasks.mqar import DEFAULT_DECODERS as MQAR_DECODERS, MQARSpec, run_trial as run_mqar_trial
from src.tasks.synthetic import (
    BLOCK_DECODERS,
    DEFAULT_DECODERS,
    TrialSpec,
    run_trial,
)


class TestCodes(unittest.TestCase):
    def test_atom_norms_and_sparsity(self) -> None:
        atoms = sample_atoms(16, 24, 4, seed=3)
        self.assertEqual(atoms.keys.shape, (16, 24))
        self.assertEqual(atoms.values.shape, (16, 24))
        np.testing.assert_allclose(np.linalg.norm(atoms.keys, axis=0), 1.0, atol=1e-12)
        np.testing.assert_allclose(np.linalg.norm(atoms.values, axis=0), 1.0, atol=1e-12)
        self.assertTrue(np.all((atoms.keys != 0).sum(axis=0) == 4))
        self.assertTrue(np.all((atoms.values != 0).sum(axis=0) == 4))

    def test_state_is_sum_of_outer_products(self) -> None:
        atoms = sample_atoms(12, 8, 3, seed=4)
        state = build_state(atoms.keys, atoms.values)
        expected = sum(
            np.outer(atoms.values[:, i], atoms.keys[:, i])
            for i in range(atoms.num_atoms)
        )
        np.testing.assert_allclose(state, expected, atol=1e-12)


class TestProbes(unittest.TestCase):
    def test_query_is_first_probe_and_probes_are_orthonormal(self) -> None:
        rng = np.random.default_rng(5)
        q = rng.normal(size=16)
        q /= np.linalg.norm(q)
        Q = make_probes(16, 8, query=q, rng=rng)
        self.assertEqual(Q.shape, (16, 8))
        np.testing.assert_allclose(Q[:, 0], q, atol=1e-12)
        np.testing.assert_allclose(Q.T @ Q, np.eye(8), atol=1e-10)


class TestDecoders(unittest.TestCase):
    def test_soft_threshold(self) -> None:
        y = np.array([0.1, -0.2, 1.5, -2.0])
        out = soft_threshold(y, 0.5)
        np.testing.assert_allclose(out, np.array([0.0, 0.0, 1.0, -1.5]))

    def test_matrix_omp_recovers_with_enough_probes(self) -> None:
        atoms = sample_atoms(16, 8, 2, seed=7)
        state = build_state(atoms.keys, atoms.values)
        rng = np.random.default_rng(8)
        q = atoms.keys[:, 0]
        Q = make_probes(16, 16, query=q, rng=rng)
        Y = state @ Q
        V_hat, selected = matrix_omp(Y, atoms.keys, Q, max_atoms=8)
        self.assertIn(0, selected.tolist())
        err = np.linalg.norm(V_hat[:, 0] - atoms.values[:, 0])
        self.assertLess(err, 0.2)

    def test_matrix_iht_returns_column_sparse_estimate(self) -> None:
        atoms = sample_atoms(12, 8, 2, seed=9)
        state = build_state(atoms.keys, atoms.values)
        rng = np.random.default_rng(10)
        Q = make_probes(12, 12, query=atoms.keys[:, 0], rng=rng)
        Y = state @ Q
        V_hat = matrix_iht(Y, atoms.keys, Q, 2, max_iters=20)
        self.assertEqual(V_hat.shape, atoms.values.shape)
        self.assertTrue(np.all((V_hat != 0).sum(axis=0) <= 2))

    def test_block_address_is_exact_in_structured_regime(self) -> None:
        d, s = 16, 2
        n_blocks = d // s
        atoms = sample_atoms(d, n_blocks * n_blocks, s, mode="block", seed=11)
        state = build_state(atoms.keys, atoms.values)
        rng = np.random.default_rng(12)
        Q = make_probes(d, d, query=atoms.keys[:, 0], rng=rng)
        Y = state @ Q
        estimate = block_address_readout(Y, atoms.value_supports[0])
        np.testing.assert_allclose(estimate, atoms.values[:, 0], atol=1e-10)


class TestTrial(unittest.TestCase):
    def test_trial_rows(self) -> None:
        spec = TrialSpec(d=8, num_atoms=4, sparsity=1, num_probes=4, seed=1)
        rows = run_trial(spec)
        self.assertEqual(len(rows), len(DEFAULT_DECODERS))
        self.assertEqual({row["decoder"] for row in rows}, set(DEFAULT_DECODERS))
        for row in rows:
            self.assertTrue(0.0 <= row["exact"] <= 1.0)
            self.assertGreaterEqual(row["rel_err"], 0.0)

    def test_block_trial_includes_block_address(self) -> None:
        spec = TrialSpec(
            d=8,
            num_atoms=4,
            sparsity=2,
            num_probes=4,
            mode="block",
            seed=1,
        )
        rows = run_trial(spec)
        self.assertEqual(len(rows), len(BLOCK_DECODERS))
        self.assertEqual({row["decoder"] for row in rows}, set(BLOCK_DECODERS))

    def test_mqar_rows_and_exact_recovery_with_full_probes(self) -> None:
        spec = MQARSpec(
            d=8,
            num_pairs=2,
            num_distractors=0,
            sparsity=1,
            num_probes=8,
            seed=21,
            query_limit=2,
        )
        rows = run_mqar_trial(spec)
        self.assertEqual(len(rows), 2 * len(MQAR_DECODERS))
        omp = [row for row in rows if row["decoder"] == "matrix_omp"]
        self.assertTrue(all(row["exact"] == 1.0 for row in omp))


if __name__ == "__main__":
    unittest.main()
