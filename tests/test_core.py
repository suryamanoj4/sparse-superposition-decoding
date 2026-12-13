from __future__ import annotations

import unittest

import numpy as np

from src.codes import sample_atoms
from src.decoders import matrix_omp, soft_threshold
from src.states import build_state, make_probes
from src.tasks.synthetic import DEFAULT_DECODERS, TrialSpec, run_trial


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


class TestTrial(unittest.TestCase):
    def test_trial_rows(self) -> None:
        spec = TrialSpec(d=8, num_atoms=4, sparsity=1, num_probes=4, seed=1)
        rows = run_trial(spec)
        self.assertEqual(len(rows), len(DEFAULT_DECODERS))
        self.assertEqual({row["decoder"] for row in rows}, set(DEFAULT_DECODERS))
        for row in rows:
            self.assertTrue(0.0 <= row["exact"] <= 1.0)
            self.assertGreaterEqual(row["rel_err"], 0.0)


if __name__ == "__main__":
    unittest.main()
