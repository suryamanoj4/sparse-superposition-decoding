"""Tests for the learned amortized decoder (skipped if torch is absent)."""

from __future__ import annotations

import unittest

try:
    import torch
except ModuleNotFoundError:  # pragma: no cover - exercised on the NumPy-only env
    torch = None


@unittest.skipUnless(torch is not None, "torch is not installed")
class LearnedDecoderTest(unittest.TestCase):
    def test_dataset_shapes(self) -> None:
        from src.learned.data import SuperpositionSpec, fixed_cell_dataset

        ds = fixed_cell_dataset(8, 4, 2, 4, length=3, seed=0)
        item = ds[0]
        self.assertEqual(tuple(item["Y"].shape), (8, 4))
        self.assertEqual(tuple(item["q"].shape), (8,))
        self.assertEqual(tuple(item["value"].shape), (8,))
        self.assertEqual(tuple(item["support"].shape), (8,))
        self.assertEqual(int(item["support"].sum()), 2)
        self.assertAlmostEqual(float(torch.linalg.vector_norm(item["value"])), 1.0, places=5)

    def test_decoder_forward_and_backward(self) -> None:
        from src.learned.decoder import AmortizedDecoder, decoder_loss

        model = AmortizedDecoder(8, 4, hidden=32, depth=2)
        Y = torch.randn(5, 8, 4)
        q = torch.randn(5, 8)
        value = torch.randn(5, 8)
        support = (torch.rand(5, 8) > 0.5).float()
        value_hat, support_logits = model(Y, q)
        self.assertEqual(tuple(value_hat.shape), (5, 8))
        self.assertEqual(tuple(support_logits.shape), (5, 8))
        loss, parts = decoder_loss(value_hat, support_logits, value, support)
        loss.backward()
        self.assertIn("mse", parts)

    def test_batches_stack_with_fixed_atoms(self) -> None:
        from src.learned.data import fixed_cell_dataset, iter_batches

        ds = fixed_cell_dataset(8, 4, 2, 4, length=6, seed=1)
        batch = next(iter_batches(ds, 3, shuffle=False))
        self.assertEqual(tuple(batch["Y"].shape), (3, 8, 4))
        self.assertEqual(tuple(batch["keys"].shape), (3, 8, 4))
        self.assertEqual(tuple(batch["probes"].shape), (3, 8, 4))


if __name__ == "__main__":
    unittest.main()
