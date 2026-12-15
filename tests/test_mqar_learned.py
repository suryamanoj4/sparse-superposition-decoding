"""Tests for the learned MQAR task and memories (skipped without torch)."""

from __future__ import annotations

import unittest

try:
    import torch
except ModuleNotFoundError:  # pragma: no cover
    torch = None


@unittest.skipUnless(torch is not None, "torch is not installed")
class MQARLearnedTest(unittest.TestCase):
    def _config(self):
        from src.learned.mqar import MQARConfig

        return MQARConfig(
            num_blocks=4,
            block_size=4,
            keys_per_block=4,
            num_values=16,
            d_model=16,
            d_state=8,
            max_pairs=6,
            num_queries=3,
        )

    def test_batch_shapes_and_targets(self) -> None:
        from src.learned.mqar import make_batch

        cfg = self._config()
        batch = make_batch(cfg, 4, 5, seed=0)
        self.assertEqual(batch["tokens"].shape, batch["targets"].shape)
        self.assertEqual(batch["tokens"].shape[0], 4)
        self.assertEqual(int(batch["targets"].ne(-100).sum()), 4 * 3)
        # Every query position has a valid block id.
        query = batch["roles"] == 2
        self.assertTrue(bool((batch["block_ids"][query] >= 0).all()))

    def test_models_forward_and_backward(self) -> None:
        from src.learned.mqar import build_model, make_batch

        cfg = self._config()
        batch = make_batch(cfg, 2, 4, seed=1)
        for kind in ("matrix", "block"):
            model = build_model(kind, cfg)
            logits = model(batch["tokens"], batch["roles"], batch["block_ids"])
            self.assertEqual(logits.shape, (2, batch["tokens"].shape[1], cfg.num_values))
            mask = batch["targets"].ne(-100)
            loss = torch.nn.functional.cross_entropy(logits[mask], batch["targets"][mask])
            loss.backward()
            self.assertTrue(torch.isfinite(loss))

    def test_block_state_size_matches_matrix(self) -> None:
        from src.learned.mqar import build_model

        cfg = self._config()
        matrix = build_model("matrix", cfg)
        block = build_model("block", cfg)
        self.assertEqual(cfg.d_state ** 2, cfg.num_blocks * cfg.block_size ** 2)
        self.assertGreater(sum(p.numel() for p in matrix.parameters()), 0)
        self.assertGreater(sum(p.numel() for p in block.parameters()), 0)

    def test_distinct_patterns_demix_is_exact_in_structured_regime(self) -> None:
        from dataclasses import replace

        from src.learned.mqar import build_model, make_batch

        cfg = replace(self._config(), distinct_key_patterns=True)
        model = build_model("block", cfg)
        batch = make_batch(cfg, 2, 4, seed=2)
        logits = model(batch["tokens"], batch["roles"], batch["block_ids"], use_demix=True)
        self.assertEqual(logits.shape, (2, batch["tokens"].shape[1], cfg.num_values))

        # S_b = V_b K_b^T  =>  S_b @ pinv(K_b^T) = V_b for full-rank K_b.
        patterns = model.key_patterns.view(
            cfg.num_blocks, cfg.keys_per_block, cfg.block_size
        )
        key_matrix = patterns.transpose(1, 2)  # (blocks, block_size, keys_per_block)
        values = torch.randn(
            cfg.num_blocks, cfg.block_size, cfg.keys_per_block
        )
        state = values @ key_matrix.transpose(1, 2)
        recovered = state @ model.demix
        self.assertTrue(torch.allclose(recovered, values, atol=1e-4))


if __name__ == "__main__":
    unittest.main()
