"""Learned MQAR task and two recurrent memories.

The task is the standard multi-query associative recall format:

    key1 value1 key2 value2 ... keyP valueP SEP query1 ... queryQ

At each query the model must output the value that was paired with that key.
The two memories have the same number of state entries:

* ``matrix``: a dense ``d_state x d_state`` linear-attention state.
* ``block``: ``num_blocks`` disjoint ``block_size x block_size`` blocks, with
  fixed random unit key patterns.  A key selects one block; a value is written
  into that block.  This is the structured code whose capacity is
  ``num_blocks = d_state^2 / block_size^2``.

The point is not to beat a Transformer.  It is to test, in a trained sequence
model, whether structured atom-level addressing preserves recall beyond the
dense-state capacity ``d_state``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn


ROLE_KEY = 0
ROLE_VALUE = 1
ROLE_QUERY = 2
ROLE_SEP = 3


def _sparsify(x: torch.Tensor, k: int) -> torch.Tensor:
    """Keep the top-k coordinates (non-differentiable support, straight values)."""
    if k <= 0 or k >= x.shape[-1]:
        return x
    idx = x.abs().topk(k, dim=-1).indices
    mask = torch.zeros_like(x).scatter_(-1, idx, 1.0)
    return x * mask


@dataclass(frozen=True)
class MQARConfig:
    num_blocks: int = 64
    block_size: int = 4
    keys_per_block: int = 4
    num_values: int = 256
    d_model: int = 64
    d_state: int = 32
    max_pairs: int = 32
    num_queries: int = 16
    seed: int = 0
    distinct_key_patterns: bool = False
    update_rule: str = "additive"
    sparse_k: int = 0
    sparse_v: int = 0

    def __post_init__(self) -> None:
        if self.update_rule not in {"additive", "delta", "gated"}:
            raise ValueError(f"unknown update_rule: {self.update_rule}")

    @property
    def num_keys(self) -> int:
        return self.num_blocks * self.keys_per_block

    @property
    def num_blocks_total(self) -> int:
        return self.num_blocks


def _sample_keys(
    rng: np.random.Generator,
    num_pairs: int,
    config: MQARConfig,
) -> np.ndarray:
    """Sample unique key ids, preferring one key per block when possible."""

    keys: list[int] = []
    used: set[int] = set()
    # First pass: distinct blocks, one key each.  This is the structured regime.
    blocks = rng.permutation(config.num_blocks)
    for block in blocks[: min(num_pairs, config.num_blocks)]:
        offset = int(rng.integers(config.keys_per_block))
        key = int(block) * config.keys_per_block + offset
        keys.append(key)
        used.add(key)

    # Second pass: fill extra pairs with blocks that repeat, avoiding duplicate
    # key ids until the vocabulary is exhausted.
    while len(keys) < num_pairs:
        block = int(rng.integers(config.num_blocks))
        offset = int(rng.integers(config.keys_per_block))
        key = block * config.keys_per_block + offset
        if key in used:
            if len(used) >= config.num_keys:
                # Degenerate case: allow duplicate keys only if the caller asked
                # for more pairs than the key vocabulary.
                key = int(rng.integers(config.num_keys))
            else:
                continue
        keys.append(key)
        used.add(key)
    return np.asarray(keys, dtype=np.int64)


def make_batch(
    config: MQARConfig,
    batch_size: int,
    num_pairs: int,
    *,
    num_queries: int | None = None,
    seed: int = 0,
    device: torch.device | str = "cpu",
) -> dict[str, torch.Tensor]:
    """Generate one MQAR batch.

    Returns ``tokens`` (B, L), ``roles`` (B, L), ``block_ids`` (B, L) and
    ``targets`` (B, L) with -100 outside query positions.
    """

    if num_pairs < 1:
        raise ValueError("num_pairs must be positive")
    num_queries = min(num_queries or config.num_queries, num_pairs)
    rng = np.random.default_rng(seed)

    seqs: list[list[int]] = []
    roles: list[list[int]] = []
    blocks: list[list[int]] = []
    targets: list[list[int]] = []

    for _ in range(batch_size):
        keys = _sample_keys(rng, num_pairs, config)
        values = rng.integers(0, config.num_values, size=num_pairs)
        query_positions = rng.choice(num_pairs, size=num_queries, replace=False)

        seq: list[int] = []
        role: list[int] = []
        block: list[int] = []
        target: list[int] = []
        for key, value in zip(keys, values):
            seq.extend([int(key), int(value)])
            role.extend([ROLE_KEY, ROLE_VALUE])
            block.extend([int(key) // config.keys_per_block, -1])
            target.extend([-100, -100])
        seq.append(0)
        role.append(ROLE_SEP)
        block.append(-1)
        target.append(-100)
        for qi in query_positions:
            key = int(keys[qi])
            seq.append(key)
            role.append(ROLE_QUERY)
            block.append(key // config.keys_per_block)
            target.append(int(values[qi]))

        seqs.append(seq)
        roles.append(role)
        blocks.append(block)
        targets.append(target)

    max_len = max(len(s) for s in seqs)
    pad = max_len - len(seqs[0])
    # All sequences in a batch have the same length by construction, but keep
    # the padding path explicit for future variable-length batches.
    if pad:
        for i in range(batch_size):
            extra = max_len - len(seqs[i])
            seqs[i].extend([0] * extra)
            roles[i].extend([ROLE_SEP] * extra)
            blocks[i].extend([-1] * extra)
            targets[i].extend([-100] * extra)

    return {
        "tokens": torch.tensor(seqs, dtype=torch.long, device=device),
        "roles": torch.tensor(roles, dtype=torch.long, device=device),
        "block_ids": torch.tensor(blocks, dtype=torch.long, device=device),
        "targets": torch.tensor(targets, dtype=torch.long, device=device),
    }


class _BaseMQAR(nn.Module):
    def __init__(self, config: MQARConfig, state_dim: int) -> None:
        super().__init__()
        self.config = config
        self.state_dim = state_dim
        self.key_emb = nn.Embedding(config.num_keys, config.d_model)
        self.value_emb = nn.Embedding(config.num_values, config.d_model)
        self.role_emb = nn.Embedding(4, config.d_model)
        self.sep_emb = nn.Parameter(torch.randn(config.d_model) * 0.02)
        self.value_proj = nn.Linear(config.d_model, state_dim, bias=False)
        self.out = nn.Linear(state_dim, config.num_values, bias=False)

    def _embed(self, tokens: torch.Tensor, roles: torch.Tensor) -> torch.Tensor:
        # Key and value vocabularies are separate; mask each embedding lookup so
        # a key id never indexes the value table (and vice versa).
        is_value = roles == ROLE_VALUE
        key_tokens = torch.where(is_value, torch.zeros_like(tokens), tokens)
        val_tokens = torch.where(is_value, tokens, torch.zeros_like(tokens))
        key_x = self.key_emb(key_tokens) + self.role_emb(roles)
        val_x = self.value_emb(val_tokens) + self.role_emb(roles)
        x = torch.where(is_value.unsqueeze(-1), val_x, key_x)
        sep = self.sep_emb.expand_as(x)
        return torch.where((roles == ROLE_SEP).unsqueeze(-1), sep, x)

    def forward(self, tokens: torch.Tensor, roles: torch.Tensor, block_ids: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError


class MatrixMQAR(_BaseMQAR):
    """Dense linear-attention state ``S = sum v k^T``."""

    def __init__(self, config: MQARConfig) -> None:
        super().__init__(config, config.d_state)
        self.key_proj = nn.Linear(config.d_model, config.d_state, bias=False)
        self.query_proj = nn.Linear(config.d_model, config.d_state, bias=False)
        if config.update_rule == "gated":
            self.gate_proj = nn.Linear(config.d_model, config.d_state, bias=False)

    def forward(self, tokens: torch.Tensor, roles: torch.Tensor, block_ids: torch.Tensor) -> torch.Tensor:
        x = self._embed(tokens, roles)
        batch, length, _ = x.shape
        d = self.config.d_state
        state = x.new_zeros(batch, d, d)
        pending_key = x.new_zeros(batch, d)
        logits = x.new_zeros(batch, length, self.config.num_values)

        for t in range(length):
            role = roles[:, t]
            key_vec = self.key_proj(x[:, t])
            val_vec = self.value_proj(x[:, t])
            query_vec = self.query_proj(x[:, t])
            if self.config.sparse_k:
                key_vec = torch.nn.functional.normalize(_sparsify(key_vec, self.config.sparse_k), dim=-1)
            if self.config.sparse_v:
                val_vec = torch.nn.functional.normalize(_sparsify(val_vec, self.config.sparse_v), dim=-1)
            if self.config.update_rule == "delta":
                key_vec = torch.nn.functional.normalize(key_vec, dim=-1)

            is_key = (role == ROLE_KEY).unsqueeze(-1)
            is_value = (role == ROLE_VALUE).unsqueeze(-1)
            is_sep = (role == ROLE_SEP).unsqueeze(-1)

            pending_key = torch.where(is_key, key_vec, pending_key)
            if self.config.update_rule == "delta":
                predicted = torch.einsum("bij,bj->bi", state, pending_key)
                residual = val_vec - predicted
                update = residual.unsqueeze(2) * pending_key.unsqueeze(1)
            else:
                update = val_vec.unsqueeze(2) * pending_key.unsqueeze(1)

            if self.config.update_rule == "gated":
                gate = torch.sigmoid(self.gate_proj(x[:, t])).unsqueeze(-1)
                decayed = state * gate
                state = torch.where(is_value.unsqueeze(-1), decayed + update, state)
            else:
                state = state + update * is_value.unsqueeze(-1)

            readout = torch.einsum("bij,bj->bi", state, query_vec)
            logits[:, t] = self.out(readout)

            pending_key = torch.where(is_sep, torch.zeros_like(pending_key), pending_key)

        return logits


class BlockMQAR(_BaseMQAR):
    """Block-addressed state with fixed random key patterns.

    With ``distinct_key_patterns`` each key in a block gets its own fixed
    pattern, so a block can hold ``keys_per_block`` superposed atoms.  The
    demix readout applies the per-block pseudo-inverse of the key matrix to
    recover the value columns; the standard slot readout instead projects onto
    a single pattern.
    """

    def __init__(self, config: MQARConfig) -> None:
        super().__init__(config, config.block_size)
        if config.distinct_key_patterns:
            patterns = torch.randn(config.num_keys, config.block_size)
        else:
            patterns = torch.randn(config.num_blocks, config.block_size)
        patterns = patterns / patterns.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        self.register_buffer("key_patterns", patterns)
        if config.distinct_key_patterns:
            # K: (num_blocks, block_size, keys_per_block), columns are patterns.
            key_matrix = patterns.view(
                config.num_blocks, config.keys_per_block, config.block_size
            ).transpose(1, 2)
            # S_b = V_b K_b^T; pinv(K_b^T) recovers V_b = S_b pinv(K_b^T)
            # when keys_per_block <= block_size.
            demix = torch.linalg.pinv(key_matrix.transpose(1, 2))
            self.register_buffer("demix", demix)

    def forward(
        self,
        tokens: torch.Tensor,
        roles: torch.Tensor,
        block_ids: torch.Tensor,
        use_demix: bool | str | None = None,
        return_stats: bool = False,
    ):
        x = self._embed(tokens, roles)
        batch, length, _ = x.shape
        s = self.config.block_size
        n = self.config.num_blocks
        kpb = self.config.keys_per_block
        if use_demix is None:
            mode = "demix" if self.config.distinct_key_patterns else "linear"
        elif isinstance(use_demix, bool):
            mode = "demix" if use_demix else "linear"
        else:
            mode = str(use_demix)
        if mode not in {"linear", "demix", "trigger"}:
            raise ValueError(f"unknown readout mode: {mode}")
        if mode in {"demix", "trigger"} and not self.config.distinct_key_patterns:
            raise ValueError("demix readout requires distinct_key_patterns=True")

        state = x.new_zeros(batch, n, s, s)
        counts = x.new_zeros(batch, n)
        pending_block = torch.zeros(batch, dtype=torch.long, device=x.device)
        pending_pattern = x.new_zeros(batch, s)
        logits = x.new_zeros(batch, length, self.config.num_values)
        arange = torch.arange(batch, device=x.device)
        trigger_hits = 0.0
        query_count = 0.0

        for t in range(length):
            role = roles[:, t]
            block = block_ids[:, t].clamp_min(0)
            if self.config.distinct_key_patterns:
                key_idx = tokens[:, t].clamp(0, self.config.num_keys - 1)
                pattern = self.key_patterns[key_idx]
            else:
                pattern = self.key_patterns[block]
            val_vec = self.value_proj(x[:, t])

            is_key = role == ROLE_KEY
            is_value = role == ROLE_VALUE
            is_query = role == ROLE_QUERY
            is_sep = role == ROLE_SEP

            pending_block = torch.where(is_key, block, pending_block)
            pending_pattern = torch.where(is_key.unsqueeze(-1), pattern, pending_pattern)

            update = val_vec.unsqueeze(2) * pending_pattern.unsqueeze(1)
            update = update * is_value.unsqueeze(-1).unsqueeze(-1)
            state[arange, pending_block] = state[arange, pending_block] + update
            counts[arange, pending_block] = counts[arange, pending_block] + is_value.to(x.dtype)

            selected = state[arange, block]
            slot_readout = torch.einsum("bij,bj->bi", selected, pattern)
            if mode in {"demix", "trigger"}:
                values = torch.bmm(selected, self.demix[block])
                offset = (tokens[:, t] % kpb).clamp(0, kpb - 1)
                demix_readout = values[arange, :, offset]
            if mode == "demix":
                readout = demix_readout
            elif mode == "trigger":
                collision = counts[arange, block] > 1
                readout = torch.where(collision.unsqueeze(-1), demix_readout, slot_readout)
                trigger_hits += float((collision & is_query).sum())
                query_count += float(is_query.sum())
            else:
                readout = slot_readout
            logits[:, t] = self.out(readout)

            pending_pattern = torch.where(is_sep.unsqueeze(-1), torch.zeros_like(pending_pattern), pending_pattern)

        if return_stats:
            rate = trigger_hits / max(query_count, 1.0)
            return logits, {"trigger_rate": rate}
        return logits


class SlotMQAR(_BaseMQAR):
    """Attention over slots with fixed per-key patterns (key-bound baseline)."""

    def __init__(self, config: MQARConfig) -> None:
        key_dim = max(1, config.block_size // 2)
        val_dim = max(1, config.block_size - key_dim)
        super().__init__(config, val_dim)
        self.key_dim = key_dim
        self.val_dim = val_dim
        patterns = torch.randn(config.num_keys, key_dim)
        patterns = patterns / patterns.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        self.register_buffer("slot_key_patterns", patterns)
        self.scale = nn.Parameter(torch.tensor(10.0))

    def forward(
        self,
        tokens: torch.Tensor,
        roles: torch.Tensor,
        block_ids: torch.Tensor,
    ) -> torch.Tensor:
        x = self._embed(tokens, roles)
        batch, length, _ = x.shape
        n = self.config.num_blocks
        kd = self.key_dim
        vd = self.val_dim
        state_keys = x.new_zeros(batch, n, kd)
        state_vals = x.new_zeros(batch, n, vd)
        pending_block = torch.zeros(batch, dtype=torch.long, device=x.device)
        pending_pattern = x.new_zeros(batch, kd)
        logits = x.new_zeros(batch, length, self.config.num_values)

        for t in range(length):
            role = roles[:, t]
            block = block_ids[:, t].clamp_min(0)
            key_idx = tokens[:, t].clamp(0, self.config.num_keys - 1)
            key_pattern = self.slot_key_patterns[key_idx]
            val_vec = self.value_proj(x[:, t])

            is_key = role == ROLE_KEY
            is_value = role == ROLE_VALUE

            pending_block = torch.where(is_key, block, pending_block)
            pending_pattern = torch.where(is_key.unsqueeze(-1), key_pattern, pending_pattern)

            active = is_value.float().unsqueeze(-1) * torch.nn.functional.one_hot(
                pending_block, num_classes=n
            ).float()
            state_keys = state_keys + active.unsqueeze(-1) * pending_pattern.unsqueeze(1)
            state_vals = state_vals + active.unsqueeze(-1) * val_vec.unsqueeze(1)

            query_pattern = self.slot_key_patterns[key_idx]
            scores = torch.einsum("bkd,bd->bk", state_keys, query_pattern) * self.scale
            attn = torch.softmax(scores, dim=-1)
            readout = torch.einsum("bk,bkv->bv", attn, state_vals)
            logits[:, t] = self.out(readout)

        return logits


def build_model(kind: str, config: MQARConfig) -> nn.Module:
    if kind == "matrix":
        return MatrixMQAR(config)
    if kind == "block":
        return BlockMQAR(config)
    if kind == "slot":
        return SlotMQAR(config)
    raise ValueError(f"unknown memory kind: {kind}")


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
