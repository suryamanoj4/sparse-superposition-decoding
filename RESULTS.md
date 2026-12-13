# Initial synthetic results

These are the first runs of the synthetic phase diagram. They are small-scale
(5 seeds per cell, `d in {16, 32}`) and are meant to locate the next experiment,
not to support a paper claim.

## Commands

```bash
python experiments/synthetic_phase.py --preset quick --out results/quick
python experiments/synthetic_phase.py --preset quick --modes block --out results/quick_block
```

## What the runs show

### 1. The one-probe wall is real

For random sparse codes, the linear readout `S q` degrades steadily as `C/d`
grows. At `C ~ d`, relative error is already around `0.8–1.0`; beyond `d` it is
above `1.0`. This is the expected superposition-interference wall.

### 2. Multi-probe helps the error, but not the capacity, for random codes

Matrix-OMP with `T` probes improves the error substantially in the sparse-value
cells. For example, at `d=32`, `s=4`, `C/d=1`:

| T | linear | matrix-OMP |
|---:|---:|---:|
| 1 | 1.014 | 0.964 |
| 8 | 1.014 | 0.847 |
| 16 | 1.014 | 0.623 |
| 32 | 1.014 | 0.003 |

At `T=d` and `C <= d`, the decoder is essentially exact. But at `C/d = 2` and
`4`, even `T=d` does not recover the target (`~0.87` and `~1.05` at `s=4`).
The observed capacity of this decoder is therefore `C ~ d`, not `C ~ Td`.

This is the central open question in the proposal, and the first experiment
does **not** resolve it in favor of the optimistic T2 bound. The result is
consistent with the risk noted in Section 9: random sparse factorization may be
hard, and matrix-OMP may not be the decoder that reaches the bit bound.

### 3. Structured one-hot codes work only in the addressing regime

For `block` supports with `s=1`, recovery is exact for `C <= d` and fails once
keys repeat (`C > d`). At `d=32`, `s=1`:

| C/d | linear error | matrix-OMP T=32 |
|---:|---:|---:|
| 1 | 0.000 | 0.000 |
| 2 | 1.000 | 1.000 |
| 4 | 1.732 | 1.732 |

This is expected: the query is a key, so atoms that share a key are
indistinguishable even with more probes. The structured `d^2` regime requires a
block-address query, not a key query; that task is not implemented yet.

## Interpretation

The initial code supports the first half of the story:

- one probe is capacity-limited around `d`;
- extra probes can reduce error at fixed `C`;
- but the simple known-key matrix-OMP decoder does not break the `C ~ d` wall
  for random sparse codes.

The next decoder to test is one that explicitly exploits value sparsity beyond
greedy selection, for example:

- iterative hard thresholding / CoSaMP-style sparse recovery;
- a joint support-and-value decoder for the target atom;
- a block-address task where `C = d^2/s^2` is the relevant capacity;
- a learned amortized decoder trained on the same synthetic distribution.

If none of these breaks `C ~ d` for random codes, the paper should report the
gap between structured/addressable capacity and random sparse capacity as the
main result, rather than claim `C ~ Td` for random codes.

## Caveats

- 5 seeds per cell; no confidence intervals yet.
- Matrix-OMP is given the true candidate key set (oracle-key upper bound).
- The greedy path is capped at `max(8, 2T)` atoms by default.
- The `block` mode is a first approximation; it does not implement the full
  `d^2/s^2` block decoder.
- No MQAR training yet.
