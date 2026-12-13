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

## Follow-up: IHT and block-address

After the first sweep, two decoders were added:

- **matrix-IHT**, a column-sparse iterative hard-thresholding decoder;
- **block-address**, the structured readout that selects a value block instead of
  demixing the whole state.

### IHT

IHT improves the random-code cells but does not remove the wall. At `d=32`:

| s | C/d | T | matrix-OMP | matrix-IHT |
|---:|---:|---:|---:|---:|
| 2 | 2 | 32 | 0.850 | 0.232 |
| 4 | 2 | 32 | 0.871 | 0.821 |
| 4 | 4 | 32 | 1.048 | 0.979 |

The `s=2, C/d=2` cell is the first evidence that a stronger decoder can recover
some of the multi-probe gain. The `s=4` cells remain hard, which suggests either
a decoder limitation or a genuine random-code capacity limit.

### Block-address

The structured block-address readout is exact through the predicted
`C = d²/s²` capacity and fails when the block code runs out of unique
key/value-block pairs. At `d=32`:

| s | d²/s² | C/d at capacity | block-address exact |
|---:|---:|---:|---:|
| 1 | 1024 | 32 | 1.00 through C/d=4 |
| 2 | 256 | 8 | 1.00 through C/d=4 |
| 4 | 64 | 2 | 1.00 at C/d=1,2; 0.60 at C/d=4 |
| 8 | 16 | 0.5 | 1.00 at C/d=0.5; 0.60 at C/d=1 |

This is the positive side of the story: structured addressing reaches `d²/s²`,
while random sparse codes with a generic decoder do not. The paper should make
this regime boundary explicit instead of claiming `C ~ Td` for all codes.

## Follow-up: static MQAR-style many-query recall

`experiments/mqar_phase.py` adds the readout-level MQAR benchmark: `P` queried
key-value pairs plus `D` unqueried distractor pairs are written into one state,
and every query is decoded independently.  It is not the learned sequence
harness yet, but it tests the interaction that matters for the paper:
many queries, distractors, and within-state interference.

Quick sweep, `d=32`, 4 queried pairs, 5 seeds, query budget 4:

| decoder | D=0, T=1 | D=0, T=16 | D=32, T=1 | D=32, T=16 |
|---|---:|---:|---:|---:|
| linear | 0.233 | 0.233 | 1.072 | 1.072 |
| matrix-OMP | 0.223 | 0.000 | 0.987 | 0.669 |
| matrix-IHT | 0.149 | 0.000 | 0.696 | 0.547 |

At `P=16, D=8`, `s=4`: linear error 0.816, matrix-OMP 0.387 (exact 0.75),
matrix-IHT 0.205 (exact 0.95) at `T=16`.  The qualitative pattern is the same
as the single-query phase diagram: one probe is interference-limited, extra
probes plus a sparse decoder help substantially, and IHT is stronger than OMP
in the harder cells.  The wall reappears when total atoms exceed roughly `d`
(`C/d > 1`), especially with many distractors.

The next step is the learned sequence harness, where the state is built
causally and the decoder is trained with the code, not only evaluated on
random atoms.
