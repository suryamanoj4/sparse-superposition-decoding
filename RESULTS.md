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

## Full synthetic sweep on the cluster

Job `129023` ran the full preset on `gnode008` (`u22`, `research/medium`) and
completed in `00:29:07` with exit code `0:0`.  It produced 187,000 raw rows and
9,350 summary rows: `d in {16,32,64}`, `C/d in {0.5,1,2,4,8}`,
`s in {1,2,4,8,16,32,64}`, `T in {1,2,4,8,16,32,64}`, both `random` and
`block` supports, 20 trials per cell, `max_atoms=64`.

### Random codes: IHT helps, but the wall is still near `C ~ d`

At `d=64`, exact-recovery rate for matrix-IHT:

| s | T | C/d=1 | C/d=2 | C/d=4 | C/d=8 |
|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 0.80 | 0.40 | 0.15 | 0.15 |
| 1 | 64 | 0.80 | 0.40 | 0.15 | 0.15 |
| 2 | 1 | 0.80 | 0.55 | 0.30 | 0.00 |
| 2 | 64 | 0.95 | 0.75 | 0.35 | 0.00 |
| 4 | 1 | 0.70 | 0.15 | 0.00 | 0.00 |
| 4 | 64 | 1.00 | 0.55 | 0.00 | 0.00 |
| 8 | 64 | 1.00 | 0.00 | 0.00 | 0.00 |
| 16 | 64 | 0.70 | 0.00 | 0.00 | 0.00 |

Key observations:

- More probes help at `C/d=1` and `C/d=2`, but they do **not** move the
  random-code wall to `C ~ Td`.
- IHT is substantially stronger than OMP in the hard cells.  At `d=64, s=4,
  T=64`, OMP is exact at `C/d=1` but drops to 0.00 at `C/d=2`; IHT is 1.00 and
  0.55 respectively.
- For `s >= 8`, random codes are effectively dead beyond `C/d=1` even with
  `T=64`.  This is the opposite of the optimistic `C ~ Td` reading.
- `s=1` is special but still not `d^2`: IHT is 0.80 at `C/d=1`, 0.40 at
  `C/d=2`, and 0.15 beyond.

The wall is consistent with the proposal's risk section, not with a universal
multi-probe capacity theorem.  The honest conclusion is that **generic random
sparse codes plus generic decoders do not reach the bit bound** in this
controlled regime.

### Structured block addressing: the positive side

`block_address` remains exact through the predicted `d^2/s^2` capacity and
fails once the block code is overfilled.  At `d=64`:

| s | `d^2/s^2` | C/d=1 | C/d=2 | C/d=4 | C/d=8 |
|---:|---:|---:|---:|---:|---:|
| 1 | 4096 | 1.00 | 1.00 | 1.00 | 1.00 |
| 2 | 1024 | 1.00 | 1.00 | 1.00 | 1.00 |
| 4 | 256 | 1.00 | 1.00 | 1.00 | 0.75 |
| 8 | 64 | 1.00 | 0.75 | 0.45 | 0.15 |
| 16 | 16 | 0.80 | 0.40 | 0.05 | 0.00 |
| 32 | 4 | 0.10 | 0.00 | 0.00 | 0.00 |

The transition tracks `C = d^2/s^2` (for `s=4`, capacity is `C/d=4`; for
`s=8`, capacity is `C/d=1`; for `s=16`, capacity is `C/d=0.25`), not the
random-code wall at `C ~ d`.

### Decision

The full sweep sharpens the scientific fork:

1. **If the paper is about generic sparse superposition decoding**, the current
   result is a negative one: random codes plus OMP/IHT do not reach `C ~ Td`.
   That can still be a useful controlled study, but it is not the optimistic
   story in the proposal.
2. **If the paper is about structured capacity**, the positive result is the
   `d^2/s^2` block-addressing regime, where atom-level decoding beats slot
   selection by construction.  The learned harness should therefore use a
   structured/block-sparse state first, not random codes.
3. **The missing test** is a learned decoder that shapes the codes or exploits
   the learned distribution.  If an amortized decoder cannot break the random
   wall either, the paper should make the structured-vs-random boundary the
   main result.

The immediate next implementation is the amortized decoder trained on
synthetic superpositions, followed by the learned MQAR harness on the
structured/block-sparse state.  The random-code negative result stays in the
paper as the boundary condition, not as a failure to hide.

## Amortized decoder on random sparse codes

The learned-decoder gate trained `AmortizedDecoder` on random `s=4`, `d=32`,
`T=16` superpositions (`C` sampled from 8 to 128), then evaluated on fixed
cells.  It saw the same probe matrix `Y = S Q` and query `q` as OMP/IHT.

Cluster job `130958` (`gnode008`, `u22`, `research/medium`) completed in
`01:06:35` with three seeds.  At `d=32, s=4, T=16` (256 evaluation samples per
cell, mean ± std over seeds):

| C/d | linear err | IHT err | amortized err | IHT exact | amortized exact |
|---:|---:|---:|---:|---:|---:|
| 0.5 | 0.669 ± 0.006 | 0.080 ± 0.018 | 0.387 ± 0.010 | 0.935 ± 0.025 | 0.664 ± 0.034 |
| 1.0 | 0.963 ± 0.019 | 0.445 ± 0.011 | 0.582 ± 0.009 | 0.436 ± 0.038 | 0.201 ± 0.008 |
| 2.0 | 1.390 ± 0.012 | 0.774 ± 0.008 | 0.763 ± 0.004 | 0.048 ± 0.011 | 0.017 ± 0.016 |
| 4.0 | 1.978 ± 0.031 | 0.932 ± 0.010 | 0.884 ± 0.006 | 0.012 ± 0.004 | 0.000 ± 0.000 |

The learned decoder beats the plain linear readout, but it does **not** beat
IHT except by a negligible margin in relative error at `C/d=2`, where IHT has
the better exact-recovery rate.  It clearly does not break the random-code
wall.  At `C/d=0.5` and `C/d=1` it is substantially worse than IHT.

This is the expected negative result for the generic random-code path: an MLP
trained on the same distribution does not recover the structured sparse
inverse that IHT already exploits.  It supports making the
structured-vs-random boundary the main empirical result, and it argues against
building the learned MQAR harness around random sparse codes.

The next learned harness should use the structured/block-sparse state, where
the decoder can be exact through `C = d^2/s^2`.  The random-code negative
result stays as the boundary condition.

## Learned MQAR: block-addressed vs dense matrix state

The next gate trains a sequence MQAR model end to end.  Pairs are presented as
`[key, value]` tokens, followed by query keys; the model predicts the value
class at each query.  Both state types are matched to 1,024 state entries:
the matrix uses `d_state = 32`; the block model uses `num_blocks = 64` blocks of
size `4`, i.e. `64 * 4 * 4 = 1024` entries.

Cluster job `131029` (`ssd-mqar`, `u22`/`research`/`medium`, `gnode006`)
completed in `00:27:12` with exit code `0:0`.  Results are 3 seeds, 3,000
steps, `batch=64`, `d_model=64`, `num_values=256`, 256 eval samples per cell:

| eval pairs | block accuracy (mean ± std) | matrix accuracy (mean ± std) |
|---:|---:|---:|
| 8 | 1.000 ± 0.000 | 1.000 ± 0.000 |
| 16 | 1.000 ± 0.000 | 1.000 ± 0.000 |
| 32 | 1.000 ± 0.000 | 0.987 ± 0.001 |
| 64 | 1.000 ± 0.000 | 0.843 ± 0.009 |
| 128 | 0.169 ± 0.003 | 0.483 ± 0.003 |

This is the expected capacity signature: the block state is exact through its
structured capacity (`num_blocks = 64`) and collapses at the collision cliff
(`128` pairs), while the dense matrix degrades more gracefully but is already
below the block model at 64 pairs.  The three seeds are tightly clustered, so
the capacity crossing is not a seed artifact.

## Distinct key patterns and block demixing

The first learned MQAR used one key pattern per block, so all `keys_per_block=4` keys in a block addressed the same slot. Adding `--distinct-key-patterns` gives each key its own pattern inside the block. The block state is then `S_b = V_b K_b^T`, and the demix readout recovers `V_b = S_b pinv(K_b^T)`, selecting the queried key's within-block column.

Local single-seed run (`num_blocks=64, block_size=4, keys_per_block=4`, 3000 steps):

| pairs | linear slot readout | block demix |
|---:|---:|---:|
| 64 | 1.000 | 1.000 |
| 128 | 0.406 | 1.000 |
| 192 | 0.205 | 1.000 |
| 256 | 0.117 | 1.000 |

Demix recovers exactly through `num_blocks * block_size = 256` pairs, while the linear slot readout collapses after `num_blocks = 64`. This is the direct atom-vs-slot demonstration. Cluster job `scripts/run_mqar_distinct.sbatch` runs 3 seeds.

## Distinct-pattern MQAR on the cluster (job 131586)

Job `131586` (`ssd-mqar-distinct`) completed in `00:11:17` on `gnode002`
(`u22`, `research/medium`), three seeds.  The block memory had
`num_blocks=64`, `block_size=4`, `keys_per_block=4`, so the structured
capacity is `64 * 4 = 256` pairs.

| pairs | linear readout | demix readout |
|---:|---:|---:|
| 8 | 1.000 | 1.000 |
| 16 | 1.000 | 1.000 |
| 32 | 1.000 | 1.000 |
| 64 | 1.000 | 1.000 |
| 128 | 0.407 ± 0.002 | 1.000 |
| 192 | 0.204 ± 0.009 | 1.000 |
| 256 | 0.109 ± 0.004 | 1.000 |

This is the clean positive result: slot-level linear readout collapses once
the number of pairs exceeds the number of blocks, while exact block demixing
recovers all keys through the full structured capacity.  The three seeds agree
to within 0.01 at every cell.

## Full MQAR suite on the cluster (job 131603)

Job `131603` (`ssd-suite`) completed all 24 runs (8 configs × 3 seeds) in
28.3 minutes.  All configs use 1024 state entries (except the `bs8` variant,
which has 16 blocks × 8 keys = 128 total keys).  Mean accuracy by number of
pairs:

| config | 8 | 16 | 32 | 64 | 128 | 192 | 256 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `matrix_additive` | 1.000 | 1.000 | 0.985 | 0.837 | 0.478 | 0.305 | 0.206 |
| `matrix_delta` | 0.999 | 0.988 | 0.861 | 0.517 | 0.254 | 0.175 | 0.127 |
| `matrix_gated` | 1.000 | 1.000 | 0.985 | 0.832 | 0.474 | 0.296 | 0.204 |
| `matrix_sparse` | 0.999 | 0.994 | 0.934 | 0.676 | 0.333 | 0.206 | 0.145 |
| `slot_attention` | 0.120 | 0.065 | 0.034 | 0.013 | 0.007 | 0.007 | 0.006 |
| `block_plain` linear | 1.000 | 1.000 | 1.000 | 1.000 | 0.169 | 0.037 | 0.020 |
| `block_distinct` linear | 1.000 | 1.000 | 1.000 | 1.000 | 0.407 | 0.204 | 0.109 |
| `block_distinct` demix | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| `block_distinct` trigger | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| `block_distinct_bs8` linear | 1.000 | 1.000 | 0.877 | 0.651 | 0.342 | — | — |
| `block_distinct_bs8` demix | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | — | — |
| `block_distinct_bs8` trigger | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | — | — |

Trigger rate for `block_distinct`: 0 at 8/16/32/64, 0.855 at 128, 0.988 at
192, 1.000 at 256.  For `block_distinct_bs8`: 0 at 8/16, 0.838 at 32, 0.996
at 64, 1.000 at 128.

Key observations:

- Distinct-pattern block demixing is exact through the structured capacity of
  256 pairs, while the slot-level linear readout collapses after 64 pairs.
- The trigger matches demix accuracy exactly.  It costs nothing before block
  collisions and approaches always-demix at full load, so it is an
  adaptive-compute mechanism rather than a worst-case saving.
- `block_plain` (one shared pattern per block) collapses at 128 pairs as
  expected.
- Among dense matrix variants, additive is best; delta-rule is worse at this
  budget, gated matches additive, and sparse top-k key/value heads hurt.
- `slot_attention` is near chance.  The current implementation attends over
  unbound slot values and is not a valid attention baseline; it should be
  fixed or reported as a failed probe, not used as the paper's slot-attention
  comparison.
- The `bs8` geometry (16 blocks × 8 keys) shows the same structured result
  with only 128 keys: linear readout collapses after ~16 pairs, demix stays
  exact through 128.

## Extended MQAR suite on the cluster (job 131792)

The extended suite reran all original configs and added three: a **fixed
key-bound slot-attention baseline** at `L=32`, `L=64`, and `L=128`, plus a
keys-per-block ablation (`num_blocks=64`, `block_size=4`, `keys_per_block=2`).
It completed in **1915.0 s (~31.9 min)**, 33/33 runs ok, 3 seeds per config.

| config / readout | 8 | 16 | 32 | 64 | 128 | 192 | 256 |
|---|---:|---:|---:|---:|---:|---:|---:|
| matrix additive | 1.000 | 1.000 | 0.985 | 0.837 | 0.478 | 0.305 | 0.206 |
| matrix delta | 0.999 | 0.988 | 0.861 | 0.517 | 0.254 | 0.175 | 0.127 |
| matrix gated | 1.000 | 1.000 | 0.985 | 0.832 | 0.474 | 0.296 | 0.204 |
| matrix sparse | 0.999 | 0.994 | 0.934 | 0.676 | 0.333 | 0.206 | 0.145 |
| slot attention (L32) | 1.000 | 1.000 | 1.000 | 0.322 | 0.072 | 0.036 | 0.023 |
| slot attention L64 | 0.9998 | 0.9997 | 0.9993 | 0.9981 | 0.056 | 0.024 | 0.014 |
| slot attention L128 | 0.895 | 0.773 | 0.576 | 0.314 | 0.124 | 0.008 | 0.007 |
| block plain | 1.000 | 1.000 | 1.000 | 1.000 | 0.169 | 0.037 | 0.020 |
| block distinct linear | 1.000 | 1.000 | 1.000 | 1.000 | 0.407 | 0.204 | 0.109 |
| block distinct demix | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| block distinct trigger | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| block distinct bs8 linear | 1.000 | 1.000 | 0.877 | 0.651 | 0.342 | — | — |
| block distinct bs8 demix | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | — | — |
| block distinct bs8 trigger | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | — | — |
| block distinct kpb2 linear | 1.000 | 1.000 | 1.000 | 1.000 | 0.436 | — | — |
| block distinct kpb2 demix | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | — | — |
| block distinct kpb2 trigger | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | — | — |

Trigger rates:

- `block_distinct`: 0 through 64 pairs; 0.855 at 128, 0.988 at 192, 1.000 at 256.
- `block_distinct_bs8`: 0 at 8/16; 0.838 at 32, 0.996 at 64, 1.000 at 128.
- `block_distinct_kpb2`: 0 through 64 pairs; 1.000 at 128.

Observations:

- The fixed slot-attention baseline is now valid: L32 is exact through its
  32-slot capacity and collapses at 64; L64 is exact through 64 and collapses
  at 128. L128 does not reach its nominal capacity — accuracy falls to 0.576
  already at 32 pairs, so adding slots with shorter key dimensions is not free.
- Block distinct demix remains exact through all 256 pairs; slot-level linear
  readout degrades once blocks collide.
- The `kpb2` ablation moves the capacity boundary as predicted: 128 keys total,
  linear exact through 64 then 0.436 at 128, demix exact through 128.
- Triggered demix matches demix accuracy at every point; triggers are zero
  before collisions and reach 1.0 at full block capacity.
- Matrix update rules replicate: additive best, gated essentially tied, delta
  worse at the same step budget, sparse top-k heads hurt.
