# Sparse Superposition Decoding for Recurrent Memory

Code for the controlled empirical/theoretical study in `proposal.md`.

The first gate is the **synthetic phase diagram**: sample sparse key/value atoms,
form the matrix state `S = Σ v_i k_iᵀ`, and measure whether multi-probe sparse
decoding recovers a target value better than the standard one-probe readout.

## Scope of this first implementation

Implemented now:

- synthetic sparse atoms (`random` supports and disjoint `block` supports);
- matrix state construction and orthonormal probe design;
- decoders:
  - linear one-probe readout `S q`;
  - soft thresholding;
  - top-`s` truncation;
  - matrix-OMP with a known candidate key set;
  - column-sparse iterative hard thresholding (IHT);
  - block-address readout for the structured `d²/s²` regime;
  - oracle support and oracle value baselines;
- phase-diagram sweep over `d`, `C/d`, `s`, `T`, and support mode;
- static many-query MQAR-style benchmark with queried pairs plus unqueried
  distractors (readout-level, no sequence training);
- amortized decoder training on synthetic superpositions
  (`src/learned/`, `experiments/train_amortized.py`);
- CSV summaries and plots.

Not implemented yet:

- the learned MQAR sequence/training harness;
- learned sparse code heads;
- block-sparse state;
- trigger calibration;
- learned baselines (attention over slots, HOLA/DMC/SeKV, full KV).

Those come after the synthetic phase diagram and the amortized-decoder gate.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run

Smoke test:

```bash
python experiments/synthetic_phase.py --preset smoke --out results/smoke
```

Quick initial sweep:

```bash
python experiments/synthetic_phase.py --preset quick --out results/quick
```

Full sweep:

```bash
python experiments/synthetic_phase.py --preset full --out results/full
```

Static MQAR-style recall sweep:

```bash
python experiments/mqar_phase.py --preset quick --out results/mqar_quick
```

Amortized decoder (needs the optional PyTorch stack):

```bash
pip install -r requirements-torch.txt
python experiments/train_amortized.py \
  --d 32 --sparsity 4 --probes 16 \
  --min-atoms 8 --max-atoms 64 --steps 3000 \
  --out results/amortized_d32_s4_T16
```

Tests:

```bash
python -m unittest discover -s tests
```

Cluster run (IIIT Slurm, `u22` partition; the sweep is NumPy-only):

```bash
sbatch scripts/run_synthetic.sbatch
```

Cluster run for the learned amortized decoder (installs CPU PyTorch into the
project-local `.pyuser` on first use):

```bash
sbatch scripts/run_amortized.sbatch
```

The script uses the compute node's Python 3.10, installs missing dependencies
into a project-local `PYTHONUSERBASE=.pyuser`, and runs the full phase sweep
into `results/cluster_full`.  It uses `--account=research --qos=medium`, the
only combination that started immediately for this user.  See the top of the
script for the settings.

## Outputs

Each run writes:

```text
results/<name>/
  raw.csv          # one row per trial / decoder
  summary.csv      # mean/std by cell and decoder
  run_config.json  # exact sweep configuration
  figures/
    phase_error_d*_s*.png
    phase_recall_heatmap_*.png
    probe_gain_*.png
```

The key numbers are in `summary.csv`:

- `rel_err_mean` — relative value error;
- `cosine_mean` — cosine to the true value;
- `exact_rate` — fraction with cosine > 0.9;
- `support_f1_mean` — value-support recovery.

## Code map

```text
src/codes.py        sparse atom sampling
src/states.py       state construction and probes
src/decoders.py     linear, threshold, top-k, matrix-OMP, IHT, block-address
src/metrics.py      recovery metrics
src/tasks/synthetic.py  one trial + decoder dispatch
src/tasks/mqar.py   static many-query recall with distractors
src/learned/data.py  on-the-fly superposition dataset
src/learned/decoder.py  amortized decoder + losses
experiments/synthetic_phase.py  phase sweep CLI
experiments/mqar_phase.py  MQAR-style sweep CLI
experiments/train_amortized.py  learned-decoder training CLI
analysis/plots.py   phase-diagram figures
tests/test_core.py  shape, probe, decoder, and smoke tests
tests/test_learned.py  learned-decoder shape/backward tests
```

## What the first run is testing

The proposal predicts two regimes:

1. A **one-probe wall** around `C ~ d`: `S q` is buried by superposition
   interference, independent of `s`.
2. A **multi-probe extension**: with `T` informative probes and a sparse
   decoder, recovery should improve with `T`, up to the bit-capacity bound
   `d²/s`.

The phase diagram is designed to show whether the second regime is real for
random sparse codes or only for structured codes. If matrix-OMP cannot beat the
one-probe readout beyond `C ~ d`, that is the first falsification signal.

## Known limitations of the initial code

- Matrix-OMP is given the true candidate key set; this is an oracle-key upper
  bound, not the final MQAR setting.
- The decoder caps the greedy path at `max(8, 2T)` atoms by default to keep the
  sweep tractable. Set `--max-atoms` to override.
- Soft-threshold uses a fixed heuristic scale; the CLI exposes
  `--threshold-scale` for sensitivity checks.
- The block-support mode is a first approximation to the structured-code
  achievability regime, not the full `d²/s²` block decoder.
- `mqar_phase.py` is a static readout benchmark, not the learned sequence
  harness; it does not train code heads or a decoder.

## Next implementation sections (pending)

These are the remaining sections from the proposal, in build order:

1. **Learned MQAR harness** (`src/tasks/mqar_learned.py`, `experiments/train_mqar.py`):
   tokenised key-value sequences, causal state construction, next-token/value
   loss, length extrapolation, and the slot-selection / within-slot
   superposition split.
2. **Sparse code heads** (`src/models/sparse_memory.py`): top-`s` key/value
   projections, straight-through support estimator, additive / delta / gated
   state updates, optional block-sparse state.
3. **Trigger calibration** (`src/models/trigger.py`): residual norm, probe
   variance, learned confidence, and the compute-penalty objective.
4. **Learned baselines**: linear/gated readout, attention over slots, and
   equal-parameter/equal-FLOP comparisons.

The synthetic phase diagram and static MQAR benchmark are the go/no-go gates
for sections 1–4.  If the decoder cannot beat one-probe readout at controlled
scale, the learned harness is not justified.
