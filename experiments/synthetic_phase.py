#!/usr/bin/env python3
"""Run the synthetic phase diagram for sparse superposition decoding.

Examples
--------
Smoke test::

    python experiments/synthetic_phase.py --preset smoke

Quick initial sweep::

    python experiments/synthetic_phase.py --preset quick --out results/quick

Full sweep (slower)::

    python experiments/synthetic_phase.py --preset full --out results/full
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.plots import make_all  # noqa: E402
from src.tasks.synthetic import (  # noqa: E402
    BLOCK_DECODERS,
    DEFAULT_DECODERS,
    TrialSpec,
    run_trial,
)


PRESETS = {
    "smoke": {
        "d": [8],
        "ratios": [1.0, 2.0],
        "sparsities": [1, 2, 8],
        "probes": [1, 4],
        "modes": ["random"],
        "trials": 2,
    },
    "quick": {
        "d": [16, 32],
        "ratios": [0.5, 1.0, 2.0, 4.0],
        "sparsities": [1, 2, 4, 8, 16, 32],
        "probes": [1, 2, 4, 8, 16, 32],
        "modes": ["random"],
        "trials": 5,
    },
    "full": {
        "d": [16, 32, 64],
        "ratios": [0.5, 1.0, 2.0, 4.0, 8.0],
        "sparsities": [1, 2, 4, 8, 16, 32, 64],
        "probes": [1, 2, 4, 8, 16, 32, 64],
        "modes": ["random", "block"],
        "trials": 20,
    },
}


def _parse_list(value: str, cast):
    return [cast(part.strip()) for part in value.split(",") if part.strip()]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preset", choices=sorted(PRESETS), default="quick")
    parser.add_argument("--d", type=str, default=None, help="comma-separated dimensions")
    parser.add_argument("--ratios", type=str, default=None, help="comma-separated C/d values")
    parser.add_argument("--sparsities", type=str, default=None, help="comma-separated s values")
    parser.add_argument("--probes", type=str, default=None, help="comma-separated T values")
    parser.add_argument("--modes", type=str, default=None, help="comma-separated modes")
    parser.add_argument("--trials", type=int, default=None)
    parser.add_argument("--max-atoms", type=int, default=None)
    parser.add_argument("--threshold-scale", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=str, default="results/synthetic")
    parser.add_argument("--no-plots", action="store_true")
    return parser


def aggregate(rows: list[dict]) -> list[dict]:
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for row in rows:
        key = (
            int(row["d"]),
            int(row["C"]),
            float(row["C_over_d"]),
            int(row["s"]),
            int(row["T"]),
            str(row["mode"]),
            str(row["decoder"]),
        )
        groups[key].append(row)

    summary = []
    for key, items in groups.items():
        d, c, ratio, s, t, mode, decoder = key
        rel = np.asarray([item["rel_err"] for item in items], dtype=np.float64)
        cos = np.asarray([item["cosine"] for item in items], dtype=np.float64)
        exact = np.asarray([item["exact"] for item in items], dtype=np.float64)
        f1 = np.asarray([item["support_f1"] for item in items], dtype=np.float64)
        interf = np.asarray([item["interference_norm"] for item in items], dtype=np.float64)
        sec = np.asarray([item["seconds"] for item in items], dtype=np.float64)
        summary.append(
            {
                "d": d,
                "C": c,
                "C_over_d": ratio,
                "s": s,
                "T": t,
                "mode": mode,
                "decoder": decoder,
                "n": len(items),
                "rel_err_mean": float(rel.mean()),
                "rel_err_std": float(rel.std(ddof=0)),
                "cosine_mean": float(cos.mean()),
                "exact_rate": float(exact.mean()),
                "support_f1_mean": float(f1.mean()),
                "interference_norm_mean": float(interf.mean()),
                "seconds_mean": float(sec.mean()),
            }
        )
    summary.sort(key=lambda r: (r["d"], r["mode"], r["s"], r["C_over_d"], r["T"], r["decoder"]))
    return summary


def write_csv(path: Path, rows: list[dict], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _unique_in_order(values):
    seen = set()
    out = []
    for value in values:
        if value not in seen:
            seen.add(value)
            out.append(value)
    return out


def main() -> None:
    args = build_parser().parse_args()
    preset = PRESETS[args.preset]
    ds = _parse_list(args.d, int) if args.d else preset["d"]
    ratios = _parse_list(args.ratios, float) if args.ratios else preset["ratios"]
    sparsities = (
        _parse_list(args.sparsities, int) if args.sparsities else preset["sparsities"]
    )
    probes = _parse_list(args.probes, int) if args.probes else preset["probes"]
    modes = _parse_list(args.modes, str) if args.modes else preset["modes"]
    trials = args.trials if args.trials is not None else preset["trials"]

    outdir = Path(args.out)
    outdir.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    rows: list[dict] = []

    cells = []
    for d in ds:
        s_values = _unique_in_order([s for s in sparsities if s <= d])
        t_values = _unique_in_order([t for t in probes if t <= d])
        for mode in modes:
            for s in s_values:
                for ratio in ratios:
                    c = max(1, int(round(ratio * d)))
                    for t in t_values:
                        cells.append((d, c, ratio, s, t, mode))

    total_trials = len(cells) * trials
    print(
        f"running {len(cells)} cells x {trials} trials = {total_trials} trials "
        f"(preset={args.preset})"
    )
    done = 0
    for d, c, ratio, s, t, mode in cells:
        if mode == "block" and d % s != 0:
            continue
        for trial in range(trials):
            spec = TrialSpec(
                d=d,
                num_atoms=c,
                sparsity=s,
                num_probes=t,
                mode=mode,
                seed=args.seed + trial,
                threshold_scale=args.threshold_scale,
                max_atoms=args.max_atoms,
            )
            rows.extend(run_trial(spec))
            done += 1
        elapsed = time.perf_counter() - started
        print(
            f"  d={d:2d} C={c:4d} C/d={ratio:g} s={s:2d} T={t:2d} "
            f"mode={mode:6s}  [{done}/{total_trials} trials, {elapsed:.1f}s]"
        )

    raw_fields = [
        "d",
        "C",
        "C_over_d",
        "s",
        "T",
        "mode",
        "seed",
        "decoder",
        "rel_err",
        "cosine",
        "exact",
        "support_f1",
        "interference_norm",
        "selected_count",
        "seconds",
    ]
    summary = aggregate(rows)
    summary_fields = [
        "d",
        "C",
        "C_over_d",
        "s",
        "T",
        "mode",
        "decoder",
        "n",
        "rel_err_mean",
        "rel_err_std",
        "cosine_mean",
        "exact_rate",
        "support_f1_mean",
        "interference_norm_mean",
        "seconds_mean",
    ]
    write_csv(outdir / "raw.csv", rows, raw_fields)
    write_csv(outdir / "summary.csv", summary, summary_fields)
    with (outdir / "run_config.json").open("w") as f:
        json.dump(
            {
                "preset": args.preset,
                "d": ds,
                "ratios": ratios,
                "sparsities": sparsities,
                "probes": probes,
                "modes": modes,
                "trials": trials,
                "max_atoms": args.max_atoms,
                "threshold_scale": args.threshold_scale,
                "seed": args.seed,
                "decoders": list(
                    BLOCK_DECODERS if "block" in modes else DEFAULT_DECODERS
                ),
            },
            f,
            indent=2,
        )

    print(f"wrote {len(rows)} raw rows and {len(summary)} summary rows to {outdir}")
    print("\nselected cells (mean relative error):")
    print(f"{'d':>4} {'C/d':>6} {'s':>3} {'T':>3} {'linear':>9} {'OMP-1':>9} {'OMP-T':>9}")
    by_key = {
        (r["d"], r["C_over_d"], r["s"], r["T"], r["decoder"]): r["rel_err_mean"]
        for r in summary
        if r["mode"] == modes[0]
    }
    shown = 0
    for d in ds:
        for ratio in ratios:
            for s in _unique_in_order([v for v in sparsities if v <= d]):
                for t in _unique_in_order([v for v in probes if v <= d]):
                    lin = by_key.get((d, ratio, s, t, "linear"))
                    omp1 = by_key.get((d, ratio, s, t, "matrix_omp_1probe"))
                    omp = by_key.get((d, ratio, s, t, "matrix_omp"))
                    if lin is None or omp is None:
                        continue
                    if shown < 24:
                        print(
                            f"{d:4d} {ratio:6g} {s:3d} {t:3d} "
                            f"{lin:9.3f} {omp1 if omp1 is not None else float('nan'):9.3f} "
                            f"{omp:9.3f}"
                        )
                        shown += 1

    if not args.no_plots:
        paths = make_all(summary, outdir / "figures")
        print(f"wrote {len(paths)} figures to {outdir / 'figures'}")


if __name__ == "__main__":
    main()
