#!/usr/bin/env python3
"""Run the static MQAR-style many-query recall benchmark.

Examples
--------
Smoke test::

    python experiments/mqar_phase.py --preset smoke

Quick sweep::

    python experiments/mqar_phase.py --preset quick --out results/mqar_quick

Full sweep::

    python experiments/mqar_phase.py --preset full --out results/mqar_full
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

from src.tasks.mqar import MQARSpec, run_trial  # noqa: E402


PRESETS = {
    "smoke": {
        "d": [16],
        "pairs": [4],
        "distractors": [0, 4],
        "sparsities": [1, 2],
        "probes": [1, 4],
        "trials": 2,
        "query_limit": 2,
    },
    "quick": {
        "d": [32],
        "pairs": [4, 8, 16],
        "distractors": [0, 8, 32],
        "sparsities": [2, 4, 8],
        "probes": [1, 4, 16],
        "trials": 5,
        "query_limit": 4,
    },
    "full": {
        "d": [32, 64],
        "pairs": [8, 16, 32],
        "distractors": [0, 16, 64],
        "sparsities": [2, 4, 8, 16],
        "probes": [1, 4, 8, 16, 32],
        "trials": 20,
        "query_limit": 8,
    },
}


def _parse_list(value: str, cast):
    return [cast(part.strip()) for part in value.split(",") if part.strip()]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preset", choices=sorted(PRESETS), default="quick")
    parser.add_argument("--d", type=str, default=None, help="comma-separated dimensions")
    parser.add_argument("--pairs", type=str, default=None, help="comma-separated queried pair counts")
    parser.add_argument("--distractors", type=str, default=None, help="comma-separated distractor counts")
    parser.add_argument("--sparsities", type=str, default=None, help="comma-separated s values")
    parser.add_argument("--probes", type=str, default=None, help="comma-separated T values")
    parser.add_argument("--trials", type=int, default=None)
    parser.add_argument("--query-limit", type=int, default=None)
    parser.add_argument("--max-atoms", type=int, default=None)
    parser.add_argument("--threshold-scale", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=str, default="results/mqar")
    return parser


def aggregate(rows: list[dict]) -> list[dict]:
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for row in rows:
        key = (
            int(row["d"]),
            int(row["num_pairs"]),
            int(row["num_distractors"]),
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
        d, pairs, distractors, c, ratio, s, t, mode, decoder = key
        rel = np.asarray([item["rel_err"] for item in items], dtype=np.float64)
        cos = np.asarray([item["cosine"] for item in items], dtype=np.float64)
        exact = np.asarray([item["exact"] for item in items], dtype=np.float64)
        f1 = np.asarray([item["support_f1"] for item in items], dtype=np.float64)
        sec = np.asarray([item["seconds"] for item in items], dtype=np.float64)
        summary.append(
            {
                "d": d,
                "num_pairs": pairs,
                "num_distractors": distractors,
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
                "seconds_mean": float(sec.mean()),
            }
        )
    summary.sort(
        key=lambda r: (
            r["d"],
            r["num_pairs"],
            r["num_distractors"],
            r["s"],
            r["T"],
            r["decoder"],
        )
    )
    return summary


def write_csv(path: Path, rows: list[dict], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def main() -> None:
    args = build_parser().parse_args()
    preset = PRESETS[args.preset]
    ds = _parse_list(args.d, int) if args.d else preset["d"]
    pairs = _parse_list(args.pairs, int) if args.pairs else preset["pairs"]
    distractors = (
        _parse_list(args.distractors, int)
        if args.distractors
        else preset["distractors"]
    )
    sparsities = (
        _parse_list(args.sparsities, int)
        if args.sparsities
        else preset["sparsities"]
    )
    probes = _parse_list(args.probes, int) if args.probes else preset["probes"]
    trials = args.trials if args.trials is not None else preset["trials"]
    query_limit = (
        args.query_limit if args.query_limit is not None else preset["query_limit"]
    )

    outdir = Path(args.out)
    outdir.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    rows: list[dict] = []

    cells = []
    for d in ds:
        s_values = [s for s in sparsities if s <= d]
        t_values = [t for t in probes if t <= d]
        for num_pairs in pairs:
            for num_distractors in distractors:
                for s in s_values:
                    for t in t_values:
                        cells.append((d, num_pairs, num_distractors, s, t))

    total_trials = len(cells) * trials
    print(
        f"running {len(cells)} cells x {trials} trials = {total_trials} trials "
        f"(preset={args.preset}, query_limit={query_limit})"
    )
    done = 0
    for d, num_pairs, num_distractors, s, t in cells:
        for trial in range(trials):
            spec = MQARSpec(
                d=d,
                num_pairs=num_pairs,
                num_distractors=num_distractors,
                sparsity=s,
                num_probes=t,
                seed=args.seed + trial,
                query_limit=query_limit,
                threshold_scale=args.threshold_scale,
                max_atoms=args.max_atoms,
            )
            rows.extend(run_trial(spec))
            done += 1
        elapsed = time.perf_counter() - started
        print(
            f"  d={d:2d} P={num_pairs:2d} D={num_distractors:2d} "
            f"C/d={(num_pairs + num_distractors) / d:g} s={s:2d} T={t:2d} "
            f"[{done}/{total_trials} trials, {elapsed:.1f}s]"
        )

    raw_fields = [
        "d",
        "num_pairs",
        "num_distractors",
        "C",
        "C_over_d",
        "s",
        "T",
        "mode",
        "seed",
        "query_index",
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
        "num_pairs",
        "num_distractors",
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
        "seconds_mean",
    ]
    write_csv(outdir / "raw.csv", rows, raw_fields)
    write_csv(outdir / "summary.csv", summary, summary_fields)
    with (outdir / "run_config.json").open("w") as f:
        json.dump(
            {
                "preset": args.preset,
                "d": ds,
                "pairs": pairs,
                "distractors": distractors,
                "sparsities": sparsities,
                "probes": probes,
                "trials": trials,
                "query_limit": query_limit,
                "threshold_scale": args.threshold_scale,
                "max_atoms": args.max_atoms,
                "seed": args.seed,
            },
            f,
            indent=2,
        )
    print(f"wrote {len(rows)} raw rows and {len(summary)} summary rows to {outdir}")


if __name__ == "__main__":
    main()
