"""Run the complete controlled MQAR suite in one Slurm job.

Each configuration is a separate subprocess writing to
``results/suite/<name>_seed<seed>/``.  Configurations are run in parallel with
a process pool so a single 8-CPU allocation can finish the suite in well under
two hours.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

COMMON = {
    "num_values": 256,
    "d_model": 64,
    "d_state": 32,
    "max_pairs": 32,
    "num_queries": 16,
    "steps": 3000,
    "batch_size": 64,
    "eval_size": 256,
}

# Each config is a name plus train_mqar CLI flags.  State entries are 1024 for
# all main comparisons: matrix d_state^2, block num_blocks*block_size^2, slot
# num_blocks*block_size.
CONFIGS: list[dict[str, object]] = [
    {
        "name": "matrix_additive",
        "kind": "matrix",
        "lr": "3e-3",
        "steps": 1500,
        "eval_pairs": [8, 16, 32, 64, 128, 192, 256],
    },
    {
        "name": "matrix_delta",
        "kind": "matrix",
        "update_rule": "delta",
        "lr": "3e-3",
        "steps": 1500,
        "eval_pairs": [8, 16, 32, 64, 128, 192, 256],
    },
    {
        "name": "matrix_gated",
        "kind": "matrix",
        "update_rule": "gated",
        "lr": "3e-3",
        "steps": 1500,
        "eval_pairs": [8, 16, 32, 64, 128, 192, 256],
    },
    {
        "name": "matrix_sparse",
        "kind": "matrix",
        "sparse_k": 4,
        "sparse_v": 4,
        "lr": "3e-3",
        "steps": 1500,
        "eval_pairs": [8, 16, 32, 64, 128, 192, 256],
    },
    {
        "name": "slot_attention",
        "kind": "slot",
        "num_blocks": 32,
        "block_size": 32,
        "keys_per_block": 8,
        "lr": "3e-3",
        "steps": 1500,
        "eval_pairs": [8, 16, 32, 64, 128, 192, 256],
    },
    {
        "name": "block_plain",
        "kind": "block",
        "lr": "1e-3",
        "steps": 3000,
        "eval_pairs": [8, 16, 32, 64, 128, 192, 256],
    },
    {
        "name": "block_distinct",
        "kind": "block",
        "distinct": True,
        "eval_trigger": True,
        "lr": "1e-3",
        "steps": 3000,
        "eval_pairs": [8, 16, 32, 64, 128, 192, 256],
    },
    {
        "name": "block_distinct_bs8",
        "kind": "block",
        "distinct": True,
        "num_blocks": 16,
        "block_size": 8,
        "keys_per_block": 8,
        "eval_trigger": True,
        "lr": "1e-3",
        "steps": 3000,
        "eval_pairs": [8, 16, 32, 64, 128],
    },
    {
        "name": "slot_attention_L64",
        "kind": "slot",
        "num_blocks": 64,
        "block_size": 16,
        "keys_per_block": 4,
        "lr": "3e-3",
        "steps": 1500,
        "eval_pairs": [8, 16, 32, 64, 128, 192, 256],
    },
    {
        "name": "slot_attention_L128",
        "kind": "slot",
        "num_blocks": 128,
        "block_size": 8,
        "keys_per_block": 2,
        "lr": "3e-3",
        "steps": 1500,
        "eval_pairs": [8, 16, 32, 64, 128, 192, 256],
    },
    {
        "name": "block_distinct_kpb2",
        "kind": "block",
        "distinct": True,
        "num_blocks": 64,
        "block_size": 4,
        "keys_per_block": 2,
        "eval_trigger": True,
        "lr": "1e-3",
        "steps": 3000,
        "eval_pairs": [8, 16, 32, 64, 128],
    },
]


def build_cmd(config: dict[str, object], seed: int, out: Path) -> list[str]:
    cmd = [
        sys.executable,
        "experiments/train_mqar.py",
        "--kind",
        str(config["kind"]),
        "--num-values",
        str(COMMON["num_values"]),
        "--d-model",
        str(COMMON["d_model"]),
        "--d-state",
        str(COMMON["d_state"]),
        "--max-pairs",
        str(COMMON["max_pairs"]),
        "--num-queries",
        str(COMMON["num_queries"]),
        "--steps",
        str(config.get("steps", COMMON["steps"])),
        "--batch-size",
        str(COMMON["batch_size"]),
        "--eval-size",
        str(COMMON["eval_size"]),
        "--eval-pairs",
        *[str(p) for p in config.get("eval_pairs", [8, 16, 32, 64, 128, 192, 256])],
        "--lr",
        str(config.get("lr", "1e-3")),
        "--seed",
        str(seed),
        "--out",
        str(out),
    ]
    for key in ("num_blocks", "block_size", "keys_per_block", "update_rule", "sparse_k", "sparse_v"):
        if key in config:
            cmd.extend(["--" + key.replace("_", "-"), str(config[key])])
    if config.get("distinct"):
        cmd.append("--distinct-key-patterns")
    if config.get("eval_trigger"):
        cmd.append("--eval-trigger")
    return cmd


def run_one(job: tuple[str, int, dict[str, object]]) -> dict[str, object]:
    name, seed, config = job
    out = ROOT / "results" / "suite" / f"{name}_seed{seed}"
    if (out / "metrics.csv").exists():
        return {"name": name, "seed": seed, "status": "skipped", "seconds": 0.0}
    out.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env.setdefault("OMP_NUM_THREADS", "1")
    env.setdefault("MKL_NUM_THREADS", "1")
    env["PYTHONUNBUFFERED"] = "1"
    t0 = time.time()
    log = (out / "train.log").open("w")
    try:
        result = subprocess.run(
            build_cmd(config, seed, out),
            cwd=ROOT,
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
        )
        status = "ok" if result.returncode == 0 else f"error:{result.returncode}"
    finally:
        log.close()
    return {"name": name, "seed": seed, "status": status, "seconds": round(time.time() - t0, 1)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--only", nargs="*", default=None)
    parser.add_argument("--configs-file", type=Path, default=None)
    args = parser.parse_args()

    configs = CONFIGS
    if args.configs_file:
        configs = json.loads(args.configs_file.read_text())
    if args.only:
        wanted = set(args.only)
        configs = [c for c in configs if c["name"] in wanted]
    jobs = [(str(c["name"]), seed, c) for c in configs for seed in args.seeds]
    manifest = {
        "configs": configs,
        "seeds": args.seeds,
        "workers": args.workers,
        "common": COMMON,
        "n_jobs": len(jobs),
    }
    root = ROOT / "results" / "suite"
    root.mkdir(parents=True, exist_ok=True)
    (root / "suite_manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"suite: {len(configs)} configs x {len(args.seeds)} seeds = {len(jobs)} runs", flush=True)
    t0 = time.time()
    rows: list[dict[str, object]] = []
    with ProcessPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futures = [pool.submit(run_one, job) for job in jobs]
        for future in as_completed(futures):
            row = future.result()
            rows.append(row)
            print(
                f"[{len(rows):2d}/{len(jobs)}] {row['name']} seed{row['seed']} "
                f"{row['status']} {row['seconds']}s elapsed {time.time()-t0:.1f}s",
                flush=True,
            )
    (root / "suite_status.json").write_text(json.dumps(rows, indent=2))
    print(f"suite finished in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
