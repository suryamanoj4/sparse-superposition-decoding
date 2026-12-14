"""Train an amortized decoder on synthetic sparse superpositions.

This is the first learned-decoder experiment.  It asks whether a decoder that
sees the same probe matrix as OMP/IHT can learn the interference structure and
break the random-code wall observed in the phase diagram.

Example (CPU is enough for a smoke run):

    python experiments/train_amortized.py \
        --d 32 --sparsity 4 --probes 16 \
        --min-atoms 8 --max-atoms 64 --steps 3000 \
        --out results/amortized

The script writes ``model.pt``, ``metrics.csv``, ``summary.csv`` and
``config.json``.  It compares the learned decoder with linear, matrix-OMP and
matrix-IHT on the same fixed evaluation cells.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import time
from pathlib import Path

import sys

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.decoders import linear_readout, matrix_iht, matrix_omp  # noqa: E402
from src.learned.data import (
    SuperpositionDataset,
    SuperpositionSpec,
    fixed_cell_dataset,
    iter_batches,
)
from src.learned.decoder import AmortizedDecoder, decoder_loss, evaluate_decoder_batch
from src.metrics import recovery_metrics


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--d", type=int, default=32)
    p.add_argument("--sparsity", type=int, default=4)
    p.add_argument("--probes", type=int, default=16)
    p.add_argument("--mode", choices=["random", "block"], default="random")
    p.add_argument("--min-atoms", type=int, default=8)
    p.add_argument("--max-atoms", type=int, default=64)
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--hidden", type=int, default=512)
    p.add_argument("--depth", type=int, default=3)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--support-weight", type=float, default=0.1)
    p.add_argument("--val-every", type=int, default=250)
    p.add_argument("--val-size", type=int, default=512)
    p.add_argument("--eval-size", type=int, default=256)
    p.add_argument("--eval-ratios", type=float, nargs="+", default=[0.5, 1.0, 2.0, 4.0, 8.0])
    p.add_argument("--eval-probes", type=int, nargs="+", default=None)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=Path, default=Path("results/amortized"))
    return p.parse_args()


def set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)


def moving_average(values: list[float], window: int = 50) -> float:
    if not values:
        return float("nan")
    return float(np.mean(values[-window:]))


@torch.no_grad()
def validation_loss(model: AmortizedDecoder, batches: list[dict[str, torch.Tensor]], support_weight: float) -> float:
    model.eval()
    total = 0.0
    count = 0
    for batch in batches:
        value_hat, support_logits = model(batch["Y"], batch["q"])
        loss, _ = decoder_loss(
            value_hat, support_logits, batch["value"], batch["support"], support_weight=support_weight
        )
        total += float(loss) * batch["Y"].shape[0]
        count += batch["Y"].shape[0]
    return total / max(count, 1)


@torch.no_grad()
def evaluate_cell(
    model: AmortizedDecoder,
    *,
    d: int,
    num_atoms: int,
    sparsity: int,
    probes: int,
    mode: str,
    length: int,
    seed: int,
    sparsity_for_baseline: int | None = None,
) -> list[dict[str, object]]:
    ds = fixed_cell_dataset(
        d,
        num_atoms,
        sparsity,
        probes,
        mode=mode,
        length=length,
        seed=seed,
    )
    batch = next(iter_batches(ds, length, shuffle=False))
    model.eval()
    value_hat, support_logits = model(batch["Y"], batch["q"])
    diff = value_hat - batch["value"]
    rel_err = torch.linalg.vector_norm(diff, dim=-1) / torch.linalg.vector_norm(batch["value"], dim=-1).clamp_min(1e-12)
    cosine = torch.nn.functional.cosine_similarity(value_hat, batch["value"], dim=-1)
    support_true = batch["support"] > 0.5
    support_pred = support_logits > 0
    tp = (support_pred & support_true).sum(dim=-1).float()
    fp = (support_pred & ~support_true).sum(dim=-1).float()
    fn = (~support_pred & support_true).sum(dim=-1).float()
    support_f1 = 2 * tp / (2 * tp + fp + fn).clamp_min(1e-12)

    rows: list[dict[str, object]] = []
    base_s = sparsity_for_baseline or sparsity
    for name, fn_metric in [
        ("amortized", (rel_err, cosine, support_f1)),
        ("linear", None),
        ("matrix_omp", None),
        ("matrix_iht", None),
    ]:
        if name == "amortized":
            rows.append(
                {
                    "decoder": name,
                    "n": int(length),
                    "rel_err_mean": float(rel_err.mean()),
                    "cosine_mean": float(cosine.mean()),
                    "exact_rate": float((cosine > 0.9).float().mean()),
                    "support_f1_mean": float(support_f1.mean()),
                }
            )
            continue

        metrics = []
        for i in range(length):
            Y = batch["Y"][i].numpy()
            keys = batch["keys"][i].numpy()
            probes_np = batch["probes"][i].numpy()
            target = batch["values"][i, :, 0].numpy()
            target_support = batch["support"][i].numpy().nonzero()[0]
            if name == "linear":
                estimate = linear_readout(Y)
            elif name == "matrix_omp":
                estimate, _ = matrix_omp(
                    Y,
                    keys,
                    probes_np,
                    max_atoms=min(num_atoms, probes),
                    ridge=1e-6,
                )
                estimate = estimate[:, 0]
            elif name == "matrix_iht":
                estimate = matrix_iht(
                    Y,
                    keys,
                    probes_np,
                    sparsity=base_s,
                    max_iters=60,
                )[:, 0]
            else:
                raise AssertionError(name)
            metrics.append(
                recovery_metrics(
                    np.asarray(estimate),
                    target,
                    target_support,
                    base_s,
                )
            )
        rows.append(
            {
                "decoder": name,
                "n": int(length),
                "rel_err_mean": float(np.mean([m["rel_err"] for m in metrics])),
                "cosine_mean": float(np.mean([m["cosine"] for m in metrics])),
                "exact_rate": float(np.mean([m["exact"] for m in metrics])),
                "support_f1_mean": float(np.mean([m["support_f1"] for m in metrics])),
            }
        )
    return rows


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    args.out.mkdir(parents=True, exist_ok=True)

    train_spec = SuperpositionSpec(
        d=args.d,
        sparsity=args.sparsity,
        num_probes=args.probes,
        mode=args.mode,
        min_atoms=args.min_atoms,
        max_atoms=args.max_atoms,
        seed=args.seed,
    )
    train_ds = SuperpositionDataset(
        train_spec,
        args.steps * args.batch_size,
        vary_atoms=True,
        return_atoms=False,
    )
    val_ds = fixed_cell_dataset(
        args.d,
        (args.min_atoms + args.max_atoms) // 2,
        args.sparsity,
        args.probes,
        mode=args.mode,
        length=args.val_size,
        seed=args.seed + 17,
        return_atoms=False,
    )
    val_batches = list(iter_batches(val_ds, min(args.batch_size, args.val_size), shuffle=False))
    val_batches = val_batches[:4]

    model = AmortizedDecoder(args.d, args.probes, hidden=args.hidden, depth=args.depth)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.steps)

    generator = torch.Generator().manual_seed(args.seed)
    train_iter = iter_batches(train_ds, args.batch_size, shuffle=True, generator=generator)
    history: list[dict[str, float]] = []
    losses: list[float] = []
    best_val = math.inf
    best_state: dict[str, torch.Tensor] | None = None
    t0 = time.time()

    for step in range(1, args.steps + 1):
        try:
            batch = next(train_iter)
        except StopIteration:
            train_iter = iter_batches(train_ds, args.batch_size, shuffle=True, generator=generator)
            batch = next(train_iter)

        model.train()
        optimizer.zero_grad(set_to_none=True)
        value_hat, support_logits = model(batch["Y"], batch["q"])
        loss, parts = decoder_loss(
            value_hat,
            support_logits,
            batch["value"],
            batch["support"],
            support_weight=args.support_weight,
        )
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        losses.append(float(loss.detach()))

        if step % args.val_every == 0 or step == args.steps:
            val = validation_loss(model, val_batches, args.support_weight)
            elapsed = time.time() - t0
            row = {
                "step": step,
                "train_loss": moving_average(losses),
                "val_loss": val,
                "lr": float(scheduler.get_last_lr()[0]),
                "elapsed_sec": elapsed,
            }
            history.append(row)
            print(
                f"step {step:5d} train {row['train_loss']:.4f} val {val:.4f} "
                f"lr {row['lr']:.2e} elapsed {elapsed:.1f}s"
            )
            if val < best_val:
                best_val = val
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)

    with (args.out / "history.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(history[0].keys()) if history else [])
        if history:
            writer.writeheader()
            writer.writerows(history)

    torch.save(
        {
            "state_dict": model.state_dict(),
            "args": vars(args) | {"out": str(args.out)},
            "best_val": best_val,
        },
        args.out / "model.pt",
    )

    eval_probes = args.eval_probes or [args.probes]
    rows: list[dict[str, object]] = []
    for ratio in args.eval_ratios:
        num_atoms = max(1, int(round(args.d * ratio)))
        for probes in eval_probes:
            cell_rows = evaluate_cell(
                model,
                d=args.d,
                num_atoms=num_atoms,
                sparsity=args.sparsity,
                probes=probes,
                mode=args.mode,
                length=args.eval_size,
                seed=args.seed + 1000 + num_atoms * 101 + probes,
            )
            for row in cell_rows:
                rows.append(
                    {
                        "d": args.d,
                        "C": num_atoms,
                        "C_over_d": ratio,
                        "s": args.sparsity,
                        "T": probes,
                        "mode": args.mode,
                        "decoder": row["decoder"],
                        **{k: row[k] for k in ("n", "rel_err_mean", "cosine_mean", "exact_rate", "support_f1_mean")},
                    }
                )

    metrics_path = args.out / "metrics.csv"
    with metrics_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    # Aggregate in case multiple eval cells repeat a decoder.
    summary: dict[tuple, list[dict[str, object]]] = {}
    for row in rows:
        key = (row["d"], row["C"], row["C_over_d"], row["s"], row["T"], row["mode"], row["decoder"])
        summary.setdefault(key, []).append(row)
    summary_rows = []
    for key, group in sorted(summary.items()):
        summary_rows.append(
            {
                "d": key[0],
                "C": key[1],
                "C_over_d": key[2],
                "s": key[3],
                "T": key[4],
                "mode": key[5],
                "decoder": key[6],
                "n": sum(int(g["n"]) for g in group),
                "rel_err_mean": float(np.mean([float(g["rel_err_mean"]) for g in group])),
                "cosine_mean": float(np.mean([float(g["cosine_mean"]) for g in group])),
                "exact_rate": float(np.mean([float(g["exact_rate"]) for g in group])),
                "support_f1_mean": float(np.mean([float(g["support_f1_mean"]) for g in group])),
            }
        )
    with (args.out / "summary.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)

    config = vars(args) | {
        "out": str(args.out),
        "best_val": best_val,
        "elapsed_sec": time.time() - t0,
        "eval_probes": eval_probes,
    }
    (args.out / "config.json").write_text(json.dumps(config, indent=2))
    print(f"wrote {len(rows)} rows to {metrics_path}")
    print(f"best val loss {best_val:.4f}; total {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
