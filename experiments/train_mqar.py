"""Train a recurrent MQAR model with a matrix or block-addressed memory.

Both memories have the same number of state entries (``d_state^2``).  The
matrix memory is the standard linear-attention state; the block memory is the
structured code with ``num_blocks`` disjoint ``block_size x block_size`` blocks.
The experiment asks whether structured atom-level addressing preserves recall
beyond the dense-state capacity ``d_state``.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.learned.mqar import (  # noqa: E402
    MQARConfig,
    build_model,
    count_parameters,
    make_batch,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--kind", choices=["matrix", "block", "slot"], required=True)
    p.add_argument("--update-rule", choices=["additive", "delta", "gated"], default="additive")
    p.add_argument("--sparse-k", type=int, default=0)
    p.add_argument("--sparse-v", type=int, default=0)
    p.add_argument("--eval-trigger", action="store_true")
    p.add_argument("--num-blocks", type=int, default=64)
    p.add_argument("--block-size", type=int, default=4)
    p.add_argument("--keys-per-block", type=int, default=4)
    p.add_argument("--num-values", type=int, default=256)
    p.add_argument("--d-model", type=int, default=64)
    p.add_argument("--d-state", type=int, default=32)
    p.add_argument("--max-pairs", type=int, default=32)
    p.add_argument("--num-queries", type=int, default=16)
    p.add_argument("--distinct-key-patterns", action="store_true")
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--eval-size", type=int, default=256)
    p.add_argument("--eval-pairs", type=int, nargs="+", default=[8, 16, 32, 64, 128])
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--val-every", type=int, default=250)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=Path, default=Path("results/mqar_learned"))
    return p.parse_args()


def config_from_args(args: argparse.Namespace) -> MQARConfig:
    return MQARConfig(
        num_blocks=args.num_blocks,
        block_size=args.block_size,
        keys_per_block=args.keys_per_block,
        num_values=args.num_values,
        d_model=args.d_model,
        d_state=args.d_state,
        max_pairs=args.max_pairs,
        num_queries=args.num_queries,
        seed=args.seed,
        distinct_key_patterns=args.distinct_key_patterns,
        update_rule=args.update_rule,
        sparse_k=args.sparse_k,
        sparse_v=args.sparse_v,
    )


def loss_and_accuracy(logits: torch.Tensor, targets: torch.Tensor) -> tuple[torch.Tensor, float]:
    mask = targets.ne(-100)
    if not bool(mask.any()):
        return logits.sum() * 0.0, 0.0
    flat_logits = logits[mask]
    flat_targets = targets[mask]
    loss = nn.functional.cross_entropy(flat_logits, flat_targets)
    acc = float((flat_logits.argmax(dim=-1) == flat_targets).float().mean())
    return loss, acc


@torch.no_grad()
def evaluate(
    model: nn.Module,
    config: MQARConfig,
    num_pairs: int,
    *,
    length: int,
    batch_size: int,
    seed: int,
    device: torch.device,
    use_demix: bool | str | None = None,
) -> dict[str, float]:
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_count = 0
    total_trigger = 0.0
    offset = 0
    while offset < length:
        b = min(batch_size, length - offset)
        batch = make_batch(
            config,
            b,
            num_pairs,
            num_queries=min(config.num_queries, num_pairs),
            seed=seed + offset,
            device=device,
        )
        if hasattr(model, "demix") and use_demix is not None:
            if use_demix == "trigger":
                logits, stats = model(
                    batch["tokens"], batch["roles"], batch["block_ids"],
                    use_demix="trigger", return_stats=True,
                )
            else:
                logits = model(batch["tokens"], batch["roles"], batch["block_ids"], use_demix=use_demix)
        else:
            logits = model(batch["tokens"], batch["roles"], batch["block_ids"])
        mask = batch["targets"].ne(-100)
        if bool(mask.any()):
            flat_logits = logits[mask]
            flat_targets = batch["targets"][mask]
            total_loss += float(nn.functional.cross_entropy(flat_logits, flat_targets)) * flat_targets.numel()
            total_correct += int((flat_logits.argmax(dim=-1) == flat_targets).sum())
            if use_demix == "trigger":
                total_trigger += float(stats["trigger_rate"]) * flat_targets.numel()
            total_count += int(flat_targets.numel())
        offset += b
    return {
        "loss": total_loss / max(total_count, 1),
        "accuracy": total_correct / max(total_count, 1),
        "n": total_count,
        "trigger_rate": total_trigger / max(total_count, 1),
    }


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.out.mkdir(parents=True, exist_ok=True)
    config = config_from_args(args)
    model = build_model(args.kind, config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.steps)

    history: list[dict[str, float]] = []
    running: list[float] = []
    t0 = time.time()
    state_entries = (
        args.d_state ** 2
        if args.kind == "matrix"
        else (args.num_blocks * args.block_size if args.kind == "slot" else args.num_blocks * args.block_size ** 2)
    )
    print(
        f"kind={args.kind} params={count_parameters(model)} device={device} "
        f"state_entries={state_entries}",
        flush=True,
    )

    for step in range(1, args.steps + 1):
        num_pairs = int(torch.randint(4, args.max_pairs + 1, (1,)).item())
        batch = make_batch(
            config,
            args.batch_size,
            num_pairs,
            num_queries=min(args.num_queries, num_pairs),
            seed=args.seed * 1_000_003 + step,
            device=device,
        )
        model.train()
        optimizer.zero_grad(set_to_none=True)
        logits = model(batch["tokens"], batch["roles"], batch["block_ids"])
        loss, acc = loss_and_accuracy(logits, batch["targets"])
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        running.append(float(loss.detach()))

        if step % args.val_every == 0 or step == args.steps:
            val = evaluate(
                model,
                config,
                min(args.max_pairs, 16),
                length=args.eval_size,
                batch_size=args.batch_size,
                seed=args.seed + 17,
                device=device,
            )
            row = {
                "step": step,
                "train_loss": float(np.mean(running[-100:])),
                "train_acc": acc,
                "val_loss": val["loss"],
                "val_acc": val["accuracy"],
                "lr": float(scheduler.get_last_lr()[0]),
                "elapsed_sec": time.time() - t0,
            }
            history.append(row)
            print(
                f"step {step:5d} train {row['train_loss']:.4f} acc {acc:.3f} "
                f"val {val['loss']:.4f} acc {val['accuracy']:.3f} elapsed {row['elapsed_sec']:.1f}s",
                flush=True,
            )

    with (args.out / "history.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(history[0].keys()) if history else [])
        if history:
            writer.writeheader()
            writer.writerows(history)

    rows: list[dict[str, float]] = []
    readouts = ["linear"]
    if args.kind == "block" and args.distinct_key_patterns:
        readouts.append("demix")
        if args.eval_trigger:
            readouts.append("trigger")
    for num_pairs in args.eval_pairs:
        for readout in readouts:
            mode = readout if (args.kind == "block" and args.distinct_key_patterns) else None
            result = evaluate(
                model,
                config,
                num_pairs,
                length=args.eval_size,
                batch_size=args.batch_size,
                seed=args.seed + 1000 + num_pairs,
                device=device,
                use_demix=mode,
            )
            rows.append(
                {
                    "kind": args.kind,
                    "readout": readout,
                    "num_pairs": num_pairs,
                    "num_queries": min(args.num_queries, num_pairs),
                    "eval_n": result["n"],
                    "loss": result["loss"],
                    "accuracy": result["accuracy"],
                    "trigger_rate": result.get("trigger_rate", 0.0),
                }
            )
            print(f"eval readout={readout:7s} pairs={num_pairs:3d} acc={result['accuracy']:.3f} trig={result.get('trigger_rate', 0.0):.3f}", flush=True)

    with (args.out / "metrics.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    torch.save({"state_dict": model.state_dict(), "args": vars(args) | {"out": str(args.out)}}, args.out / "model.pt")
    config_dict = vars(args) | {
        "out": str(args.out),
        "params": count_parameters(model),
        "elapsed_sec": time.time() - t0,
        "device": str(device),
    }
    (args.out / "config.json").write_text(json.dumps(config_dict, indent=2))
    print(f"wrote {args.out}; total {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
