"""Plots for the synthetic phase diagram."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _rows(
    summary: list[dict],
    *,
    decoder: str | None = None,
    mode: str | None = None,
    d: int | None = None,
    s: int | None = None,
) -> list[dict]:
    out = []
    for row in summary:
        if decoder is not None and row["decoder"] != decoder:
            continue
        if mode is not None and row["mode"] != mode:
            continue
        if d is not None and int(row["d"]) != d:
            continue
        if s is not None and int(row["s"]) != s:
            continue
        out.append(row)
    return out


def _available(summary: list[dict], key: str) -> list:
    return sorted({row[key] for row in summary})


def plot_error_curves(summary: list[dict], outdir: Path) -> list[Path]:
    """One error-vs-C/d figure per sparsity for the largest d."""

    outdir.mkdir(parents=True, exist_ok=True)
    if not summary:
        return []
    d = max(int(row["d"]) for row in summary)
    mode = "random" if any(row["mode"] == "random" for row in summary) else summary[0]["mode"]
    sparsities = sorted({int(row["s"]) for row in summary if int(row["d"]) == d})
    probe_values = sorted({int(row["T"]) for row in summary if int(row["d"]) == d})
    paths = []

    for s in sparsities:
        fig, ax = plt.subplots(figsize=(6.2, 4.2))
        linear_rows = _rows(summary, decoder="linear", mode=mode, d=d, s=s)
        if linear_rows:
            x = [row["C_over_d"] for row in linear_rows]
            y = [row["rel_err_mean"] for row in linear_rows]
            ax.plot(x, y, color="black", linestyle="--", linewidth=1.8, label="linear (one probe)")

        for t in probe_values:
            rows = _rows(summary, decoder="matrix_omp", mode=mode, d=d, s=s)
            rows = [row for row in rows if int(row["T"]) == t]
            if not rows:
                continue
            rows.sort(key=lambda r: r["C_over_d"])
            x = [row["C_over_d"] for row in rows]
            y = [row["rel_err_mean"] for row in rows]
            ax.plot(x, y, marker="o", linewidth=1.5, label=f"matrix-OMP T={t}")

        # IHT at the largest probe count is the strongest sparse-value decoder.
        iht_rows = _rows(summary, decoder="matrix_iht", mode=mode, d=d, s=s)
        if iht_rows:
            t_max = max(int(row["T"]) for row in iht_rows)
            iht_rows = [row for row in iht_rows if int(row["T"]) == t_max]
            iht_rows.sort(key=lambda r: r["C_over_d"])
            ax.plot(
                [row["C_over_d"] for row in iht_rows],
                [row["rel_err_mean"] for row in iht_rows],
                marker="s",
                linewidth=1.5,
                linestyle=":",
                label=f"IHT T={t_max}",
            )

        # Structured block-address baseline: exact until the code collides.
        block_rows = _rows(summary, decoder="block_address", mode=mode, d=d, s=s)
        if block_rows:
            block_rows.sort(key=lambda r: r["C_over_d"])
            ax.plot(
                [row["C_over_d"] for row in block_rows],
                [row["rel_err_mean"] for row in block_rows],
                marker="D",
                linewidth=1.5,
                color="tab:green",
                label="block-address",
            )

        ax.set_xscale("log", base=2)
        ax.set_xlabel("C / d")
        ax.set_ylabel("relative value error")
        ax.set_title(f"Synthetic phase diagram (d={d}, s={s}, {mode})")
        ax.grid(True, alpha=0.25)
        ax.legend(fontsize=7, ncol=2)
        fig.tight_layout()
        path = outdir / f"phase_error_d{d}_s{s}_{mode}.png"
        fig.savefig(path, dpi=160)
        plt.close(fig)
        paths.append(path)

    return paths


def plot_recall_heatmap(summary: list[dict], outdir: Path) -> list[Path]:
    """Exact-recall heatmap over C/d and probe count for the largest d."""

    outdir.mkdir(parents=True, exist_ok=True)
    rows = _rows(summary, decoder="matrix_omp")
    if not rows:
        return []
    d = max(int(row["d"]) for row in rows)
    mode = "random" if any(row["mode"] == "random" for row in rows) else rows[0]["mode"]
    rows = [row for row in rows if int(row["d"]) == d and row["mode"] == mode]
    if not rows:
        return []

    # Choose the sparsity with the most informative spread; prefer s=4 if present.
    sparsities = sorted({int(row["s"]) for row in rows})
    s = 4 if 4 in sparsities else sparsities[len(sparsities) // 2]
    rows = [row for row in rows if int(row["s"]) == s]

    ratios = sorted({float(row["C_over_d"]) for row in rows})
    probes = sorted({int(row["T"]) for row in rows})
    grid = np.full((len(probes), len(ratios)), np.nan)
    for row in rows:
        i = probes.index(int(row["T"]))
        j = ratios.index(float(row["C_over_d"]))
        grid[i, j] = float(row["exact_rate"])

    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    im = ax.imshow(grid, aspect="auto", origin="lower", vmin=0.0, vmax=1.0, cmap="viridis")
    ax.set_xticks(range(len(ratios)), [f"{r:g}" for r in ratios])
    ax.set_yticks(range(len(probes)), [str(t) for t in probes])
    ax.set_xlabel("C / d")
    ax.set_ylabel("probes T")
    ax.set_title(f"Exact recall: matrix-OMP (d={d}, s={s}, {mode})")
    for i in range(len(probes)):
        for j in range(len(ratios)):
            if np.isfinite(grid[i, j]):
                ax.text(j, i, f"{grid[i, j]:.2f}", ha="center", va="center", fontsize=7,
                        color="white" if grid[i, j] < 0.55 else "black")
    fig.colorbar(im, ax=ax, label="exact recall")
    fig.tight_layout()
    path = outdir / f"phase_recall_heatmap_d{d}_s{s}_{mode}.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return [path]


def plot_probe_gain(summary: list[dict], outdir: Path) -> list[Path]:
    """Error vs T at a few C/d values for the largest d and a middle sparsity."""

    outdir.mkdir(parents=True, exist_ok=True)
    rows = _rows(summary, decoder="matrix_omp")
    if not rows:
        return []
    d = max(int(row["d"]) for row in rows)
    mode = "random" if any(row["mode"] == "random" for row in rows) else rows[0]["mode"]
    rows = [row for row in rows if int(row["d"]) == d and row["mode"] == mode]
    sparsities = sorted({int(row["s"]) for row in rows})
    s = 4 if 4 in sparsities else sparsities[len(sparsities) // 2]
    rows = [row for row in rows if int(row["s"]) == s]
    ratios = sorted({float(row["C_over_d"]) for row in rows})
    if len(ratios) > 4:
        idx = np.linspace(0, len(ratios) - 1, 4).round().astype(int)
        ratios = [ratios[i] for i in idx]

    fig, ax = plt.subplots(figsize=(6.2, 4.2))
    for ratio in ratios:
        cell = [row for row in rows if float(row["C_over_d"]) == ratio]
        cell.sort(key=lambda r: int(r["T"]))
        x = [int(row["T"]) for row in cell]
        y = [row["rel_err_mean"] for row in cell]
        ax.plot(x, y, marker="o", linewidth=1.5, label=f"C/d={ratio:g}")
    ax.set_xscale("log", base=2)
    ax.set_xlabel("probes T")
    ax.set_ylabel("relative value error")
    ax.set_title(f"Probe gain (d={d}, s={s}, {mode})")
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8)
    fig.tight_layout()
    path = outdir / f"probe_gain_d{d}_s{s}_{mode}.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return [path]


def make_all(summary: list[dict], outdir: Path) -> list[Path]:
    paths = []
    paths.extend(plot_error_curves(summary, outdir))
    paths.extend(plot_recall_heatmap(summary, outdir))
    paths.extend(plot_probe_gain(summary, outdir))
    return paths
