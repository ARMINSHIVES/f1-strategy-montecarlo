"""Figures for the README, written to reports/ as PNG."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

REPORTS = Path(__file__).resolve().parents[2] / "reports"
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600"]  # fixed categorical order
TEXT, MUTED, GRID = "#191919", "#666666", "#e5e5e5"
NAMES = {"max_verstappen": "Verstappen", "hamilton": "Hamilton"}
METHOD_NAMES = {"sim": "Simulator", "running": "Running order", "one_stop": "One-stop rule", "grid": "Grid order"}

plt.rcParams.update({
    "figure.dpi": 130, "axes.edgecolor": MUTED, "axes.labelcolor": TEXT, "text.color": TEXT,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.grid": True, "grid.color": GRID,
    "axes.axisbelow": True, "axes.spines.top": False, "axes.spines.right": False,
    "font.size": 10, "legend.frameon": False, "lines.linewidth": 2,
})


def _save(fig, name: str, out: Path) -> Path:
    out.mkdir(parents=True, exist_ok=True)
    path = out / name
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path


def case_matrix(cs: dict, out: Path = REPORTS) -> Path:
    """Verstappen's win probability for each pair of lap-53 calls (real safety-car length)."""
    m = {(r["ver_pit"], r["ham_pit"]): r for r in cs["matrix_real_length"]}
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    x = np.arange(2)
    for j, (ver_pit, label) in enumerate([(True, "Verstappen pits"), (False, "Verstappen stays out")]):
        vals = [m[(ver_pit, ham)]["ver_win"] for ham in (False, True)]
        se = [m[(ver_pit, ham)]["ver_se"] for ham in (False, True)]
        bars = ax.bar(x + (j - 0.5) * 0.36, vals, 0.34, yerr=[1.96 * s for s in se],
                      color=SERIES[j], label=label, ecolor=MUTED, capsize=3)
        ax.bar_label(bars, [f"{v:.0%}" for v in vals], padding=3, color=TEXT)
    ax.set_xticks(x, ["Hamilton stays out\n(what happened)", "Hamilton pits"])
    ax.set_ylabel("Verstappen win probability")
    ax.set_ylim(0, 1)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))
    ax.legend(loc="upper left")
    ax.set_title(f"Abu Dhabi 2021, lap-53 safety car ({cs['n']:,} sims each)", loc="left")
    return _save(fig, "case_study_matrix.png", out)


def case_positions(cs: dict, out: Path = REPORTS) -> Path:
    """Verstappen's finishing-position distribution, pit vs stay, with Hamilton staying out."""
    m = {(r["ver_pit"], r["ham_pit"]): r for r in cs["matrix_real_length"]}
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    pos = np.arange(1, 6)
    for j, (ver_pit, label) in enumerate([(True, "Pits on lap 53"), (False, "Stays out")]):
        ax.bar(pos + (j - 0.5) * 0.36, m[(ver_pit, False)]["ver_dist"], 0.34, color=SERIES[j], label=label)
    ax.set_xticks(pos, [f"P{p}" for p in pos])
    ax.set_ylabel("Share of simulations")
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))
    ax.legend()
    ax.set_title("Verstappen's finishing position (Hamilton stays out)", loc="left")
    return _save(fig, "case_study_positions.png", out)


def case_sweep(cs: dict, out: Path = REPORTS) -> Path:
    """Win-probability gain from pitting this lap instead of staying out, laps 44-57."""
    sw = pd.DataFrame(cs["sweep"])
    fig, ax = plt.subplots(figsize=(7, 3.8))
    ax.axvspan(52.5, 57.5, color=GRID, alpha=0.7, lw=0)
    for j, (drv, g) in enumerate(sw.groupby("driver", sort=False)):
        gain = g["win_pit"] - g["win_stay"]
        ax.errorbar(g["lap"], gain, yerr=1.96 * np.sqrt(2) * g["se"], color=SERIES[j], marker="o",
                    ms=5, capsize=2, label=NAMES.get(drv, drv))
    ax.axhline(0, color=MUTED, lw=1)
    ax.set_xlabel("Lap of the stop")
    ax.set_ylabel("Win prob. (pit) - win prob. (stay)")
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, decimals=0))
    ax.legend(loc="lower left")
    ax.set_title("Pit now or stay out, lap by lap", loc="left")
    ax.text(55, ax.get_ylim()[0], "safety car", ha="center", va="bottom", color=MUTED)
    return _save(fig, "case_study_sweep.png", out)


def sensitivity(cs: dict, out: Path = REPORTS) -> Path:
    """Verstappen's lap-53 call under steeper assumed tyre degradation."""
    s = pd.DataFrame(cs["sensitivity_k"]).sort_values("k")
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    ax.plot(s["k"], s["ver_win_pit"], marker="o", color=SERIES[0], label="Verstappen pits")
    ax.plot(s["k"], s["ver_win_stay"], marker="o", color=SERIES[1], label="Verstappen stays out")
    ax.set_xlabel("Tyre degradation k (s per lap of tyre age)")
    ax.set_ylabel("Verstappen win probability")
    ax.set_ylim(0, 1)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))
    ax.legend()
    ax.set_title("How much the answer depends on tyre degradation", loc="left")
    return _save(fig, "case_study_sensitivity.png", out)


def backtest_metrics(summary: pd.DataFrame, out: Path = REPORTS) -> Path:
    """Spearman correlation and position MAE by checkpoint, simulator vs baselines."""
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
    cps = sorted(summary["checkpoint"].unique())
    x = np.arange(len(cps))
    for ax, col, label in [(axes[0], "spearman", "Spearman rank correlation (higher is better)"),
                           (axes[1], "mae", "Mean position error (lower is better)")]:
        for j, m in enumerate(METHOD_NAMES):
            v = summary.set_index(["method", "checkpoint"]).loc[m, col].reindex(cps)
            ax.bar(x + (j - 1.5) * 0.2, v, 0.19, color=SERIES[j], label=METHOD_NAMES[m])
        ax.set_xticks(x, [f"{c:.0%} distance" for c in cps])
        ax.set_title(label, loc="left", fontsize=10)
    axes[0].set_ylim(0, 1)
    axes[1].legend(loc="upper right")
    return _save(fig, "backtest_metrics.png", out)


def calibration(cal: dict[str, pd.DataFrame], out: Path = REPORTS) -> Path:
    """Reliability diagram for the win and podium probabilities."""
    fig, ax = plt.subplots(figsize=(4.8, 4.4))
    ax.plot([0, 1], [0, 1], color=MUTED, lw=1, ls="--")
    for j, (kind, c) in enumerate(cal.items()):
        ax.plot(c["pred"], c["obs"], marker="o", ms=6, color=SERIES[j], label=kind)
    ax.set_xlabel("Predicted probability")
    ax.set_ylabel("Observed frequency")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.legend(loc="upper left")
    ax.set_title("Calibration, all checkpoints", loc="left")
    return _save(fig, "calibration.png", out)


def convergence(wins: np.ndarray, out: Path = REPORTS) -> Path:
    """Running estimate of a win probability with its 95% Monte Carlo band."""
    n = np.arange(1, len(wins) + 1)
    p = np.cumsum(wins) / n
    se = np.sqrt(p * (1 - p) / n)
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    ax.fill_between(n, p - 1.96 * se, p + 1.96 * se, color=SERIES[0], alpha=0.2, lw=0, label="95% band")
    ax.plot(n, p, color=SERIES[0], label="running estimate")
    ax.axhline(p[-1], color=MUTED, lw=1, ls="--")
    ax.set_xscale("log")
    ax.set_xlim(100, len(wins))
    lo, hi = (p - 1.96 * se)[99:].min(), (p + 1.96 * se)[99:].max()
    ax.set_ylim(max(0, lo - 0.05), min(1, hi + 0.05))
    ax.set_xlabel("Simulations")
    ax.set_ylabel("Verstappen win probability")
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))
    ax.legend()
    ax.set_title("Monte Carlo convergence (Verstappen pits, Hamilton stays out)", loc="left")
    return _save(fig, "convergence.png", out)
