"""Walk-forward backtest: predict the finishing order from 25%, 50% and 75% distance.

For each race the priors use only earlier races and the pace model only the
laps run so far. The race length is the scheduled one, so a shortened race
does not leak its length. Each prediction is compared with the real result
among the cars still running at the checkpoint, against three baselines:

- grid: starting order (pit-lane starts at the back);
- running: the order at the checkpoint;
- one-stop: the running order after adding one pit loss to every car that has
  not stopped yet, the usual mid-race rule of thumb for a one-stop race.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace

import numpy as np
import pandas as pd

from f1mc import data, decide, history, sim

CHECKPOINTS = (0.25, 0.5, 0.75)
FIRST_SEASON = 2019  # 2018 is only used for priors
METHODS = ("sim", "running", "one_stop", "grid")

_ctx: dict = {}


def _init():
    _ctx["tables"] = data.load()
    _ctx["stats"] = history.all_stats(_ctx["tables"])


def _spearman(a, b) -> float:
    return float(np.corrcoef(pd.Series(a).rank(), pd.Series(b).rank())[0, 1])


def race(race_id: str, n: int, seed: int = 0) -> list[dict]:
    """One row per checkpoint: per-method metrics plus the sim's win and podium probabilities."""
    tables, stats = _ctx["tables"], _ctx["stats"]
    df, pr, circuit = decide.setup(tables, race_id, stats)
    if df.empty:
        return []
    info = tables["races"].set_index("race_id").loc[race_id]
    res = tables["results"].query("race_id == @race_id").set_index("driver")
    total = int(info["scheduled_laps"]) if pd.notna(info["scheduled_laps"]) else int(df["lap"].max())
    rows = []
    for frac in CHECKPOINTS:
        lap = int(round(frac * total))
        if lap >= df["lap"].max():
            continue
        st = replace(decide.state_at(df, lap, pr, circuit), total=total)
        drv = [d for d in st.drivers if d in res.index]
        keep = np.array([d in res.index for d in st.drivers])
        actual = res.loc[drv, "finish"].rank(method="first").to_numpy()

        pos = sim.simulate(st, pr, n, seed)[:, keep]
        rank_in = pos.argsort(1).argsort(1) + 1  # re-ranked among the kept cars
        win = (rank_in == 1).mean(0)
        podium = (rank_in <= 3).mean(0)
        grid = res.loc[drv, "grid"].replace(0, np.inf).to_numpy()
        cum = st.cum[keep]
        preds = {
            "sim": rank_in.mean(0),
            "running": cum,
            "one_stop": cum + pr.loss(circuit) * (st.stops[keep] == 0),
            "grid": grid,
        }
        row = {"race_id": race_id, "season": int(info["season"]), "checkpoint": frac,
               "lap": lap, "n_cars": len(drv)}
        for m, p in preds.items():
            r = pd.Series(p).rank(method="first").to_numpy()
            row[f"{m}_spearman"] = _spearman(r, actual)
            row[f"{m}_mae"] = float(np.abs(r - actual).mean())
            row[f"{m}_winner"] = bool(actual[np.argmin(r)] == 1)
        y = actual == 1
        row["sim_brier"] = float(((win - y) ** 2).sum())
        row["sim_logloss"] = float(-np.log(max(win[y][0], 1e-4)))
        row["p_win"], row["y_win"] = win.round(5).tolist(), y.tolist()
        row["p_podium"], row["y_podium"] = podium.round(5).tolist(), (actual <= 3).tolist()
        rows.append(row)
    return rows


def run(n: int = 5_000, workers: int = 4, seasons: tuple[int, int] = (FIRST_SEASON, 9999)) -> pd.DataFrame:
    """Backtest every race in `seasons`, `workers` races at a time."""
    races = data.load()["races"]
    ids = races.loc[races["season"].between(*seasons), "race_id"].tolist()
    with ProcessPoolExecutor(workers, initializer=_init) as ex:
        out = ex.map(race, ids, [n] * len(ids))
        return pd.DataFrame([row for rows in out for row in rows])


def summary(bt: pd.DataFrame) -> pd.DataFrame:
    """Mean of each metric by checkpoint and method."""
    recs = []
    for cp, g in bt.groupby("checkpoint"):
        for m in METHODS:
            recs.append({"checkpoint": cp, "method": m, "spearman": g[f"{m}_spearman"].mean(),
                         "mae": g[f"{m}_mae"].mean(), "winner": g[f"{m}_winner"].mean(),
                         "races": len(g)})
    return pd.DataFrame(recs)


def calibration(bt: pd.DataFrame, kind: str = "win", bins: int = 10) -> pd.DataFrame:
    """Predicted vs observed frequency in equal-width probability bins."""
    p = np.concatenate(bt[f"p_{kind}"].to_list())
    y = np.concatenate(bt[f"y_{kind}"].to_list()).astype(float)
    b = np.minimum((p * bins).astype(int), bins - 1)
    g = pd.DataFrame({"b": b, "p": p, "y": y}).groupby("b")
    return pd.DataFrame({"pred": g["p"].mean(), "obs": g["y"].mean(), "count": g.size()})
