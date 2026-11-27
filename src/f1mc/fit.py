"""Fit every simulator parameter from lap data.

Two layers:
- race_stats() reduces one finished race to raw ingredients (pit losses, pass
  attempts, safety-car periods, pit decisions, retirements). It only looks at that race.
- fit_priors() pools the ingredients of earlier races into global parameters.
The backtest and case study call fit_priors() on races dated before the target
race, so no parameter sees the race it predicts.

The lap-time model for a driver d on lap l with tyres of age a is
    t = c_d + f * l + k * a + s_stint + noise
where f is the per-lap fuel-burn effect, k is the per-lap tyre degradation and
s_stint a random offset per stint that stands in for the compound (Jolpica
does not record compounds). f and k are fitted by Bayesian linear regression
on green laps, with a prior pooled from earlier races (empirical Bayes).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from f1mc import prep

OUTLIER = 1.07  # green laps slower than this share of the driver's median are dropped
PASS_WINDOW = 1.0  # s; a follower this close at the start of a lap is attempting a pass
MIN_STINT = 5
FINISHED = re.compile(r"^(Finished|\+\d+ Laps?|Lapped)$")
VAGUE = (np.zeros(2), np.eye(2))  # prior used when fitting one finished race on its own


def clean(df: pd.DataFrame, upto: int | None = None) -> pd.DataFrame:
    """Green racing laps usable for the pace model."""
    m = (df["kind"] == "green") & ~df["pit_in"] & ~df["pit_out"] & (df["lap"] > 1)
    if upto is not None:
        m &= df["lap"] < upto
    g = df[m]
    return g[g["time_s"] < OUTLIER * g.groupby("driver")["time_s"].transform("median")]


def fit_pace(df: pd.DataFrame, prior=VAGUE, upto: int | None = None) -> dict:
    """Driver offsets c_d plus posterior (f, k) under a Gaussian prior.

    Driver offsets have a flat prior, so they are removed by demeaning within
    driver; the remaining 2x2 problem combines the data with the prior.
    """
    g = clean(df, upto)
    x = g[["lap", "age"]].to_numpy(float)
    y = g["time_s"].to_numpy(float)
    drv = g["driver"].to_numpy()
    xm = g.groupby("driver")[["lap", "age"]].transform("mean").to_numpy()
    ym = g.groupby("driver")["time_s"].transform("mean").to_numpy()
    xw, yw = x - xm, y - ym
    m0, cov0 = prior
    p0 = np.linalg.inv(cov0)

    sigma = 1.0
    for _ in range(2):  # noise scale from the residuals, then refit with it
        prec = xw.T @ xw / sigma**2 + p0
        cov = np.linalg.inv(prec)
        beta = cov @ (xw.T @ yw / sigma**2 + p0 @ m0)
        resid = yw - xw @ beta
        sigma = max(1.4826 * np.median(np.abs(resid - np.median(resid))), 0.05)

    c = pd.Series(ym - xm @ beta, index=drv).groupby(level=0).first()
    g = g.assign(resid=y - c.loc[drv].to_numpy() - x @ beta)
    return {"f": beta[0], "k": beta[1], "cov": cov, "sigma": sigma, "c": c, "laps": g}


def stint_offsets(fit: dict) -> pd.DataFrame:
    """Mean residual per (driver, stint) with its lap count."""
    return fit["laps"].groupby(["driver", "stint"])["resid"].agg(["mean", "size"]).reset_index()


def _spread(cum_row: pd.Series) -> float:
    row = np.sort(cum_row.dropna().to_numpy())[: prep.SPREAD_POS]
    return float(np.median(np.diff(row))) if len(row) >= 3 else np.nan


def race_stats(df: pd.DataFrame, results: pd.DataFrame, circuit: str) -> dict:
    """Reduce one enriched race (prep.race_laps output) to fitting ingredients."""
    n_laps = int(df["lap"].max())
    fit = fit_pace(df)
    c, f, k = fit["c"], fit["f"], fit["k"]
    by_lap = df.drop_duplicates("lap").set_index("lap")
    kind = by_lap["kind"]
    key = df.set_index(["driver", "lap"])
    cum = df.pivot(index="lap", columns="driver", values="cum")
    pit_in = df.pivot(index="lap", columns="driver", values="pit_in").eq(True)
    pit_out = df.pivot(index="lap", columns="driver", values="pit_out").eq(True)

    def pace(drivers, laps, ages):
        return c.reindex(drivers).to_numpy() + f * np.asarray(laps) + k * np.asarray(ages)

    # Pit losses: in-lap + out-lap minus what those laps would have taken without a stop.
    green_loss, neutral_loss = [], []
    stops = df[df["pit_in"] & (df["lap"] > 1)]
    for d, lap, t_in, age in stops[["driver", "lap", "time_s", "age"]].itertuples(index=False):
        if (d, lap + 1) not in key.index:
            continue
        t_out = key.loc[(d, lap + 1), "time_s"]
        k_in, k_out = kind.get(lap), kind.get(lap + 1)
        if k_in == "green" and k_out == "green" and d in c.index:
            loss = t_in + t_out - pace([d, d], [lap, lap + 1], [age, 1]).sum()
            if 5 < loss < 60:
                green_loss.append(loss)
        elif k_in in ("sc", "vsc"):
            others = df[(df["lap"].isin([lap, lap + 1])) & ~df["pit_in"] & ~df["pit_out"]]
            med = others.groupby("lap")["time_s"].median()
            if len(med) == 2:
                neutral_loss.append((k_in, t_in + t_out - med.sum()))

    # Safety-car periods, exposure and how the field closes up under a safety car.
    per = prep.periods(df)
    per = per[per["start"] > 1]
    neutral = kind.isin(["sc", "vsc"])
    trials = int(sum(1 for lap in kind.index if lap > 1 and not neutral.get(lap - 1, False)))
    shrink, restart_gap = [], []
    for _, p in per[per["kind"] == "sc"].iterrows():
        laps = range(p["start"], p["start"] + p["length"])
        pitted = [d for d in cum.columns if pit_in.loc[p["start"] - 1:laps[-1], d].any()
                  or pit_out.loc[p["start"] - 1:laps[-1] + 1, d].any()]
        sub = cum.drop(columns=pitted)
        for idx, lap in enumerate(laps, 1):
            a, b = _spread(sub.loc[lap - 1]), _spread(sub.loc[lap])
            if a > 0 and b > 0:
                shrink.append((min(idx, 3), b / a))
        if laps[-1] < n_laps:
            restart_gap.append(_spread(cum.loc[laps[-1]]))
    ref = df["ref"].iloc[0]
    front = df[df["position"] <= prep.FRONT].groupby("lap")["time_s"].median()
    factor = {kd: (front[kind == kd] / ref).median() for kd in ("sc", "vsc")}

    # Pass attempts: adjacent cars within PASS_WINDOW at the start of a green lap.
    passes, fail_gaps = [], []
    for lap in kind.index:
        if lap < 3 or kind[lap] not in ("green", "restart"):
            continue
        both = cum.loc[[lap - 1, lap]].dropna(axis=1)
        if both.shape[1] < 2:
            continue
        order = both.loc[lap - 1].sort_values()
        drivers = order.index.to_numpy()
        lead, fol = drivers[:-1], drivers[1:]
        gap0 = np.diff(order.to_numpy())
        busy = (pit_in.loc[lap] | pit_out.loc[lap]).reindex(drivers).to_numpy()
        ok = (gap0 < PASS_WINDOW) & ~busy[:-1] & ~busy[1:]
        if not ok.any():
            continue
        lead, fol = lead[ok], fol[ok]
        ages = df[df["lap"] == lap].set_index("driver")["age"]
        delta = (pace(lead, 0, ages.reindex(lead)) - pace(fol, 0, ages.reindex(fol)))
        end = both.loc[lap]
        gap1 = end.reindex(fol).to_numpy() - end.reindex(lead).to_numpy()
        good = ~np.isnan(delta)
        for dl, g1 in zip(delta[good], gap1[good]):
            passes.append((dl, float(kind[lap] == "restart"), float(g1 < 0)))
            if g1 > 0:
                fail_gaps.append(g1)

    # Pit decisions: one row per driver and lap, from lap 2 to the second-last lap.
    rows = df[(df["lap"] > 1) & (df["lap"] < n_laps)]
    policy_x = policy_features(rows["age"].to_numpy(), rows["lap"].to_numpy() / n_laps,
                               (rows["kind"] == "sc").to_numpy(), (rows["kind"] == "vsc").to_numpy(),
                               (rows["stops_before"] == 0).to_numpy())

    started = results[results["laps"] > 0]
    dnf = int((~started["status"].fillna("").str.match(FINISHED)).sum())

    return {
        "circuit": circuit, "f": f, "k": k, "cov": fit["cov"], "sigma": fit["sigma"],
        "stints": stint_offsets(fit), "green_loss": green_loss, "neutral_loss": neutral_loss,
        "periods": per, "trials": trials, "shrink": shrink, "restart_gap": restart_gap,
        "factor": factor, "passes": passes, "fail_gaps": fail_gaps,
        "policy_x": policy_x, "policy_y": rows["pit_in"].to_numpy(float),
        "dnf": dnf, "driven_laps": int(started["laps"].sum()), "ref": ref,
    }


def policy_features(age, frac_done, sc, vsc, stops0) -> np.ndarray:
    """Design matrix for the logistic pit-stop policy. Inputs broadcast together."""
    a = np.asarray(age, float) / 20
    fd = np.asarray(frac_done, float)
    s0 = np.asarray(stops0, float)
    cols = np.broadcast_arrays(np.ones_like(a), a, a**2, fd, np.asarray(sc, float),
                               np.asarray(vsc, float), s0, s0 * fd, s0 * np.asarray(sc, float))
    return np.stack(cols, axis=-1)


def fit_logistic(x: np.ndarray, y: np.ndarray, l2: float = 1e-3, iters: int = 50) -> np.ndarray:
    """Logistic regression by iteratively reweighted least squares with a small ridge."""
    beta = np.zeros(x.shape[1])
    for _ in range(iters):
        p = 1 / (1 + np.exp(-(x @ beta)))
        w = p * (1 - p) + 1e-9
        h = x.T @ (x * w[:, None]) + l2 * np.eye(x.shape[1])
        step = np.linalg.solve(h, x.T @ (y - p) - l2 * beta)
        beta += step
        if np.max(np.abs(step)) < 1e-8:
            break
    return beta


def _shrunk_rates(counts: pd.Series, trials: pd.Series) -> tuple[pd.Series, float]:
    """Beta-binomial shrinkage of per-circuit rates by method of moments."""
    p = counts.sum() / trials.sum()
    rates = counts / trials
    between = rates.var(ddof=0) - np.mean(p * (1 - p) / trials)
    strength = p * (1 - p) / between - 1 if between > 0 else 1e6
    a, b = p * strength, (1 - p) * strength
    return (counts + a) / (trials + a + b), p


@dataclass
class Priors:
    pace_mean: np.ndarray
    pace_cov: np.ndarray
    sigma: float
    stint_sd: float
    pit_loss: dict[str, float]
    pit_loss_global: float
    neutral_ratio: dict[str, float]
    hazard: dict[str, dict[str, float]]
    hazard_global: dict[str, float]
    durations: dict[str, np.ndarray]
    shrink: np.ndarray  # per safety-car lap index 1, 2, 3+
    restart_gap: float
    factor: dict[str, float]
    pass_beta: np.ndarray
    min_gap: float
    policy_beta: np.ndarray
    dnf_hazard: float
    n_races: int = field(default=0)

    def loss(self, circuit: str) -> float:
        return self.pit_loss.get(circuit, self.pit_loss_global)

    def rate(self, kind: str, circuit: str) -> float:
        return self.hazard[kind].get(circuit, self.hazard_global[kind])


def fit_priors(stats: list[dict]) -> Priors:
    """Pool race_stats() outputs from earlier races into global parameters."""
    fk = np.array([[s["f"], s["k"]] for s in stats])
    se2 = np.array([np.diag(s["cov"]) for s in stats])
    ok = (se2 < 0.05**2).all(axis=1)  # races where both slopes are identified
    w = 1 / se2[ok]
    mean = (fk[ok] * w).sum(0) / w.sum(0)
    tau2 = np.maximum(fk[ok].var(0) - se2[ok].mean(0), 1e-6)

    st = pd.concat([s["stints"].assign(sigma=s["sigma"]) for s in stats])
    st = st[st["size"] >= MIN_STINT]
    stint_sd = float(np.sqrt(max(st["mean"].var() - np.mean(st["sigma"] ** 2 / st["size"]), 0.0)))

    circuits = pd.Series([s["circuit"] for s in stats])
    gl = pd.DataFrame([(s["circuit"], x) for s in stats for x in s["green_loss"]], columns=["circuit", "loss"])
    by_circ = gl.groupby("circuit")["loss"].agg(["median", "size"])
    pit_loss = by_circ.loc[by_circ["size"] >= 3, "median"].to_dict()
    pit_loss_global = float(gl["loss"].median())

    ratios = {"sc": [], "vsc": []}
    for s in stats:
        base = np.median(s["green_loss"]) if len(s["green_loss"]) >= 3 else pit_loss.get(s["circuit"], pit_loss_global)
        for kd, loss in s["neutral_loss"]:
            ratios[kd].append(loss / base)
    neutral_ratio = {kd: float(np.median(v)) for kd, v in ratios.items()}

    per = pd.concat([s["periods"].assign(circuit=s["circuit"]) for s in stats])
    trials = pd.Series([s["trials"] for s in stats]).groupby(circuits).sum()
    hazard, hazard_global = {}, {}
    for kd in ("sc", "vsc"):
        counts = per[per["kind"] == kd].groupby("circuit").size().reindex(trials.index, fill_value=0)
        rates, p = _shrunk_rates(counts, trials)
        hazard[kd], hazard_global[kd] = rates.to_dict(), float(p)
    durations = {kd: per.loc[per["kind"] == kd, "length"].to_numpy(int) for kd in ("sc", "vsc")}

    sh = pd.DataFrame([x for s in stats for x in s["shrink"]], columns=["idx", "ratio"])
    # Few prior races may have no safety car (or none past lap 1); carry the last
    # known index forward, and fall back to no bunching and a 1.4x neutral lap.
    shrink = sh.groupby("idx")["ratio"].median().reindex([1, 2, 3]).astype(float).ffill().fillna(1.0).to_numpy()
    gaps = [g for s in stats for g in s["restart_gap"]]
    restart_gap = float(np.nanmedian(gaps)) if np.isfinite(gaps).any() else 1.0
    factor = {}
    for kd in ("sc", "vsc"):
        v = np.array([s["factor"][kd] for s in stats], float)
        factor[kd] = float(np.nanmedian(v)) if np.isfinite(v).any() else 1.4

    pa = np.array([p for s in stats for p in s["passes"]])
    pass_beta = fit_logistic(np.column_stack([np.ones(len(pa)), pa[:, 0], pa[:, 1]]), pa[:, 2])
    min_gap = float(np.median([g for s in stats for g in s["fail_gaps"]]))

    policy_beta = fit_logistic(np.concatenate([s["policy_x"] for s in stats]),
                               np.concatenate([s["policy_y"] for s in stats]))
    dnf_hazard = sum(s["dnf"] for s in stats) / sum(s["driven_laps"] for s in stats)

    return Priors(mean, np.diag(tau2), float(np.nanmedian([s["sigma"] for s in stats])), stint_sd,
                  pit_loss, pit_loss_global, neutral_ratio, hazard, hazard_global, durations,
                  shrink, restart_gap, factor, pass_beta, min_gap, policy_beta, dnf_hazard, len(stats))
