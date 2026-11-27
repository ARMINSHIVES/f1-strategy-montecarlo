"""Build a simulator state from real data and compare 'pit now' with 'stay out'."""

from __future__ import annotations

import numpy as np
import pandas as pd

from f1mc import fit, history, sim


def state_at(df: pd.DataFrame, lap: int, pr: fit.Priors, circuit: str) -> sim.RaceState:
    """The race at the end of `lap`, with the pace model fitted on laps up to `lap` only."""
    now = df[df["lap"] == lap].set_index("driver")
    drivers = list(now.index)
    pace = fit.fit_pace(df, prior=(pr.pace_mean, pr.pace_cov), upto=lap + 1)
    c = pace["c"].reindex(drivers)
    c = c.fillna(c.median()).to_numpy()

    # Offset of the current stint, shrunk towards 0 by its number of laps.
    res = fit.stint_offsets(pace).set_index(["driver", "stint"])
    off = np.zeros(len(drivers))
    for i, (drv, stint) in enumerate(zip(drivers, now["stint"])):
        if (drv, stint) in res.index and not now.loc[drv, "pit_in"]:
            m, size = res.loc[(drv, stint)]
            off[i] = m * size / (size + pace["sigma"] ** 2 / max(pr.stint_sd, 1e-3) ** 2)

    kinds = df.drop_duplicates("lap").set_index("lap")["kind"].sort_index().loc[:lap]
    sc_done = 0
    for k in kinds[::-1]:
        if k != "sc":
            break
        sc_done += 1
    sc_left = max(int(np.median(pr.durations["sc"])) - sc_done, 1) if sc_done else 0

    pit = now["pit_in"].to_numpy()
    return sim.RaceState(
        drivers=drivers, lap=lap, total=int(df["lap"].max()), circuit=circuit,
        cum=now["cum"].to_numpy(), age=np.where(pit, 0, now["age"].to_numpy()),
        stops=now["stint"].to_numpy() + pit, c=c, stint_off=off, f=pace["f"], k=pace["k"],
        sigma=pace["sigma"], ref=float(df["ref"].iloc[0]), sc_left=sc_left,
        vsc_left=int(kinds.iloc[-1] == "vsc"), sc_done=sc_done,
    )


def pit_vs_stay(st: sim.RaceState, pr: fit.Priors, driver: str, n: int, seed: int = 0,
                others: dict | None = None, freeze: bool = False, force_sc=None) -> dict:
    """Summaries for `driver` pitting or not on lap st.lap + 1.

    Both options share a seed (common random numbers), which cuts the noise in
    their difference. freeze=True also rules out any later stop for the driver.
    """
    lap = st.lap + 1
    later = {l: False for l in range(lap + 1, st.total + 1)} if freeze else {}
    out = {}
    for choice in ("pit", "stay"):
        plan = dict(others or {})
        plan[driver] = {lap: choice == "pit", **later}
        pos = sim.simulate(st, pr, n, seed, plan=plan, force_sc=force_sc)
        out[choice] = sim.summarise(pos, st.drivers)
    return out


def setup(tables: dict, race_id: str, stats: dict | None = None):
    """Enriched laps, walk-forward priors and circuit for one race."""
    stats = history.all_stats(tables) if stats is None else stats
    circuit = tables["races"].set_index("race_id").loc[race_id, "circuit"]
    return history.enriched(tables, race_id), history.priors_before(tables, stats, race_id), circuit
