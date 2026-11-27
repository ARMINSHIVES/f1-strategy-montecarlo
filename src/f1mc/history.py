"""Per-race statistics for every race, cached, and walk-forward priors from them."""

from __future__ import annotations

import pickle
from pathlib import Path

import pandas as pd

from f1mc import data, fit, prep

STATS_CACHE = data.PROCESSED / "race_stats.pkl"


def enriched(tables: dict, race_id: str) -> pd.DataFrame:
    laps, pits = tables["laps"], tables["pitstops"]
    return prep.race_laps(laps[laps["race_id"] == race_id], pits[pits["race_id"] == race_id])


def all_stats(tables: dict, cache: Path | None = STATS_CACHE) -> dict[str, dict]:
    """race_stats() for every race in the tables, keyed by race_id."""
    if cache is not None and cache.exists():
        with open(cache, "rb") as f:
            return pickle.load(f)
    circuit = tables["races"].set_index("race_id")["circuit"]
    res = tables["results"]
    stats = {rid: fit.race_stats(enriched(tables, rid), res[res["race_id"] == rid], circuit[rid])
             for rid in tables["races"]["race_id"]}
    if cache is not None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        with open(cache, "wb") as f:
            pickle.dump(stats, f)
    return stats


def priors_before(tables: dict, stats: dict[str, dict], race_id: str) -> fit.Priors:
    """Priors pooled from races held strictly before race_id."""
    races = tables["races"].set_index("race_id")
    date = races.loc[race_id, "date"]
    earlier = races.index[races["date"] < date]
    return fit.fit_priors([stats[r] for r in earlier if r in stats])
