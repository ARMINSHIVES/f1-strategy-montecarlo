"""Per-race lap table: cumulative time, stints, tyre age, pit laps and neutralised laps.

Jolpica has no race-control messages, so safety-car and VSC laps are inferred from
lap times: a lap is neutralised when the median lap time of the top FRONT
positions is more than NEUTRAL_RATIO times the race's typical value. The front
is used, not the whole field, because lapped cars allowed to unlap run at racing
speed under a safety car. A neutralised period is a safety car (or red flag)
when it bunches the top of the field and a VSC when gaps hold.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

NEUTRAL_RATIO = 1.15
SC_BUNCHING = 0.5  # median gap in the top SPREAD_POS must shrink below this share
SPREAD_POS = 10
FRONT = 5


def race_laps(laps: pd.DataFrame, pitstops: pd.DataFrame) -> pd.DataFrame:
    """Enrich one race's laps. Both inputs are already filtered to the race."""
    df = laps.sort_values(["driver", "lap"]).reset_index(drop=True)
    df = df[df["time_s"].notna()].copy()
    df["cum"] = df.groupby("driver")["time_s"].cumsum()

    pit_laps = set(zip(pitstops["driver"], pitstops["lap"].astype(int)))
    df["pit_in"] = [(d, l) in pit_laps for d, l in zip(df["driver"], df["lap"])]
    df["pit_out"] = df.groupby("driver")["pit_in"].shift(1, fill_value=False)
    df["stint"] = df.groupby("driver")["pit_out"].cumsum()
    df["age"] = df.groupby(["driver", "stint"]).cumcount() + 1
    df["stops_before"] = df["stint"]

    med = df[df["position"] <= FRONT].groupby("lap")["time_s"].median()
    ref = med[med.index > 1].median()
    neutral = (med > NEUTRAL_RATIO * ref) & (med.index > 1)
    kind = pd.Series("green", index=med.index)
    kind[med.index == 1] = "start"

    pos = df.pivot(index="lap", columns="driver", values="cum")
    laps_idx = list(med.index)
    i = 0
    while i < len(laps_idx):
        if not neutral.iloc[i]:
            i += 1
            continue
        j = i
        while j + 1 < len(laps_idx) and neutral.iloc[j + 1]:
            j += 1
        before, last = laps_idx[i] - 1, laps_idx[j]
        span = df[(df["lap"] >= before) & (df["lap"] <= last + 1)]
        pitted = span.loc[span["pit_in"] | span["pit_out"], "driver"].unique()
        kind.loc[laps_idx[i]:last] = "sc" if _bunched(pos.drop(columns=pitted), before, last) else "vsc"
        if j + 1 < len(laps_idx) and kind.iloc[j + 1] == "green":
            kind.iloc[j + 1] = "restart"
        i = j + 1

    df["kind"] = df["lap"].map(kind)
    df["ref"] = ref
    return df


def _bunched(pos: pd.DataFrame, before: int, last: int) -> bool:
    def spread(lap):
        if lap not in pos.index:
            return np.nan
        row = np.sort(pos.loc[lap].dropna().to_numpy())[:SPREAD_POS]
        if len(row) < 3:
            return np.nan
        return np.median(np.diff(row))

    # Measure on the lap after the period: a safety car leaves the field bunched
    # through the restart, while gaps that only look shrunk mid-VSC recover.
    start, end = spread(before), spread(last + 1)
    if np.isnan(end):
        end = spread(last)
    if np.isnan(start) or np.isnan(end) or start <= 0:
        return True
    return end < SC_BUNCHING * start


def periods(df: pd.DataFrame) -> pd.DataFrame:
    """One row per neutralised period: kind, first lap and length in laps."""
    kinds = df.drop_duplicates("lap").set_index("lap")["kind"].sort_index()
    rows, prev = [], None
    for lap, k in kinds.items():
        if k in ("sc", "vsc"):
            if prev == k:
                rows[-1]["length"] += 1
            else:
                rows.append({"kind": k, "start": int(lap), "length": 1})
        prev = k
    return pd.DataFrame(rows, columns=["kind", "start", "length"])
