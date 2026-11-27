"""Jolpica-F1 data: download the CSV database dump once, then extract tidy race tables.

The dump is the free "delayed" tier (non-commercial use, CC BY-NC-SA 4.0). One
download replaces roughly sixteen paginated API calls per race, which is what the
Jolpica maintainers ask for in their rate-limit guide.
"""

from __future__ import annotations

import hashlib
import json
import time
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
DUMP_LIST_URL = "https://api.jolpi.ca/data/dumps/download/"
DUMP_URL = "https://api.jolpi.ca/data/dumps/download/delayed/?dump_type=csv"
API_URL = "https://api.jolpi.ca/ergast/f1"
USER_AGENT = "f1-strategy-montecarlo/0.1 (portfolio project)"
FIRST_SEASON = 2018
TABLES = ("races", "results", "laps", "pitstops")


def _get(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=120) as resp:
        return resp.read()


def download_dump(dest: Path = RAW) -> Path:
    """Download the delayed CSV dump unless it is already cached, and check its hash."""
    dest.mkdir(parents=True, exist_ok=True)
    path = dest / "jolpica-f1-csv.zip"
    meta_path = dest / "dump_meta.json"
    if path.exists() and meta_path.exists():
        return path
    meta = json.loads(_get(DUMP_LIST_URL))["delayed_dumps"]["csv"]
    blob = _get(DUMP_URL)
    digest = hashlib.sha256(blob).hexdigest()
    if digest != meta["file_hash"]:
        raise ValueError(f"dump hash {digest} does not match listed {meta['file_hash']}")
    path.write_bytes(blob)
    meta_path.write_text(json.dumps(meta, indent=2))
    return path


def _seconds(col: pd.Series) -> pd.Series:
    return pd.to_timedelta(col, errors="coerce").dt.total_seconds()


def extract(zip_path: Path, first_season: int = FIRST_SEASON) -> dict[str, pd.DataFrame]:
    """Join the dump's normalised tables into one row per race, result, lap and pit stop."""
    with zipfile.ZipFile(zip_path) as z:
        def read(name, **kw):
            with z.open(f"formula_one_{name}.csv") as f:
                return pd.read_csv(f, **kw)

        season = read("season", usecols=["id", "year"]).rename(columns={"id": "season_id", "year": "season"})
        circuit = read("circuit", usecols=["id", "reference"]).rename(columns={"id": "circuit_id", "reference": "circuit"})
        rnd = read("round", usecols=["id", "circuit_id", "date", "name", "number", "season_id", "is_cancelled"])
        session = read("session", usecols=["id", "round_id", "type", "scheduled_laps"])
        entry = read("sessionentry", usecols=["id", "grid", "laps_completed", "position", "round_entry_id",
                                              "session_id", "detail", "is_classified"])
        rentry = read("roundentry", usecols=["id", "team_driver_id"])
        tdriver = read("teamdriver", usecols=["id", "driver_id", "team_id"])
        driver = read("driver", usecols=["id", "reference", "abbreviation"])
        team = read("team", usecols=["id", "reference"])
        lap = read("lap", usecols=["id", "number", "position", "session_entry_id", "time", "is_deleted"])
        pit = read("pitstop", usecols=["duration", "lap_id", "number", "session_entry_id"])

    rnd = rnd[(rnd["is_cancelled"] == "f") & rnd["number"].notna()].astype({"number": int})
    races = (rnd.rename(columns={"id": "round_id", "number": "round"})
             .merge(season, on="season_id").merge(circuit, on="circuit_id")
             .merge(session[session["type"] == "R"].rename(columns={"id": "session_id"}), on="round_id"))
    races = races[races["season"] >= first_season]
    races["race_id"] = races["season"].astype(str) + "_" + races["round"].astype(str).str.zfill(2)

    who = (rentry.rename(columns={"id": "round_entry_id"})
           .merge(tdriver.rename(columns={"id": "team_driver_id", "team_id": "tid"}), on="team_driver_id")
           .merge(driver.rename(columns={"id": "driver_id", "reference": "driver"}), on="driver_id")
           .merge(team.rename(columns={"id": "tid", "reference": "team"}), on="tid"))
    res = (entry.rename(columns={"id": "session_entry_id"})
           .merge(races[["session_id", "race_id"]], on="session_id")
           .merge(who[["round_entry_id", "driver", "abbreviation", "team"]], on="round_entry_id"))
    res = res.rename(columns={"position": "finish", "detail": "status", "laps_completed": "laps"})
    res["classified"] = res["is_classified"] == "t"

    lap = lap[(lap["is_deleted"] == "f") & lap["number"].notna()]
    lap = lap.merge(res[["session_entry_id", "race_id", "driver"]], on="session_entry_id")
    lap["time_s"] = _seconds(lap["time"])
    laps = lap.rename(columns={"number": "lap"})[["race_id", "driver", "lap", "position", "time_s"]]
    laps = laps.astype({"lap": int}).sort_values(["race_id", "driver", "lap"]).drop_duplicates(["race_id", "driver", "lap"])

    pit = pit.merge(lap[["id", "number"]].rename(columns={"id": "lap_id", "number": "lap"}), on="lap_id")
    pit = pit.merge(res[["session_entry_id", "race_id", "driver"]], on="session_entry_id")
    pit["duration_s"] = _seconds(pit["duration"])
    pitstops = pit.rename(columns={"number": "stop"})[["race_id", "driver", "lap", "stop", "duration_s"]]

    races = races[races["race_id"].isin(laps["race_id"].unique())]
    races = races[["race_id", "season", "round", "name", "date", "circuit", "scheduled_laps"]].sort_values("race_id")
    results = res[["race_id", "driver", "abbreviation", "team", "grid", "finish", "laps", "status", "classified"]]
    return {
        "races": races.reset_index(drop=True),
        "results": results.sort_values(["race_id", "finish"]).reset_index(drop=True),
        "laps": laps.reset_index(drop=True),
        "pitstops": pitstops.sort_values(["race_id", "driver", "lap"]).reset_index(drop=True),
    }


def build(first_season: int = FIRST_SEASON) -> dict[str, pd.DataFrame]:
    tables = extract(download_dump(), first_season)
    PROCESSED.mkdir(parents=True, exist_ok=True)
    for name, df in tables.items():
        df.to_csv(PROCESSED / f"{name}.csv", index=False)
    return tables


def load(folder: Path = PROCESSED) -> dict[str, pd.DataFrame]:
    """Load the processed tables, building them from the dump on first use."""
    if not all((folder / f"{t}.csv").exists() for t in TABLES):
        if folder != PROCESSED:
            raise FileNotFoundError(f"missing processed tables in {folder}")
        return build()
    return {t: pd.read_csv(folder / f"{t}.csv") for t in TABLES}


def fetch_api_laps(season: int, rnd: int, cache: Path = RAW / "api") -> list[dict]:
    """Lap timings for one race from the Ergast-compatible API, cached per page.

    Only used to cross-check the dump. Sleeps 0.5 s between uncached pages to stay
    well under the 4 requests/second burst limit.
    """
    cache.mkdir(parents=True, exist_ok=True)
    rows, offset, total = [], 0, None
    while total is None or offset < total:
        path = cache / f"laps_{season}_{rnd}_{offset}.json"
        if not path.exists():
            path.write_bytes(_get(f"{API_URL}/{season}/{rnd}/laps/?limit=100&offset={offset}"))
            time.sleep(0.5)
        mr = json.loads(path.read_text())["MRData"]
        total = int(mr["total"])
        for race in mr["RaceTable"]["Races"]:
            for lp in race["Laps"]:
                rows += [{"lap": int(lp["number"]), "driver": t["driverId"], "position": int(t["position"]),
                          "time": t["time"]} for t in lp["Timings"]]
        offset += 100
    return rows
