# Data

All race data comes from [Jolpica-F1](https://github.com/jolpica/jolpica-f1), the open, community-run successor to the Ergast F1 API. `f1mc data` downloads Jolpica's CSV database dump once to `data/raw/` and writes four tidy tables to `data/processed/`. Neither folder is committed.

## Source

| | |
| --- | --- |
| Provider | Jolpica-F1, <https://github.com/jolpica/jolpica-f1> |
| What is downloaded | The "delayed" CSV database dump, listed at `https://api.jolpi.ca/data/dumps/download/` |
| Licence | CC BY-NC-SA 4.0 (Creative Commons Attribution-NonCommercial-ShareAlike 4.0), per the project's [TERMS.md](https://github.com/jolpica/jolpica-f1/blob/main/TERMS.md) |
| Use here | Non-commercial: a personal portfolio project |
| Snapshot used for the published results | uploaded 2026-11-09, 14,797,488 bytes |
| SHA-256 | `d322ad30ece51acc51c724cfaed02beaaf03193e3ea98d67fd77fc1f5d7160fc` |

The download checks the file's SHA-256 against the hash the dump listing publishes and refuses a mismatch. The dump is refreshed regularly, so a fresh download has a different hash and more races. The code does not pin the snapshot.

**Terms.** TERMS.md says the API is free for non-commercial use, the data is licensed CC BY-NC-SA 4.0, commercial use needs the maintainers' permission, and abuse can get a client blocked. Anything derived from the data here, such as the fitted parameters and the report figures, carries the same licence. The code is MIT.

**Rate limits.** The Jolpica [rate-limit guide](https://github.com/jolpica/jolpica-f1/blob/main/docs/rate_limits.md) sets 4 requests per second (burst) and 500 requests per hour (sustained) for unauthenticated clients, and asks clients to cache results. One race's lap times take about 10 paginated API calls, so 190 races would use most of a day's budget. The dump replaces all of that with two requests: the listing and the file. The only direct API use is `data.fetch_api_laps`, which caches every page under `data/raw/api/` and waits 0.5 s between uncached pages. It sends a generic User-Agent, `f1-strategy-montecarlo/0.1 (portfolio project)`.

**Cross-check against the API.** For Abu Dhabi 2021, `fetch_api_laps(2021, 22)` (10 pages) returned 998 lap rows. The dump has the same 998 driver-lap pairs, with identical positions and lap times (largest difference 1.4e-14 s, which is float rounding).

## Why not FastF1

FastF1 has tyre compounds and race-control messages, which would fix two of the model's weak points (see the README). It was not used because its data comes from Formula 1's own timing service, and FastF1's documentation states no licence for that data. Recent versions also need an F1 TV account for some of it. The terms for publishing results built on it are unclear. Jolpica states its licence outright.

## Tables

`data.extract` joins the dump's normalised tables (`season`, `circuit`, `round`, `session`, `sessionentry`, `roundentry`, `teamdriver`, `driver`, `team`, `lap`, `pitstop`) into four tables. It keeps race sessions from 2018 onwards and drops cancelled rounds and deleted laps.

| Table | Rows | One row per |
| --- | --- | --- |
| `races.csv` | 193 | race: id (`2021_22`), season, round, name, date, circuit, scheduled laps |
| `results.csv` | 3,898 | car in a race: grid, finishing position, laps completed, status, classified flag |
| `laps.csv` | 212,650 | completed lap: driver, lap number, position at the line, lap time in seconds |
| `pitstops.csv` | 6,778 | pit stop: driver, lap, stop number, stationary-plus-lane duration |

Races per season: 2018: 21, 2019: 21, 2020: 17, 2021: 22, 2022: 22, 2023: 22, 2024: 24, 2025: 24, 2026: 20 (to 2026-11-08).

**What the data does not have:**

- tyre compounds;
- safety-car, VSC and red-flag messages;
- weather.

The model infers neutralised laps from lap times (`prep.py`) and stands in for compounds with a random offset per stint (`fit.py`). The README covers what this costs.

2018 is used only to fit priors. The backtest starts in 2019, so every race it predicts has at least a season of earlier races behind it.

## Test fixtures

`tests/fixtures/` holds the four processed tables cut down to 2021 rounds 19-22 (São Paulo, Qatar, Saudi Arabia, Abu Dhabi): 4,311 laps, 185 pit stops, 80 results. They are derived from the same Jolpica dump and carry the same CC BY-NC-SA 4.0 licence. They let `pytest` run offline, in CI, without downloading anything.
