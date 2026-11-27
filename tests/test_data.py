import zipfile

import pandas as pd

from f1mc import data, prep


def _write(z, name, rows):
    z.writestr(f"formula_one_{name}.csv", pd.DataFrame(rows).to_csv(index=False))


def test_extract_joins_the_dump_tables(tmp_path):
    path = tmp_path / "dump.zip"
    with zipfile.ZipFile(path, "w") as z:
        _write(z, "season", [{"id": 1, "year": 2021}])
        _write(z, "circuit", [{"id": 1, "reference": "yas_marina"}])
        _write(z, "round", [
            {"id": 1, "circuit_id": 1, "date": "2021-12-12", "name": "Abu Dhabi", "number": 22,
             "season_id": 1, "is_cancelled": "f"},
            {"id": 2, "circuit_id": 1, "date": "2021-12-19", "name": "Cancelled", "number": 23,
             "season_id": 1, "is_cancelled": "t"},
        ])
        _write(z, "session", [{"id": 10, "round_id": 1, "type": "R", "scheduled_laps": 58},
                              {"id": 11, "round_id": 1, "type": "Q1", "scheduled_laps": None}])
        _write(z, "sessionentry", [
            {"id": 100, "grid": 2, "laps_completed": 2, "position": 1, "round_entry_id": 1000,
             "session_id": 10, "detail": "Finished", "is_classified": "t"},
            {"id": 101, "grid": 1, "laps_completed": 2, "position": 2, "round_entry_id": 1001,
             "session_id": 10, "detail": "Finished", "is_classified": "t"},
        ])
        _write(z, "roundentry", [{"id": 1000, "team_driver_id": 1}, {"id": 1001, "team_driver_id": 2}])
        _write(z, "teamdriver", [{"id": 1, "driver_id": 1, "team_id": 1}, {"id": 2, "driver_id": 2, "team_id": 2}])
        _write(z, "driver", [{"id": 1, "reference": "max_verstappen", "abbreviation": "VER"},
                             {"id": 2, "reference": "hamilton", "abbreviation": "HAM"}])
        _write(z, "team", [{"id": 1, "reference": "red_bull"}, {"id": 2, "reference": "mercedes"}])
        lap = [(1, 1, 2, 100, "0 days 00:01:30.500000", "f"), (2, 2, 1, 100, "0 days 00:01:29", "f"),
               (3, 1, 1, 101, "0 days 00:01:30", "f"), (4, 2, 2, 101, "0 days 00:01:52", "f"),
               (5, 2, 2, 101, "0 days 00:09:00", "t")]
        _write(z, "lap", [dict(zip(["id", "number", "position", "session_entry_id", "time", "is_deleted"], r))
                          for r in lap])
        _write(z, "pitstop", [{"duration": "0 days 00:00:21.5", "lap_id": 4, "number": 1, "session_entry_id": 101}])

    t = data.extract(path, first_season=2018)
    assert t["races"][["race_id", "circuit", "scheduled_laps"]].values.tolist() == [["2021_22", "yas_marina", 58]]
    assert t["results"]["driver"].tolist() == ["max_verstappen", "hamilton"]
    assert sorted(t["laps"]["time_s"]) == [89.0, 90.0, 90.5, 112.0]  # the deleted lap is dropped
    assert t["pitstops"][["driver", "lap", "duration_s"]].values.tolist() == [["hamilton", 2, 21.5]]


def test_abu_dhabi_neutral_periods(abu_dhabi):
    """The lap 36-37 virtual safety car and the lap 53-57 safety car."""
    df, _, _ = abu_dhabi
    assert prep.periods(df).values.tolist() == [["vsc", 36, 2], ["sc", 53, 5]]
