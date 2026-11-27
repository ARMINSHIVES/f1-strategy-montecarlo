"""f1mc data | decide | casestudy | backtest

  f1mc data                                       download the Jolpica dump and build the tables
  f1mc decide --season 2021 --round 22 --lap 52 --driver VER [--sc] [--n 100000]
  f1mc casestudy                                  Abu Dhabi 2021, writes reports/
  f1mc backtest [--n 5000] [--workers 3]          walk-forward backtest, writes reports/
"""

from __future__ import annotations

import argparse
import json
import sys
import time

import numpy as np

from f1mc import backtest, casestudy, data, decide, history, plots, sim


def _tables():
    if not (data.PROCESSED / "laps.csv").exists():
        sys.exit("no data yet; run `f1mc data` first")
    return data.load()


def cmd_data(args):
    tables = data.build()
    print({k: len(v) for k, v in tables.items()})


def cmd_decide(args):
    tables = _tables()
    race_id = f"{args.season}_{args.round:02d}"
    res = tables["results"].query("race_id == @race_id")
    if res.empty:
        sys.exit(f"no race {race_id} in the data")
    abbr = dict(zip(res["abbreviation"].str.upper(), res["driver"]))
    driver = abbr.get(args.driver.upper(), args.driver)
    df, pr, circuit = decide.setup(tables, race_id)
    st = decide.state_at(df, args.lap, pr, circuit)
    if driver not in st.drivers:
        sys.exit(f"{args.driver} is not running at the end of lap {args.lap}")
    force = (args.lap + 1, None) if args.sc else None
    r = decide.pit_vs_stay(st, pr, driver, args.n, args.seed, freeze=args.final, force_sc=force)
    print(f"{race_id} {circuit}, decision for lap {args.lap + 1}, {args.n:,} sims per option")
    for choice in ("pit", "stay"):
        s = r[choice]
        dist = " ".join(f"P{i + 1} {p:.1%}" for i, p in enumerate(s["dist"][driver][:5]))
        print(f"  {choice:>4}: win {s['win'][driver]:.1%} (+/- {1.96 * s['win_se'][driver]:.1%}), "
              f"mean pos {s['mean_pos'][driver]:.2f} | {dist}")


def cmd_casestudy(args):
    tables = _tables()
    stats = history.all_stats(tables)
    t0 = time.time()
    cs = casestudy.run(tables, stats, n=args.n, seed=args.seed)
    cs["seconds"] = round(time.time() - t0)
    plots.REPORTS.mkdir(exist_ok=True)
    (plots.REPORTS / "casestudy.json").write_text(json.dumps(cs, indent=1))

    # One long run for the convergence figure: Verstappen pits, Hamilton stays out.
    df, pr, circuit = decide.setup(tables, casestudy.RACE, stats)
    st = decide.state_at(df, casestudy.SC_LAP - 1, pr, circuit)
    plan = {casestudy.VER: casestudy._final(casestudy.SC_LAP, st.total, True),
            casestudy.HAM: casestudy._final(casestudy.SC_LAP, st.total, False)}
    pos = sim.simulate(st, pr, args.n, args.seed, plan=plan, force_sc=(casestudy.SC_LAP, casestudy.SC_LEN))
    wins = pos[:, st.drivers.index(casestudy.VER)] == 1
    for f in (plots.case_matrix, plots.case_positions, plots.case_sweep, plots.sensitivity):
        print(f(cs))
    print(plots.convergence(wins))


def cmd_backtest(args):
    t0 = time.time()
    bt = backtest.run(n=args.n, workers=args.workers)
    bt.to_pickle(data.PROCESSED / "backtest.pkl")
    summ = backtest.summary(bt)
    cal = {k: backtest.calibration(bt, k) for k in ("win", "podium")}
    out = {
        "n": args.n, "seconds": round(time.time() - t0), "races": int(bt["race_id"].nunique()),
        "seasons": sorted(int(s) for s in bt["season"].unique()), "rows": len(bt),
        "summary": summ.round(4).to_dict("records"),
        "sim_brier": bt.groupby("checkpoint")["sim_brier"].mean().round(4).to_dict(),
        "sim_logloss": bt.groupby("checkpoint")["sim_logloss"].mean().round(4).to_dict(),
        "calibration": {k: c.round(4).reset_index().to_dict("records") for k, c in cal.items()},
    }
    plots.REPORTS.mkdir(exist_ok=True)
    (plots.REPORTS / "backtest.json").write_text(json.dumps(out, indent=1, default=float))
    print(summ.round(3).to_string(index=False))
    print(plots.backtest_metrics(summ))
    print(plots.calibration(cal))


def main(argv=None):
    p = argparse.ArgumentParser(prog="f1mc", description="F1 pit-strategy Monte Carlo simulator.")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("data", help="download the Jolpica dump and build the tables").set_defaults(fn=cmd_data)

    d = sub.add_parser("decide", help="pit now or stay out, for one driver at one lap")
    d.add_argument("--season", type=int, required=True)
    d.add_argument("--round", type=int, required=True)
    d.add_argument("--lap", type=int, required=True, help="decide at the end of this lap")
    d.add_argument("--driver", required=True, help="abbreviation (VER) or Jolpica driver id")
    d.add_argument("--sc", action="store_true", help="a safety car starts on the next lap")
    d.add_argument("--final", action="store_true", help="no further stops after this decision")
    d.add_argument("--n", type=int, default=100_000)
    d.add_argument("--seed", type=int, default=1)
    d.set_defaults(fn=cmd_decide)

    c = sub.add_parser("casestudy", help="Abu Dhabi 2021 lap-53 safety car")
    c.add_argument("--n", type=int, default=100_000)
    c.add_argument("--seed", type=int, default=1)
    c.set_defaults(fn=cmd_casestudy)

    b = sub.add_parser("backtest", help="walk-forward backtest, 2019 onwards")
    b.add_argument("--n", type=int, default=5_000)
    b.add_argument("--workers", type=int, default=3)
    b.set_defaults(fn=cmd_backtest)

    args = p.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    main()
