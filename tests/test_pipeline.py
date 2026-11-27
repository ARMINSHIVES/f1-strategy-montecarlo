"""Small runs of the case study, the backtest and the plots on the fixture races."""

import numpy as np
import pandas as pd

from f1mc import backtest, casestudy, plots


def test_case_study_and_plots(lap52, tmp_path):
    st, pr = lap52
    rows = casestudy.matrix(st, pr, 400, 1, casestudy.SC_LEN)
    assert len(rows) == 4
    for r in rows:
        assert 0 <= r["ver_win"] + r["ham_win"] <= 1
        assert len(r["ver_dist"]) == 5
    cs = {"n": 400, "matrix_real_length": rows,
          "sensitivity_k": casestudy.sensitivity(st, pr, 200, 1),
          "sweep": [{"lap": 53, "driver": d, "win_pit": 0.3, "win_stay": 0.2, "se": 0.01}
                    for d in (casestudy.VER, casestudy.HAM)]}
    for f in (plots.case_matrix, plots.case_positions, plots.case_sweep, plots.sensitivity):
        assert f(cs, out=tmp_path).stat().st_size > 10_000
    assert plots.convergence(np.random.default_rng(0).random(1000) < 0.3, out=tmp_path).exists()


def test_backtest_race(tables, stats, tmp_path):
    backtest._ctx.update(tables=tables, stats=stats)
    rows = backtest.race("2021_22", n=300)
    assert [r["checkpoint"] for r in rows] == list(backtest.CHECKPOINTS)
    for r in rows:
        assert -1 <= r["sim_spearman"] <= 1 and r["sim_mae"] >= 0
        assert np.isclose(sum(r["p_win"]), 1) and sum(r["y_win"]) == 1
    bt = pd.DataFrame(rows)
    summ = backtest.summary(bt)
    assert set(summ["method"]) == set(backtest.METHODS)
    cal = {k: backtest.calibration(bt, k) for k in ("win", "podium")}
    assert cal["win"]["count"].sum() == bt["n_cars"].sum()
    assert plots.backtest_metrics(summ, out=tmp_path).exists()
    assert plots.calibration(cal, out=tmp_path).exists()
