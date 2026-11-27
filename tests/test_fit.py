import numpy as np
import pandas as pd

from f1mc import fit


def _synthetic_race(f=-0.06, k=0.04, sigma=0.3, seed=0):
    """Ten drivers, 50 laps, one stop each on a different lap."""
    rng = np.random.default_rng(seed)
    rows = []
    for d in range(10):
        stop = 15 + 2 * d
        for lap in range(1, 51):
            stint = int(lap > stop)
            age = lap - stop if stint else lap
            t = 90 + 0.1 * d + f * lap + k * age + rng.normal(0, sigma)
            rows.append({"driver": f"d{d}", "lap": lap, "age": age, "stint": stint, "time_s": t,
                         "kind": "green", "pit_in": lap == stop, "pit_out": lap == stop + 1})
    return pd.DataFrame(rows)


def test_fit_pace_recovers_fuel_and_degradation():
    r = fit.fit_pace(_synthetic_race())
    se = np.sqrt(np.diag(r["cov"]))
    assert abs(r["f"] - -0.06) < 4 * se[0]
    assert abs(r["k"] - 0.04) < 4 * se[1]
    assert 0.2 < r["sigma"] < 0.4
    assert abs(np.polyfit(np.arange(10), r["c"].to_numpy(), 1)[0] - 0.1) < 0.02  # offsets 0.1 s apart


def test_strong_prior_wins_over_little_data():
    r = fit.fit_pace(_synthetic_race(), prior=(np.array([0.0, 0.1]), np.eye(2) * 1e-8), upto=5)
    assert abs(r["k"] - 0.1) < 1e-3


def test_fit_logistic_recovers_coefficients():
    rng = np.random.default_rng(1)
    x = np.column_stack([np.ones(20_000), rng.normal(size=(20_000, 2))])
    beta = np.array([-1.0, 2.0, -0.5])
    y = rng.random(20_000) < 1 / (1 + np.exp(-x @ beta))
    assert np.allclose(fit.fit_logistic(x, y.astype(float)), beta, atol=0.1)


def test_priors_have_no_missing_values_with_few_races(abu_dhabi):
    _, pr, _ = abu_dhabi
    assert pr.n_races == 3
    assert np.isfinite(pr.shrink).all() and np.isfinite(pr.restart_gap)
    assert all(np.isfinite(v) for v in pr.factor.values())
    assert 15 < pr.loss("yas_marina") < 30
