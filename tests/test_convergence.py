"""The Monte Carlo win estimate behaves like a binomial proportion."""

import numpy as np

from f1mc import sim

FORCE = (53, 5)
PLAN = {"max_verstappen": {53: True, **{l: False for l in range(54, 59)}},
        "hamilton": {l: False for l in range(53, 59)}}


def _wins(st, pr, n, seed):
    pos = sim.simulate(st, pr, n, seed, plan=PLAN, force_sc=FORCE)
    return pos[:, st.drivers.index("max_verstappen")] == 1


def test_standard_error_matches_formula(lap52):
    st, pr = lap52
    s = sim.summarise(sim.simulate(st, pr, 4000, 1, plan=PLAN, force_sc=FORCE), st.drivers)
    p = s["win"]["max_verstappen"]
    assert 0.02 < p < 0.98
    assert np.isclose(s["win_se"]["max_verstappen"], np.sqrt(p * (1 - p) / 4000))


def test_independent_seeds_agree(lap52):
    st, pr = lap52
    a, b = _wins(st, pr, 8000, 11), _wins(st, pr, 8000, 12)
    p = (a.mean() + b.mean()) / 2
    assert abs(a.mean() - b.mean()) < 4 * np.sqrt(2 * p * (1 - p) / 8000)


def test_spread_across_seeds_matches_one_over_root_n(lap52):
    """The seed-to-seed spread matches sqrt(p(1-p)/n) at both sizes, so 4x the sims halves it."""
    st, pr = lap52
    small = np.array([_wins(st, pr, 500, s).mean() for s in range(20)])
    big = np.array([_wins(st, pr, 2000, 100 + s).mean() for s in range(20)])
    p = big.mean()
    for est, n in ((small, 500), (big, 2000)):
        assert 0.55 < est.std(ddof=1) / np.sqrt(p * (1 - p) / n) < 1.6
