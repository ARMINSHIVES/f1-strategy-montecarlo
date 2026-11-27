import numpy as np

from f1mc import decide, sim


def test_positions_are_a_permutation(lap52):
    st, pr = lap52
    pos = sim.simulate(st, pr, 500, seed=3)
    assert pos.shape == (500, len(st.drivers))
    assert (np.sort(pos, axis=1) == np.arange(1, len(st.drivers) + 1)).all()


def test_same_seed_same_result(lap52):
    st, pr = lap52
    assert (sim.simulate(st, pr, 300, seed=7) == sim.simulate(st, pr, 300, seed=7)).all()
    assert not (sim.simulate(st, pr, 300, seed=7) == sim.simulate(st, pr, 300, seed=8)).all()


def test_plan_is_followed(lap52):
    """Three extra stops in the last six laps must cost Verstappen several places."""
    st, pr = lap52
    i = st.drivers.index("max_verstappen")
    base = sim.simulate(st, pr, 2000, seed=1, plan={"max_verstappen": {l: False for l in range(53, 59)}})
    extra = sim.simulate(st, pr, 2000, seed=1, plan={"max_verstappen": {53: True, 55: True, 57: True}})
    assert extra[:, i].mean() > base[:, i].mean() + 2


def test_leader_is_the_favourite_without_a_safety_car(lap52):
    st, pr = lap52
    s = sim.summarise(sim.simulate(st, pr, 2000, seed=2), st.drivers)
    leader = st.drivers[int(np.argmin(st.cum))]
    assert leader == "hamilton"
    assert s["win"][leader] == max(s["win"].values())
    assert abs(sum(s["win"].values()) - 1) < 1e-9


def test_green_flag_stop_costs_places(lap52):
    st, pr = lap52
    r = decide.pit_vs_stay(st, pr, "perez", 400, seed=5, freeze=True)
    assert r["stay"]["mean_pos"]["perez"] < r["pit"]["mean_pos"]["perez"]
