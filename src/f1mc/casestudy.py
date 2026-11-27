"""Abu Dhabi 2021: Verstappen and Hamilton at the lap-53 safety car.

The state is the real race at the end of lap 52, with the pace model fitted on
laps 1-52 and every other parameter on the 80 races before it. The safety car
is forced on lap 53, either with a length drawn from the fitted distribution or
with the length it really had (laps 53-57).
"""

from __future__ import annotations

from dataclasses import replace

from f1mc import decide, sim

RACE = "2021_22"
VER, HAM = "max_verstappen", "hamilton"
SC_LAP, SC_LEN = 53, 5
SWEEP = range(44, 58)
K_GRID = (None, 0.027, 0.05, 0.08)  # None = the in-race fit; 0.027 = the pooled prior mean


def _final(lap: int, total: int, pit: bool) -> dict:
    """Pit (or not) on `lap` and make no further stop."""
    return {lap: pit, **{l: False for l in range(lap + 1, total + 1)}}


def matrix(st, pr, n: int, seed: int, sc_len: int | None) -> list[dict]:
    """Win probabilities for all four combinations of the two drivers' lap-53 calls."""
    rows = []
    for ver_pit in (True, False):
        for ham_pit in (True, False):
            plan = {VER: _final(SC_LAP, st.total, ver_pit), HAM: _final(SC_LAP, st.total, ham_pit)}
            pos = sim.simulate(st, pr, n, seed, plan=plan, force_sc=(SC_LAP, sc_len))
            s = sim.summarise(pos, st.drivers)
            rows.append({
                "ver_pit": ver_pit, "ham_pit": ham_pit,
                "ver_win": float(s["win"][VER]), "ham_win": float(s["win"][HAM]),
                "ver_se": float(s["win_se"][VER]),
                "ver_dist": s["dist"][VER][:5].round(4).tolist(),
                "ham_dist": s["dist"][HAM][:5].round(4).tolist(),
            })
    return rows


def sensitivity(st, pr, n: int, seed: int) -> list[dict]:
    """Verstappen's lap-53 call (Hamilton stays out) under steeper tyre degradation.

    The data has no compound labels, so the gap between fresh and 40-lap-old
    tyres comes only from k. This shows how much the answer hinges on it.
    """
    rows = []
    for k in K_GRID:
        s = st if k is None else replace(st, k=k)
        win = {}
        for ver_pit in (True, False):
            plan = {VER: _final(SC_LAP, st.total, ver_pit), HAM: _final(SC_LAP, st.total, False)}
            pos = sim.simulate(s, pr, n, seed, plan=plan, force_sc=(SC_LAP, SC_LEN))
            win[ver_pit] = float((pos[:, st.drivers.index(VER)] == 1).mean())
        rows.append({"k": float(s.k), "ver_win_pit": win[True], "ver_win_stay": win[False]})
    return rows


def sweep(df, pr, circuit, n: int, seed: int) -> list[dict]:
    """Win-probability gain from pitting now instead of staying out, lap by lap.

    'Stay out' only means not this lap: later stops follow the fitted policy.
    The lap-53 row forces the safety car, as it happened; laps after it start
    from the real state, which already includes the safety car and the stops
    made under it.
    """
    rows = []
    for lap in SWEEP:
        st = decide.state_at(df, lap - 1, pr, circuit)
        force = (SC_LAP, None) if lap == SC_LAP else None
        for drv in (VER, HAM):
            r = decide.pit_vs_stay(st, pr, drv, n, seed, force_sc=force)
            rows.append({
                "lap": lap, "driver": drv,
                "win_pit": float(r["pit"]["win"][drv]), "win_stay": float(r["stay"]["win"][drv]),
                "se": float(max(r["pit"]["win_se"][drv], r["stay"]["win_se"][drv])),
            })
    return rows


def run(tables: dict, stats: dict, n: int = 100_000, seed: int = 1, sweep_n: int | None = None) -> dict:
    df, pr, circuit = decide.setup(tables, RACE, stats)
    st = decide.state_at(df, SC_LAP - 1, pr, circuit)
    order = sorted(st.drivers, key=lambda d: st.cum[st.drivers.index(d)])
    gap = st.cum[st.drivers.index(VER)] - st.cum[st.drivers.index(HAM)]
    return {
        "n": n, "seed": seed, "n_prior_races": pr.n_races,
        "state": {
            "lap": st.lap, "leader": order[0], "ver_gap_to_ham": float(gap),
            "ver_age": int(st.age[st.drivers.index(VER)]), "ham_age": int(st.age[st.drivers.index(HAM)]),
            "f": float(st.f), "k": float(st.k), "sigma": float(st.sigma),
        },
        "priors": {
            "pit_loss": float(pr.loss(circuit)), "sc_pit_ratio": float(pr.neutral_ratio["sc"]),
            "sc_hazard": float(pr.rate("sc", circuit)), "stint_sd": float(pr.stint_sd),
            "pass_beta": [float(b) for b in pr.pass_beta],
        },
        "matrix_drawn": matrix(st, pr, n, seed, None),
        "matrix_real_length": matrix(st, pr, n, seed, SC_LEN),
        "sensitivity_k": sensitivity(st, pr, n, seed),
        "sweep": sweep(df, pr, circuit, sweep_n or n, seed),
    }
