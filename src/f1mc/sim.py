"""Vectorised Monte Carlo race simulator.

Every array is (n_sims, n_drivers). Each simulated lap:
1. a safety car or VSC may start (per-lap hazard), or a running one continues;
2. each car pits or not: forced by the plan, else by the fitted pit policy;
3. lap times come from the pace model, pit losses are added, and under a
   safety car the field closes up and is bunched at the restart;
4. on green laps, cars within the pass window attempt a pass that succeeds with
   the fitted logistic probability; failed attempts and cars outside the window
   cannot get closer than the fitted minimum gap;
5. cars retire at the fitted per-lap hazard.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from f1mc.fit import PASS_WINDOW, Priors


@dataclass
class RaceState:
    """The race at the end of lap `lap`, plus the race's fitted pace parameters."""

    drivers: list[str]
    lap: int
    total: int
    circuit: str
    cum: np.ndarray  # cumulative race time, s
    age: np.ndarray  # laps on the current tyres
    stops: np.ndarray
    c: np.ndarray  # driver pace offsets, s
    stint_off: np.ndarray  # estimated offset of the current stint, s
    f: float
    k: float
    sigma: float
    ref: float  # typical green lap, s
    sc_left: int = 0  # safety-car laps still to run after `lap`
    vsc_left: int = 0
    sc_done: int = 0  # safety-car laps already run in the current period


def _sigmoid(x):
    return 1 / (1 + np.exp(-x))


def _policy_logit(b, age, fd, sc, vsc, s0):
    """policy_features(...) @ b without building the design matrix (the hot path)."""
    a = age / 20
    return b[0] + a * (b[1] + b[2] * a) + b[3] * fd + b[4] * sc + b[5] * vsc + s0 * (b[6] + b[7] * fd + b[8] * sc)


def simulate(st: RaceState, pr: Priors, n: int, seed: int = 0, plan: dict | None = None,
             force_sc: tuple[int, int | None] | None = None) -> np.ndarray:
    """Finishing positions (1 = win), shape (n, n_drivers).

    plan maps a driver name to {lap: pit?}; laps it does not list follow the
    pit policy. force_sc = (lap, length) starts a safety car on that lap; a
    length of None draws it from the fitted duration distribution.
    """
    rng = np.random.default_rng(seed)
    d = len(st.drivers)
    tile = lambda a: np.tile(np.asarray(a, float), (n, 1))
    cum, age, stops, off = tile(st.cum), tile(st.age), tile(st.stops), tile(st.stint_off)
    base_c = tile(st.c)
    alive = np.ones((n, d), bool)
    out_lap = np.zeros((n, d))
    sc_left = np.full(n, st.sc_left)
    vsc_left = np.full(n, st.vsc_left)
    sc_done = np.full(n, st.sc_done)
    was_sc = np.full(n, st.sc_done > 0)
    loss = pr.loss(st.circuit)
    haz = {kd: pr.rate(kd, st.circuit) for kd in ("sc", "vsc")}
    b0, b1, b2 = pr.pass_beta
    idx = {name: i for i, name in enumerate(st.drivers)}
    plan = {idx[k]: v for k, v in (plan or {}).items()}

    for lap in range(st.lap + 1, st.total + 1):
        if force_sc is not None and lap == force_sc[0]:
            sc_left[:] = force_sc[1] or rng.choice(pr.durations["sc"], n)
            vsc_left[:] = 0
        else:
            free = (sc_left == 0) & (vsc_left == 0)
            new_sc = free & (rng.random(n) < haz["sc"])
            new_vsc = free & ~new_sc & (rng.random(n) < haz["vsc"])
            sc_left[new_sc] = rng.choice(pr.durations["sc"], new_sc.sum())
            vsc_left[new_vsc] = rng.choice(pr.durations["vsc"], new_vsc.sum())
        sc = sc_left > 0
        vsc = (vsc_left > 0) & ~sc
        racing = ~sc & ~vsc
        restart = racing & was_sc

        age_now = age + 1
        pit = rng.random((n, d)) < _sigmoid(_policy_logit(pr.policy_beta, age_now, lap / st.total,
                                                          sc[:, None], vsc[:, None], stops == 0))
        pit |= (stops == 0) & (lap == st.total - 1)  # dry races need two compounds
        for i, laps in plan.items():
            if lap in laps:
                pit[:, i] = laps[lap]
        pit &= alive & (lap < st.total)

        pace = base_c + st.k * age_now + off
        t_green = pace + st.f * lap + st.sigma * rng.standard_normal((n, d)) + pit * loss
        t_sc = st.ref * pr.factor["sc"] + pit * loss * pr.neutral_ratio["sc"]
        t_vsc = st.ref * pr.factor["vsc"] + pit * loss * pr.neutral_ratio["vsc"]
        t = np.where(sc[:, None], t_sc, np.where(vsc[:, None], t_vsc, t_green))

        prev = cum
        if sc.any():
            lead = np.where(alive, cum, np.inf).min(1, keepdims=True)
            shrink = pr.shrink[np.minimum(sc_done + 1, 3) - 1][:, None]
            prev = np.where(sc[:, None] & alive, lead + (cum - lead) * shrink, cum)
        new = prev + t

        if racing.any():
            new = _overtake(prev, new, pace, pit | (out_lap > 0), alive, racing, restart,
                            (b0, b1, b2), pr.min_gap, rng)

        ending = sc & (sc_left == 1) & (lap < st.total)
        if ending.any():
            masked = np.where(alive, new, np.inf)
            rank = masked.argsort(1).argsort(1)
            lead = masked.min(1, keepdims=True)
            new = np.where(ending[:, None] & alive, lead + rank * pr.restart_gap, new)

        cum = np.where(alive, new, cum)
        out_lap = pit.astype(float)
        age = np.where(pit, 0, age_now)
        stops = stops + pit
        off = np.where(pit, pr.stint_sd * rng.standard_normal((n, d)), off)
        retire = alive & (rng.random((n, d)) < pr.dnf_hazard)
        alive &= ~retire
        cum = np.where(retire, 1e9 - lap, cum)  # retired cars rank behind finishers, later retirements first

        sc_done = np.where(sc, sc_done + 1, 0)
        was_sc = sc
        sc_left = np.maximum(sc_left - 1, 0)
        vsc_left = np.maximum(vsc_left - 1, 0)

    return (cum.argsort(1).argsort(1) + 1).astype(np.int8)


def _overtake(prev, new, pace, busy, alive, racing, restart, beta, min_gap, rng):
    """Resolve pass attempts in running order, one adjacent pair at a time."""
    n, d = prev.shape
    order = np.argsort(np.where(alive, prev, np.inf), axis=1)
    # (d, n) layout keeps each running position contiguous for the loop below.
    take = lambda a: np.ascontiguousarray(np.take_along_axis(a, order, 1).T)
    nc, pc, ps, bz, al = take(new), take(prev), take(pace), take(busy), take(alive)
    slot = np.ascontiguousarray(order.T)
    b0, b1, b2 = beta
    base = b0 + b2 * restart
    for p in range(1, d):
        lead, fol = nc[p - 1], nc[p]
        act = racing & al[p - 1] & al[p] & ~bz[p - 1] & ~bz[p]
        attempt = act & (pc[p] - pc[p - 1] < PASS_WINDOW)
        succ = attempt & (rng.random(n) < _sigmoid(base + b1 * (ps[p - 1] - ps[p])))
        nc[p] = np.where(succ, np.minimum(fol, lead - min_gap),
                         np.where(act, np.maximum(fol, lead + min_gap), fol))
        if succ.any():  # swap slots so the next car behind meets the car it now follows
            for arr in (nc, pc, ps, bz, al, slot):
                ahead = arr[p - 1].copy()
                arr[p - 1] = np.where(succ, arr[p], ahead)
                arr[p] = np.where(succ, ahead, arr[p])
    out = np.empty_like(new)
    np.put_along_axis(out, slot.T, nc.T, 1)
    return out


def summarise(pos: np.ndarray, drivers: list[str]) -> dict:
    """Win probability with its Monte Carlo standard error, and the position distribution."""
    n, d = pos.shape
    win = (pos == 1).mean(0)
    dist = np.stack([(pos == k).mean(0) for k in range(1, d + 1)], axis=1)
    return {
        "win": dict(zip(drivers, win)),
        "win_se": dict(zip(drivers, np.sqrt(win * (1 - win) / n))),
        "dist": {drv: dist[i] for i, drv in enumerate(drivers)},
        "mean_pos": dict(zip(drivers, pos.mean(0))),
    }
