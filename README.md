# F1 strategy Monte Carlo

Simulates the rest of a Formula 1 race many times from any lap and compares "pit now" with "stay out". For each option it gives the driver's win probability and finishing-position distribution. Every parameter is fitted from real lap and pit-stop data (Jolpica-F1, 2018-2026), using only races before the one being simulated. 100,000 simulations of a race's last six laps take about 3 seconds on a laptop CPU.

The project started from an Instagram post that explains Monte Carlo simulation through Red Bull's pit call under the late safety car at Abu Dhabi 2021. The post says Red Bull ran "six billion" simulations per race in 2025. That figure is the poster's claim and is not checked here.

```text
$ f1mc decide --season 2021 --round 22 --lap 52 --driver VER --sc --final
2021_22 yas_marina, decision for lap 53, 100,000 sims per option
   pit: win 38.0% (+/- 0.3%), mean pos 1.88 | P1 38.0% P2 53.1% P3 7.4% P4 0.1% P5 0.0%
  stay: win 64.6% (+/- 0.3%), mean pos 1.57 | P1 64.6% P2 30.7% P3 3.3% P4 0.0% P5 0.0%
```

That run asks about Verstappen at the end of lap 52, with a safety car starting on lap 53 and no stops after it. Every other car, Hamilton included, follows the pit policy fitted from earlier races. The case study below fixes Hamilton's choice instead, which changes the answer.

## Case study: Abu Dhabi 2021, lap 53

At the end of lap 52, Hamilton led Verstappen by 11.9 s. Hamilton's hard tyres were 38 laps old and Verstappen's were 16. Latifi crashed on lap 53 and the safety car came out. Verstappen pitted for new tyres, Hamilton stayed out, the race restarted for the final lap, and Verstappen passed Hamilton to win.

The simulator starts from the real state at the end of lap 52. The pace model is fitted on laps 1-52 of this race. Everything else (pit loss, safety-car behaviour, overtaking, the pit policy) is fitted on the 80 races before it. The safety car is forced on lap 53 and lasts the five laps it really did. Each of the four combinations of the two drivers' calls was run 100,000 times with the same random numbers (seed 1). The Monte Carlo standard error on each win probability is about 0.1 percentage points.

| Verstappen | Hamilton | Verstappen wins | Hamilton wins |
| --- | --- | --- | --- |
| pits | stays out (what happened) | 27.6% | 70.8% |
| stays out | stays out | 22.9% | 75.7% |
| pits | pits | 15.7% | 83.5% |
| stays out | pits | 81.4% | 18.0% |

![Verstappen win probability for each pair of calls](reports/case_study_matrix.png)

What the model recommends:

- **If Hamilton stays out, Verstappen should pit:** 27.6% against 22.9%. That is what Red Bull did.
- **If Hamilton pits, Verstappen should stay out:** 81.4% against 15.7%. He would then lead on track, and the simulated Hamilton cannot win the place back in the laps left.
- **Hamilton's best reply runs the other way:** pit if Verstappen pits (83.5% against 70.8%), stay out if he stays out (75.7% against 18.0%).

So the best call for each driver is the opposite of the other's. The post describes Red Bull's rule in the same terms: do the opposite of Hamilton. The two calls were made at nearly the same moment, so this is closer to a guessing game than to a decision with a single answer. Solving the 2x2 game from the table gives mixed strategies: Verstappen pits with probability 0.82 and Hamilton pits with probability 0.07. This is derived from the table, not simulated. Mercedes kept Hamilton out, which the model agrees is his better default.

Letting the safety-car length be drawn from the fitted distribution, instead of fixing it at 5 laps, moves each of Verstappen's four win probabilities by at most 1.1 points (to 26.5%, 22.7%, 14.7% and 81.4%). The ordering is the same.

**What the model gets wrong about the real outcome.** Verstappen won, and the model gave the actual pair of calls a 27.6% chance of that. In 62.7% of runs he finishes second.

![Verstappen's finishing position when Hamilton stays out](reports/case_study_positions.png)

There are three reasons the 27.6% is low:

- **Fresh tyres are worth too little.** Jolpica has no tyre compounds, so a new soft and a 38-lap-old hard differ only through the degradation slope k. The slope fitted on this race's laps 1-52 is 0.010 s per lap of tyre age, against a prior mean of 0.027 across earlier races. On the final lap, the model sees a gap of about 0.4 s per lap between the two cars' tyres. The real gap was larger.
- **The restart is generic.** In the simulator every lapped car unlaps before the restart and the field closes up to a fitted typical gap. In the real race only the five lapped cars between Hamilton and Verstappen were let through, which put Verstappen right behind Hamilton for one lap of racing.
- **Overtaking comes from a pooled logistic model.** It is fitted on all green-flag laps from earlier races. It does not know that a car on new softs behind a car on 44-lap-old hards on the last lap is close to a certain pass.

The first reason can be tested by changing k with everything else held fixed (Hamilton stays out):

| Degradation k (s per lap of age) | Verstappen wins if he pits | Verstappen wins if he stays out |
| --- | --- | --- |
| 0.010 (fitted on this race) | 27.6% | 22.9% |
| 0.027 (prior mean) | 52.0% | 36.7% |
| 0.050 | 78.6% | 53.8% |
| 0.080 | 89.2% | 57.4% |

![Sensitivity to tyre degradation](reports/case_study_sensitivity.png)

Pitting is the better call at every k, and the margin grows from 4.7 to 31.8 points. The recommendation holds up. The win probability does not: it depends mostly on a parameter the data can't pin down.

### Lap by lap

The sweep asks the same question from the end of each lap from 43 to 56. Each run is 100,000 simulations, both drivers' calls are made in turn, and everyone else follows the fitted policy. "Stay out" means "not this lap": the driver can still stop later.

![Pit now minus stay out, laps 44-57](reports/case_study_sweep.png)

- **Laps 44-52 (green flag):** a stop costs both drivers. For Verstappen the gap between pitting and staying out goes from -24.8 to -10.1 points, and for Hamilton from -54.1 to -80.8 points. A 22 s green-flag stop is too expensive this late.
- **Lap 53 (safety car):** a stop is cheaper, 17.8 s against 22.0 s, and the field bunches up behind the safety car afterwards. Hamilton's stop costs him 2.2 points; at lap 52 it cost 80.8. Verstappen's costs 11.2 points, because in this sweep Hamilton is not fixed: he follows the fitted policy, and the policy often pits a car on 38-lap-old tyres under a safety car. When Hamilton pits, staying out wins Verstappen the race (81.4% in the table above). This sweep is the "whatever the field usually does" view. The 2x2 table is the head-to-head view.
- **Laps 54-57:** the safety car is already out. Both drivers' real stop or non-stop is in the state, and another stop only loses time.

## Monte Carlo accuracy

The win probability is a binomial proportion. Its standard error is sqrt(p(1-p)/n), so 100,000 runs give about ±0.28 points at the 95% level for p near 0.28. The running estimate for "Verstappen pits, Hamilton stays out" settles inside that band:

![Running estimate with its 95% band](reports/convergence.png)

`tests/test_convergence.py` checks three things:

- The reported standard error matches the formula.
- Two independent 8,000-run estimates agree within 4 standard errors.
- The spread across 20 seeds matches sqrt(p(1-p)/n) at n=500 and at n=2,000, so four times the runs halves the error.

## Backtest

The question here is whether the simulator predicts real finishing orders better than simple rules do. For every race from 2019 to 2026 (171 races), the simulator was stopped at 25%, 50% and 75% of the scheduled distance. Each time it ran 5,000 simulations of the remaining laps. The priors came only from earlier races, and the pace model only from laps already run. The predicted order (mean simulated position) was compared with the real finishing order of the cars still running at that point. There are three baselines:

- **Grid order:** the starting grid.
- **Running order:** the order at the checkpoint.
- **One-stop rule:** the running order after adding one pit loss to every car that has not stopped yet.

| Checkpoint | Method | Spearman | Position MAE | Winner correct |
| --- | --- | --- | --- | --- |
| 25% | Simulator | **0.748** | **2.58** | **66.1%** |
| 25% | Running order | 0.718 | 2.78 | 60.8% |
| 25% | One-stop rule | 0.706 | 2.86 | 58.5% |
| 25% | Grid order | 0.669 | 3.09 | 56.7% |
| 50% | Simulator | **0.816** | **2.02** | 75.4% |
| 50% | Running order | 0.800 | 2.20 | 71.9% |
| 50% | One-stop rule | 0.806 | 2.11 | **77.2%** |
| 50% | Grid order | 0.694 | 2.88 | 59.6% |
| 75% | Simulator | **0.880** | **1.37** | **81.8%** |
| 75% | Running order | 0.875 | 1.42 | 79.4% |
| 75% | One-stop rule | 0.878 | 1.39 | 80.6% |
| 75% | Grid order | 0.718 | 2.66 | 60.0% |

Spearman is the rank correlation between predicted and actual order. Position MAE is the mean absolute error in places. The 75% rows cover 170 races, because one race has no 75% checkpoint in the data.

![Backtest metrics by checkpoint](reports/backtest_metrics.png)

- **Small edge.** The simulator beats every baseline on Spearman and MAE at every checkpoint, but only by a little. Against the running order, the per-season gain is 0.006 to 0.027 in Spearman and 0.03 to 0.22 places in MAE. The simulator has the lower MAE in 56.4% of race-checkpoints and ties in 10%. Most of what predicts the finishing order is the current order.
- **Not always the best winner pick.** At half distance the one-stop rule picks the winner more often (77.2% against 75.4%).
- **Grid order is far behind** once a quarter of the race is run.

The simulator also gives probabilities, which the baselines don't. The Brier score for the winner is 0.529, 0.430 and 0.307 at the three checkpoints, and the log-loss is 1.10, 0.86 and 0.57. A uniform guess over N running cars scores 1 - 1/N (about 0.95) and ln N (about 2.9).

![Calibration of win and podium probabilities](reports/calibration.png)

Calibration is mixed:

- **Podium probabilities** sit close to the diagonal.
- **Mid-range win probabilities are too low.** Cars given a 55% chance won 73% of the time, and cars given 65% won 84%.
- **Low-end win probabilities are too high.** Cars given 15% won 9%.

The model spreads too much probability across challengers who rarely win. A likely cause is the generic overtaking model, which lets a faster car behind pass too easily. The same cause would explain the small edge over the running order.

## Method

**Data** (`data.py`). [DATA.md](DATA.md) covers the source, licence, rate limits and caching.

**Race preparation** (`prep.py`). The data has no race-control messages, so neutralised laps are inferred from lap times. A lap counts as neutralised when the median lap time of the top five is more than 1.15 times the race's typical lap. A neutral period counts as a safety car when the top ten bunch up and as a VSC when the gaps hold. For Abu Dhabi 2021 this finds the VSC on laps 36-37 and the safety car on laps 53-57, as a test checks.

**Lap-time model** (`fit.py`). For driver d on lap l on tyres of age a:

```text
t = c_d + f * l + k * a + s_stint + noise
```

- **Fuel and degradation:** f is the fuel-burn effect per lap and k the degradation per lap of tyre age. They come from a Bayesian linear regression on clean green laps, with driver offsets c_d removed.
- **Prior on f and k:** pooled from earlier races (empirical Bayes), so a short or messy race leans on history.
- **Stint offset:** s_stint is a random offset per stint, drawn from the spread of stint offsets in earlier races. It stands in for the compound the data doesn't record.
- **Noise:** its scale comes from the median absolute deviation of the residuals.

**Other parameters**, all pooled from earlier races:

- **Pit loss:** in-lap plus out-lap time minus the pace model's prediction for those laps, per circuit. The safety-car and VSC losses are fitted as ratios of the green-flag loss.
- **Safety-car and VSC hazard:** per lap, per circuit, with beta-binomial shrinkage toward the global rate.
- **Safety-car behaviour:** how much the field closes up on each safety-car lap, the gap at the restart, and how slow a neutral lap is.
- **Overtaking:** a logistic model of whether a car within 1 s of the car ahead gets past, on the pace difference and a restart flag. Failed attempts set a minimum following gap.
- **Pit policy:** a logistic model on tyre age, race fraction, safety-car and VSC flags, and whether the car has stopped yet. It decides when simulated cars stop, unless a plan forces the call.
- **Retirements:** a per-lap hazard.

**Simulator** (`sim.py`). Every array is (simulations × drivers), and each lap is one vectorised step: start or continue a neutral period, decide stops, draw lap times, close up under a safety car, resolve passes, and draw retirements. "Pit" and "stay out" share the same random numbers (common random numbers), so the difference between them has much less noise than either estimate on its own.

**Walk-forward rule.** `history.priors_before(race)` uses only races dated before the target, and `decide.state_at(lap)` fits the pace model on laps up to that lap only. Neither the case study nor the backtest sees the race it predicts.

## How to run

Python 3.10 or newer, CPU only.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e ".[dev]"

f1mc data                        # downloads the Jolpica CSV dump (15 MB) and builds data/processed/
f1mc decide --season 2021 --round 22 --lap 52 --driver VER --sc --final
f1mc casestudy                   # Abu Dhabi 2021, 100k sims per run, writes reports/
f1mc backtest                    # 2019-2026 walk-forward backtest, writes reports/
pytest                           # 16 tests on four bundled races, no network needed
```

On a laptop, the first command that needs per-race statistics spends a few minutes building them and caches them in `data/processed/race_stats.pkl`. `casestudy` took 9 minutes, most of it in the lap-by-lap sweep. `backtest` took 5 minutes with 3 worker processes at 5,000 simulations per checkpoint. Options:

- `decide`: `--sc` starts a safety car on the next lap, `--final` rules out later stops for the driver, and `--n` and `--seed` set the number of runs and the seed.
- `backtest`: `--n` and `--workers`.

## Project layout

```text
src/f1mc/
  data.py       Jolpica dump download (hash-checked), extraction to four tables, cached API helper
  prep.py       per-race laps: stints, tyre age, pit laps, inferred safety-car and VSC periods
  fit.py        lap-time model, per-race statistics, pooled priors, logistic fits
  history.py    cached statistics for every race, walk-forward priors
  sim.py        vectorised NumPy race simulator
  decide.py     race state at a lap, pit-vs-stay comparison
  casestudy.py  Abu Dhabi 2021 matrix, degradation sensitivity, lap sweep
  backtest.py   walk-forward backtest, baselines, metrics, calibration
  plots.py      report figures
  cli.py        f1mc command
tests/          data extraction, fitting, simulator, Monte Carlo convergence, end-to-end pipeline
reports/        casestudy.json, backtest.json and the figures above
```

## Limitations

- **No tyre compounds.** The latent stint offset and the degradation slope stand in for them. Fresh-tyre advantage is understated, which matters most in late safety-car calls like Abu Dhabi.
- **Neutral periods are inferred from lap times.** The safety car and VSC split is a heuristic. Red flags show up as long neutral periods, and the model has no red-flag tyre change.
- **Restarts are generic.** All lapped cars unlap before the restart, so one-off decisions like Abu Dhabi 2021's partial unlapping are out of reach.
- **Linear degradation.** There is no tyre cliff, so very long stints look better than they are.
- **No weather.** Wet races and races with a switch to intermediates break the lap-time model. They are included in the backtest as they are.
- **No team orders, blue flags or driver-specific overtaking skill.** The overtaking model and the pit policy are fitted on the whole field.
- **Win probabilities are miscalibrated.** They are too low for favourites and too high for long shots (see the calibration plot).
- **The edge over the running order is small.** The simulator is a better tool for comparing two calls under the same random numbers than for predicting the final order.

## Licence

Code: MIT, see [LICENSE](LICENSE). Data: Jolpica-F1, CC BY-NC-SA 4.0, non-commercial; see [DATA.md](DATA.md).
