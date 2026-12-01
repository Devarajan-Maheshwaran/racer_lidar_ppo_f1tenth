# PPO LiDAR Racing on a Custom F1TENTH-Scale Simulator: A Reward-Shaping Post-Mortem

![simulator: custom RacingEnv, not f1tenth_gym](https://img.shields.io/badge/simulator-custom_RacingEnv,_not_f1tenth__gym-8a6d3b.svg) ![Python](https://img.shields.io/badge/Python-3.13.7-3776AB.svg?logo=python&logoColor=white) ![PyTorch](https://img.shields.io/badge/PyTorch-2.14.1%2Bcpu-EE4C2C.svg?logo=pytorch&logoColor=white)
![Gymnasium](https://img.shields.io/badge/Gymnasium-1.4.0-008080.svg) ![Stable-Baselines3](https://img.shields.io/badge/Stable--Baselines3-2.9.2-EE7F2D.svg) ![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)

A curiosity-driven, hobby-scale project: Stable-Baselines3 PPO (`MlpPolicy`, Tanh `[64, 64]` actor and critic, CPU) learns to drive a **custom F1TENTH-scale** (wheelbase `0.33 m`) **2D Gymnasium environment**, `RacingEnv` in `racing_env.py`: a kinematic Ackermann bicycle model in Frenet coordinates `(s, d)` along a closed Catmull-Rom spline, sensed by a 24-ray, 270-degree analytic ray-casting LiDAR (33-dim observation, 2-dim `[steer, accel]` action, `dt = 0.1 s`). This is a lightweight custom Python simulator, **not** the C++/ROS `f1tenth_gym` package: no tire, engine or sensor-noise model, no physical car. Every number below is read off the code or the committed artifacts; missing evidence is called out as missing.

```
  obs (33 floats in [-1, 1]) = [ 24 LiDAR ranges / 8.0 | v / 4.0 | steer / 0.45 | theta_e / pi | d / 1.0 |
                                 kappa(s) / 0.35 | kappa(s + 4 m) / 0.35 | kappa(s + 8 m) / 0.35 | gap / L | (v_opp - v) / 4.0 ]
  obs -> PPO MlpPolicy (33-64-64-Tanh actor -> [steer, accel] in [-1, 1]^2; 33-64-64-Tanh critic) -> a
  a -> RacingEnv.step:  steer <- 0.7 * steer + 0.3 * a[0] * 0.45 rad;  v <- clip(v + a[1] * 2.5 * dt, -0.8, 4.0) m/s
                        (s, d, theta_e) <- Frenet bicycle, dt = 0.1:  ds = v cos(theta_e) dt / max(0.5, 1 - kappa * d),  dd = v sin(theta_e) dt
                        reward v2 (Table 1);  done = lap | abs(d) > 1.0 | collision | 800 steps;  -> next obs
```

## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\Activate.ps1
pip install -r requirements.txt                     # 5 pins; checkpoint provenance and platform notes inside
pytest tests/                                       # 9 unit tests: geometry, LiDAR, hazards, reward probe, termination
python experiment.py exploit                        # v1 vs v2 round-trip arithmetic (no training)
python3 scripts/analyze_committed_rollouts.py       # stdlib-only audit of the committed SVG traces -> JSON + Figure 1
```

## Reward specification (`RacingEnv._reward`, `racing_env.py:412-441`)

Only `v2` was ever trained (`experiment.py:443`, `:499`). There is no velocity term, no per-step survival bonus and no steering penalty; speed pays only through `ds`. `v1` (`:422-430`) used `+4.0 * abs(ds)`, `-2.0` out, `-2.0` collision, zero elsewhere.

| Term (v2) | Weight | Trigger (`racing_env.py:400-410`, `:464-473`) | Terminates | Code |
|---|---|---|---|---|
| progress | `+4.0 * ds` | signed centreline arc advanced this step | no | `:434` |
| lap bonus | `+25.0` | `floor(max(0, s) / L)` increments | yes | `:435` |
| wall proximity | `-1.5` per step | `abs(d) >= 0.88 m` | no | `:436`, `:402` |
| out of track | `-20.0` | `abs(d) > 1.00 m` | yes | `:437`, `:403` |
| collision | `-25.0` | opponent distance `< 0.42 m` (traffic only) | yes | `:438`, `:408` |
| caused contact | `-10.0` | collision **and** `v > v_opp + 0.2` | with collision | `:439`, `:409` |
| reverse | `-2.0` per step | `ds < 0` | no | `:440` |

## Evaluation results, all committed seeds (`artifacts/*.csv`)

Training seeds `11, 22, 33`; three deterministic evaluation seeds (`101, 202, 303`) per checkpoint. Budgets: `30,720` solo steps per seed (PPO rounds the requested 30,000 up to `n_steps = 1024` multiples) and `40,960` cumulative after `+10,240` traffic steps. Caused contacts: 0 in every row.

| Policy | Steps | Completion | Lap time (s) | Wall contacts | Track-limit exits | Overtakes | Reverse steps | Net progress (m) |
|---|---|---|---|---|---|---|---|---|
| Untrained (seed 999 init) | 0 | 0/3 | DNF | 1.00 | 1.00 | 0 | 0 | 17.63 |
| Pure pursuit (scripted) | - | 3/3 | 77.30 | 1.00 | 0.00 | 0 | 0 | 114.75 |
| Solo PPO 11 | 30,720 | 3/3 | 26.90 | 0.00 | 0.00 | 0 | 0 | 114.92 |
| Solo PPO 22 | 30,720 | 3/3 | 26.97 | 0.33 | 0.00 | 0 | 0 | 114.76 |
| Solo PPO 33 | 30,720 | 3/3 | 29.20 | 0.00 | 0.00 | 0 | 0 | 114.92 |
| Traffic PPO 11 | 40,960 | 1/3 | 26.50 | 0.67 | 0.67 | 1.00 | 1.00 | 98.92 |
| Traffic PPO 22 | 40,960 | 3/3 | 26.97 | 1.00 | 0.00 | 1.00 | 0 | 114.89 |
| Traffic PPO 33 | 40,960 | 2/3 | 27.75 | 2.00 | 0.33 | 1.00 | 1.00 | 106.90 |
| Held-out PPO 11 | frozen | 3/3 | 25.40 | 0.00 | 0.00 | 1.00 | 0 | 109.69 |
| Held-out PPO 22 | frozen | 3/3 | 25.80 | 0.00 | 0.00 | 1.00 | 0 | 109.98 |
| **Held-out PPO 33** | frozen | **2/3** | 26.85 | **1.67** | **0.33** | 1.00 | 0.67 | 102.65 |

Columns are means over the three evaluation seeds; lap time over completed laps only.

- Wall contacts count rising edges (`racing_env.py:482-483`), so one continuous scrape is 1; the reward penalty is per step.
- The pure-pursuit baseline is speed-capped at `clip(2.8 / (1 + 5 * abs(kappa)), 1.0, 2.6) m/s` (`experiment.py:57`) while PPO may command `4.0 m/s` with no cornering limit, so lap times are not like-for-like.
- Every PPO DNF (traffic 11 on seed 202, traffic 33 on seed 303, **held-out 33 on seed 202**) is a track-limit exit (`abs(d) > 1.0 m` terminates) after 88-91 m of progress.
- The held-out circuit is a deterministic perturbation of the training control points (`racing_env.py:228-234`), not an independent track. Traffic trained against a `steady` opponent and was evaluated against a `weaver`.

## Reward-shaping post-mortem

**Iteration 1, `v1 -> v2` (sign patch).** `v1` paid `4.0 * abs(ds)`, so reversing over covered track earned as much as new track: a `+0.1 m / -0.1 m` round trip paid `+0.80` and ten round trips `+8.00` for zero net progress. `v2` (`+4.0 * ds`, `-2.0` per reverse step, `-1.5` per step at `abs(d) >= 0.88 m`) turns the same ten round trips into `-20.00` (`python experiment.py exploit`; reproduced without the simulator in `trajectory_audit.json`). This is a property of the formula found by inspection: **no policy was trained under `v1`, and no recording of the oscillation exists in the repo**.

**Iteration 2, what `v2` PPO learned (curvature and threshold surfing).** The committed SVGs embed the per-step `(x, y)` trace of one evaluation rollout each (seed 101). `scripts/analyze_committed_rollouts.py` rebuilds the centreline in pure Python, projects every point into `(s, d)`, and verifies itself against the CSV `distance` column (within `0.002 m` on all four traces; `artifacts/trajectory_audit.json`).

| Rollout (eval seed 101) | Steps | Mean ds/dt | Median chord speed | Mean abs(d) | Max abs(d) | Inside line, all steps | Inside line in corners |
|---|---|---|---|---|---|---|---|
| Pure pursuit baseline | 773 | 1.48 m/s | 1.32 m/s | 0.062 m | 0.886 m | 58% | 62% |
| Solo PPO 11 | 269 | **4.27 m/s** | 4.00 m/s | 0.347 m | **0.875 m** | 71% | 86% |
| Traffic PPO 11 | 265 | **4.33 m/s** | 3.99 m/s | 0.420 m | **0.873 m** | 73% | 87% |
| Held-out PPO 11 | 254 | **4.32 m/s** | 3.99 m/s | 0.412 m | **0.860 m** | 78% | 86% |

Because `ds` is divided by `max(0.5, 1 - kappa * d)`, the inside of a corner (`kappa * d > 0`) earns more centreline progress per metre driven, up to 2x at the floor, and the track reaches `abs(kappa) = 3.05`. With no grip cap the policy takes that line at `v = 4.0 m/s` (median chord speed 3.99-4.00, mean 3.85-3.89): **4.27-4.33 m/s of centreline progress, `ds/dt > 4.0` on 64-69% of steps**, inside line on 71-78% of steps (86-87% where `abs(kappa) >= 0.05`). The `-1.5` wall penalty is a step function, so the optimum is `abs(d) -> 0.88` from below: the laps peak at **0.875, 0.873 and 0.860 m, 5-20 mm shy of the cliff**, with 0 track-limit exits. The reconstructed `v2` reward of the solo lap is 484.9, of which progress is 459.9 (94.8% of the gross positive). The same behaviour spilling 0.12 m further is the plausible reading of held-out seed 33's DNF on eval seed 202 (88.2 m, one track-limit exit, 2 wall contacts), but that episode's trace is not among the committed SVGs, so that link is an inference, not a measurement.

![Frenet lateral offset and progress rate](docs/assets/frenet_boundary_surfing.svg)
*Figure 1: `abs(d)` against the 0.88 m penalty trigger and the 1.00 m boundary (top), and `ds/dt` against the 4.0 m/s cap and the chord speed (bottom), reconstructed from the four committed SVGs (eval seed 101).*

![Solo PPO lap](artifacts/solo_trajectory.svg)
*Figure 2: recorded solo lap, seed 11 (`artifacts/solo_trajectory.svg`, 26.9 s).*

![Traffic lap](artifacts/traffic_trajectory.svg)
*Figure 3: recorded traffic lap, seed 11 against the weaver (`artifacts/traffic_trajectory.svg`, 26.5 s).*

![Held-out lap](artifacts/heldout_trajectory.svg)
*Figure 4: the same checkpoint on the perturbed held-out circuit (`artifacts/heldout_trajectory.svg`, 25.4 s).*

![Track and baseline](artifacts/preview.svg)
*Figure 5: the circuit (`artifacts/preview.svg`) with the pure-pursuit baseline's path.*

**What the artifacts do not contain:** any training-time log (no TensorBoard or Monitor files; `tensorboard_log = None` in all six checkpoints), per-step reward or speed telemetry (`rollout()` discards `info["reward_terms"]`, `experiment.py:85`), GIF/MP4 recordings, or any `v1`-trained checkpoint. Per-step evidence is one lap per checkpoint; the rest is episode summaries.

## Next steps: fixing the simulator and specification loopholes

Each item removes a gap the audit found instead of re-tuning a weight. None is implemented here.

- **Remove the Frenet denominator reward boost and the step cliff.** Score progress by Euclidean chord projection (or clamp the $1 / (1 - \kappa d)$ multiplier at 1.0) so hugging the inside wall does not inflate synthetic metres travelled, and replace the discontinuous $|d| \ge 0.88\ \text{m}$ penalty with a smooth quadratic barrier $c \cdot \max(0, |d| - d_{\text{safe}})^2$.
- **Add a friction-circle tire grip bound.** Enforce $v^2 |\kappa_{\text{path}}| \le \mu g$ so hairpins cannot be taken flat-out at `MAX_SPEED = 4.0 m/s`; the policy then has to learn braking-zone entry and apex speed, and the inside line stops being free.
- **Enforce offset-wall geometric validity ($|\kappa| < 1 / w_{\text{half}}$).** Constrain spline generation so $|\kappa|$ stays below $1.0\ \text{m}^{-1}$ for a `1.0 m` half-width: today 30 of 738 samples (4.1%) exceed it, the inner wall self-intersects and adjacent-ribbon walls bleed into the LiDAR. Extend `tests/test_racing_env.py` to check both offset walls, not only the centreline.
- **Decouple hard safety constraints from scalar reward tuning.** Re-weighting penalties after each new exploit relocates the exploit (Goodhart's law). Separate task progress from safety invariants with pre-execution kinematic or time-to-collision filters, control barrier functions, or formal temporal-logic monitors (for example SELP-style LTL verification, <https://lt-asset.github.io/selp/>), so "stay inside the envelope" and "respect the grip limit" are checked, not priced.

MIT license (`LICENSE`).
