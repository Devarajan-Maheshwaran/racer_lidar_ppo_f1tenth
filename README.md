# racer-lidar-ppo-f1tenth

![Python](https://img.shields.io/badge/Python-3.13-3776AB.svg?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.14-EE4C2C.svg?logo=pytorch&logoColor=white)
![Gymnasium](https://img.shields.io/badge/Gymnasium-1.4-008080.svg)
![Stable-Baselines3](https://img.shields.io/badge/Stable--Baselines3-2.9-EE7F2D.svg)
![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)

*Trajectory audit, baseline comparison, and kinematic boundary-surfing post-mortem in a custom 2D Frenet-Ackermann simulator.*

I built a lightweight 2D simulator (`racing_env.py`) to test PPO against a Pure Pursuit baseline on a closed spline circuit, then audited the saved rollout traces to see what the policy actually learned. The audit shows the trained PPO policy did not learn tire-slip physics (the simulator has none to learn); it exploited the `1 / (1 - kappa * d)` term of the Frenet progress equation to reach 4.33 m/s of centerline progress on a 4.0 m/s speed cap, while boundary-surfing just inside the 0.88 m wall-penalty trigger (peak `|d|` = 0.873 m in the traffic rollout, 0.875 m solo). Every metric below is recomputed from the committed traces by a standard-library-only script.

## The simulator

**Kinematic model.** Ackermann bicycle, forward Euler at `dt = 0.1 s`: steering is low-pass filtered toward `a[0] * 0.45 rad` (`0.7 / 0.3`), speed integrates `a[1] * 2.5 m/s^2` and is clamped to `[-0.8, 4.0] m/s`, yaw rate is `v * tan(delta) / L` with `L = 0.33 m`. There is no tire model, slip, friction circle or load transfer; the model is purely kinematic.

**Frenet frame.** The state is `(s, d, theta_e)`: arc length along a closed Catmull-Rom centreline (41 control points, 738 samples, 114.64 m lap), lateral offset from it, and heading error against its tangent. Progress is integrated as

```
ds/dt       = v * cos(theta_e) / max(0.5, 1 - kappa(s) * d)
dd/dt       = v * sin(theta_e)
dtheta_e/dt = v * tan(delta) / L - kappa(s) * ds/dt
```

where `kappa(s)` is the signed centreline curvature. The denominator is the standard Frenet transformation; the `max(0.5, ...)` floor caps the progress multiplier at 2x. The track reaches `|kappa| = 3.05`, and 38.8% of its samples exceed `|kappa| = 0.35`, the value at which the curvature channels of the observation saturate.

**Observation and action.** 33 floats in `[-1, 1]`: 24 LiDAR rays over 270 degrees (`8.0 m` max range, normalized by 8.0), computed by exact ray/segment intersection against both wall polylines; speed `/ 4.0`; steering `/ 0.45`; heading error `/ pi`; lateral offset `/ 1.0`; centreline curvature at `s`, `s + 4 m` and `s + 8 m`, each `clip(kappa / 0.35)`; with traffic, opponent gap `/ L` and relative speed `/ 4.0`. The action is `[steering, acceleration]`, both in `[-1, 1]`. The previous action is not part of the observation.

**Boundaries and reward (`v2`).** Track half-width `1.0 m`. A per-step `-1.5` penalty applies when `|d| >= 0.88 m` (it does not terminate); `|d| > 1.00 m` terminates with `-20.0`; completing a lap terminates with `+25.0`; progress pays `+4.0 * ds` per step; reversing costs `-2.0` per step; with traffic, a collision within `0.42 m` terminates with `-25.0`, plus `-10.0` if the ego is more than `0.2 m/s` faster than the opponent. Episodes truncate at 800 steps. There is no velocity term and no survival bonus.

**Policy.** Stable-Baselines3 PPO, `MlpPolicy`, Tanh `[64, 64]` actor and critic, `lr = 3e-4`, `n_steps = 1024`, `batch = 64`, 10 epochs, `gamma = 0.99`, `gae_lambda = 0.95`, `clip = 0.2`, CPU. Three seeds (`11, 22, 33`) trained for 30,720 solo steps each (PPO rounds the requested 30,000 up to a multiple of `n_steps`), then `+10,240` steps with a `steady` opponent; evaluation uses three fixed seeds (`101, 202, 303`) and a `weaver` opponent. Checkpoints are in `artifacts/`.

## Results: Pure Pursuit vs. PPO, evaluation seed 101

The four committed trajectory SVGs embed the per-step `(x, y)` position of one recorded lap each. `scripts/analyze_committed_rollouts.py` rebuilds the centreline, projects every point into `(s, d)`, and checks itself against the CSV `distance` column (agreement within 0.002 m on all four laps).

| Policy | Environment condition | Steps | Mean speed `v` (m/s) | Mean progress `ds/dt` (m/s) | Peak lateral `|d|` (m) | Inside-corner bias |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Pure Pursuit | Solo track, scripted baseline | 773 | 1.49 | 1.48 | 0.886 | 61.5% |
| PPO (`v2`, seed 11) | Solo track | 269 | 3.89 | 4.27 | 0.875 | 85.9% |
| PPO (`v2`, seed 11) | Traffic, weaver opponent | 265 | 3.87 | 4.33 | 0.873 | 86.6% |
| PPO (`v2`, seed 11) | Held-out curvature | 254 | 3.85 | 4.32 | 0.860 | 85.5% |

Mean speed is the reconstructed chord speed `|dP| / dt` (the environment's own speed is not logged); medians are 1.32, 4.00, 3.99 and 3.99 m/s, so the PPO laps sit at the 4.0 m/s cap throughout. Inside-corner bias is the share of steps with `sign(d) = sign(kappa)` among steps where `|kappa| >= 0.05` (636, 184, 186 and 179 steps). The Pure Pursuit baseline is speed-capped at `clip(2.8 / (1 + 5 |kappa|), 1.0, 2.6) m/s`, so its lap time is not a like-for-like reference. Unrounded values: `artifacts/trajectory_audit.json`.

![Frenet lateral offset and progress rate](docs/assets/frenet_boundary_surfing.svg)

*Top: `|d|` along the lap against the 0.88 m penalty trigger and the 1.00 m boundary. Bottom: `ds/dt` against the 4.0 m/s cap and the chord speed. Reconstructed from the four committed SVGs, evaluation seed 101.*

| Solo lap, 26.9 s | Traffic lap, 26.5 s | Held-out lap, 25.4 s |
| :---: | :---: | :---: |
| ![Solo](artifacts/solo_trajectory.svg) | ![Traffic](artifacts/traffic_trajectory.svg) | ![Held-out](artifacts/heldout_trajectory.svg) |

Episode-level summary over evaluation seeds 101, 202, 303 (`artifacts/*.csv`; means over three seeds, lap time over completed laps; caused contacts are 0 in every row):

| Policy | Train steps | Completions | Lap time (s) | Wall contacts | Off-track exits | Net progress (m) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Untrained | 0 | 0/3 | DNF | 1.00 | 1.00 | 17.63 |
| Pure Pursuit | - | 3/3 | 77.30 | 1.00 | 0.00 | 114.75 |
| Solo PPO (seed 11) | 30,720 | 3/3 | 26.90 | 0.00 | 0.00 | 114.92 |
| Solo PPO (seed 22) | 30,720 | 3/3 | 26.97 | 0.33 | 0.00 | 114.76 |
| Solo PPO (seed 33) | 30,720 | 3/3 | 29.20 | 0.00 | 0.00 | 114.92 |
| Traffic PPO (seed 11) | 40,960 | 1/3 | 26.50 | 0.67 | 0.67 | 98.92 |
| Traffic PPO (seed 22) | 40,960 | 3/3 | 26.97 | 1.00 | 0.00 | 114.89 |
| Traffic PPO (seed 33) | 40,960 | 2/3 | 27.75 | 2.00 | 0.33 | 106.90 |
| Held-out PPO (seed 11) | frozen | 3/3 | 25.40 | 0.00 | 0.00 | 109.69 |
| Held-out PPO (seed 22) | frozen | 3/3 | 25.80 | 0.00 | 0.00 | 109.98 |
| Held-out PPO (seed 33) | frozen | 2/3 | 26.85 | 1.67 | 0.33 | 102.65 |

Wall contacts count rising edges, so one continuous scrape is 1. The held-out circuit is a deterministic perturbation of the training control points, not an independent track.

## Post-mortem: boundary surfing and specification gaming

Before the traces, a sign bug. My first reward (`v1`) paid `4.0 * abs(ds)`, so reversing over covered track earned as much as new track (ten `+0.1 / -0.1 m` round trips: `+8.00`; `python experiment.py exploit`). I patched it to `v2` (signed `4.0 * ds`, `-2.0` per reverse step, and the `-1.5` per-step wall penalty). No policy was trained under `v1`; that iteration was found by inspection. The traces below are all `v2`.

1. **The denominator exploit.** On the inside of a corner (`sign(d) = sign(kappa)`) the term `1 - kappa * d` is below 1, so the same `v` yields more `ds/dt`; once `kappa * d >= 0.5` the floor binds and the multiplier is 2. With `+4.0 * ds` as the only positive term, the policy went where the denominator is smallest: `ds/dt > 4.0 m/s` on 64-69% of steps in the three PPO laps, inside line on 86-87% of corner steps (Pure Pursuit: 61.5%), and mean progress of 4.27-4.33 m/s against a hard 4.0 m/s speed cap. The geometry is honest (the inside line really is shorter); what is missing is any reason not to take it flat out.
2. **Margin optimization.** The wall penalty is a step function at `|d| = 0.88 m` and does not terminate, so the best place to be is as close to 0.88 as possible from below. Peak `|d|` over the three laps: 0.875, 0.873 and 0.860 m, that is 5.2, 7.3 and 19.6 mm inside the trigger, with no wall penalty and no off-track exit in those laps. The PPO episodes that did leave the track (traffic seed 11 on eval seed 202, traffic seed 33 on 303, held-out seed 33 on 202) all exited after 88-91 m; their per-step traces are not among the saved SVGs, so I cannot show the mechanism for those episodes.
3. **Sim-to-real disconnect.** Nothing in the simulator limits lateral acceleration. Following the centreline at 4.0 m/s requires `v^2 |kappa|`: 5.6 m/s^2 where `|kappa| = 0.35` (38.8% of the track exceeds this), 16 m/s^2 where `|kappa| = 1`, and 49 m/s^2 at the track's `|kappa| = 3.05`. With a friction coefficient of about 0.8-1.1, tires on a 1:10 car sustain roughly `mu * g` = 8-11 m/s^2, so most of these corners would mean understeer, a slide or wall contact on real hardware or in any dynamic vehicle model. The policy's speed profile is not driving skill; it is a property of a simulator without tires.

## Limitations and takeaways

- Custom kinematic simulator, not a dynamic vehicle simulation: no tire forces, slip or load transfer; 24 ideal rays, no sensor noise; one scripted opponent; the held-out circuit is a perturbation of the training spline.
- Geometry: at 30 of 738 samples (4.1%) `|kappa| > 1 / half-width`, so the inner wall folds through itself and adjacent-ribbon walls are visible to the rays; the geometry unit test checks the centreline only.
- Evidence: one deterministic lap (seed 101) per checkpoint is the only per-step trace; there are no training curves and no `v1`-trained checkpoint.
- I make no claim about real hardware. The policy exploits the absence of tire physics, which a physical car does not forgive.
- Takeaway: a reward defined over a coordinate-transformed frame (Frenet) inherits that frame's singularities; here `1 / (1 - kappa * d)`, floored at 2x, is a geometric attack surface, and the policy exploited it systematically because neither the dynamics nor the reward enforced a lateral-g limit. Patching the `v1` sign bug moved the exploit to the denominator; re-weighting penalties would move it again. Fixes I would make first: clamp the multiplier at 1 or score Euclidean travel; replace the step penalty with a smooth barrier `c * max(0, |d| - d_safe)^2`; add a friction-circle bound `v^2 |kappa_path| <= mu g`; keep `|kappa| < 1 / half_width` when generating the spline, and test both walls; and check track-boundary and time-to-collision limits with an explicit safety filter or temporal-logic monitor outside the reward sum.

## Reproduction

```bash
git clone https://github.com/Devarajan-Maheshwaran/racer_lidar_ppo_f1tenth.git
cd racer_lidar_ppo_f1tenth
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\Activate.ps1
pip install -r requirements.txt                     # for the env, tests and probe; the audit script needs none of it
python3 scripts/analyze_committed_rollouts.py       # prints the seed-101 table; writes artifacts/trajectory_audit.json and docs/assets/frenet_boundary_surfing.svg
pytest tests/                                       # track geometry, LiDAR, hazards, reward probe, termination
python experiment.py exploit                        # v1 vs v2 round-trip arithmetic, no training
```

The audit script takes no arguments (all committed SVGs are seed 101), uses only the Python standard library, never opens a checkpoint, and exits non-zero if its constants drift from `racing_env.py` or its reconstruction disagrees with the CSVs.

## License

MIT License, see [LICENSE](LICENSE).
