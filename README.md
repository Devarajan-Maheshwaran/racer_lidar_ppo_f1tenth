# racer-lidar-ppo-f1tenth

![Python](https://img.shields.io/badge/Python-3.13-3776AB.svg?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.14-EE4C2C.svg?logo=pytorch&logoColor=white)
![Gymnasium](https://img.shields.io/badge/Gymnasium-1.4-008080.svg)
![Stable-Baselines3](https://img.shields.io/badge/Stable--Baselines3-2.9-EE7F2D.svg)
![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)

*Trajectory audit, baseline comparison, and a boundary-surfing post-mortem in a custom 2D Frenet-Ackermann simulator.*

I built a small 2D simulator (`racing_env.py`) to see how PPO compares with a Pure Pursuit baseline on a closed spline circuit, then audited the saved rollout traces to see what the policy actually learned. The traces show the PPO laps recording 4.27-4.33 m/s of centerline progress against a 4.0 m/s speed cap, with peak lateral offset 0.860-0.875 m just inside the 0.88 m wall-penalty trigger. Both facts follow from the simulator's progress equation and its lack of tire physics. All numbers below are recomputed from the committed traces by a standard-library-only script.

## The simulator

- **Kinematic bicycle, no tires.** Forward Euler at `dt = 0.1 s`: steering low-pass filtered toward `a[0] * 0.45 rad`, speed integrating `a[1] * 2.5 m/s^2` and clamped to `[-0.8, 4.0] m/s`, yaw rate `v * tan(delta) / L`, `L = 0.33 m`. No slip, friction circle or load transfer.
- **Frenet frame.** State `(s, d, theta_e)` along a closed Catmull-Rom centreline (738 samples, 114.64 m lap). Progress is integrated as

  ```
  ds/dt       = v * cos(theta_e) / max(0.5, 1 - kappa(s) * d)
  dd/dt       = v * sin(theta_e)
  dtheta_e/dt = v * tan(delta) / L - kappa(s) * ds/dt
  ```

  The `max(0.5, ...)` floor caps the progress multiplier at 2x. The track reaches `|kappa| = 3.05`; 38.8% of samples exceed `|kappa| = 0.35`, where the observation's curvature channels saturate.
- **Observation and action.** 33 floats in `[-1, 1]`: 24 LiDAR rays over 270 degrees (`8.0 m` max, exact ray/segment intersection against both walls), speed, steering, heading error, lateral offset, curvature at `s`, `s + 4 m`, `s + 8 m`, and with traffic the opponent gap and relative speed. Action `[steering, acceleration]` in `[-1, 1]^2`.
- **Reward (`v2`) and boundaries.** Half-width `1.0 m`. `+4.0 * ds` per step, `+25.0` on lap completion, `-1.5` per step at `|d| >= 0.88 m` (no termination), `-20.0` and termination at `|d| > 1.0 m`, `-2.0` per reverse step, and with traffic `-25.0` (terminate) for a collision within `0.42 m`, plus `-10.0` if the ego is more than `0.2 m/s` faster. Episodes truncate at 800 steps. No velocity term, no survival bonus.
- **Policy.** Stable-Baselines3 PPO, `MlpPolicy`, Tanh `[64, 64]` actor and critic, CPU, seeds `11, 22, 33`; 30,720 solo steps each (PPO rounds the requested 30,000 up to a multiple of `n_steps = 1024`), then `+10,240` steps with a `steady` opponent. Evaluation: three fixed seeds (`101, 202, 303`), `weaver` opponent.

## Results, evaluation seed 101

The four committed trajectory SVGs embed the per-step `(x, y)` position of one lap each. `scripts/analyze_committed_rollouts.py` rebuilds the centreline, projects every point into `(s, d)`, and agrees with the CSV `distance` column to within 0.002 m on all four laps.

| Policy | Condition | Steps | Mean speed (m/s) | Mean progress `ds/dt` (m/s) | Peak `|d|` (m) | Inside-corner share |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Pure Pursuit | solo, scripted baseline | 773 | 1.49 | 1.48 | 0.886 | 61.5% |
| PPO (`v2`, seed 11) | solo | 269 | 3.89 | 4.27 | 0.875 | 85.9% |
| PPO (`v2`, seed 11) | traffic, weaver | 265 | 3.87 | 4.33 | 0.873 | 86.6% |
| PPO (`v2`, seed 11) | held-out curvature | 254 | 3.85 | 4.32 | 0.860 | 85.5% |

Mean speed is reconstructed as `|dP| / dt` from consecutive trace positions (the environment's speed is not logged); medians are 1.32, 4.00, 3.99, 3.99 m/s, so the PPO laps sit at the cap throughout. Inside-corner share is the fraction of steps with `sign(d) = sign(kappa)` among steps where `|kappa| >= 0.05`. The baseline is speed-capped at `clip(2.8 / (1 + 5 |kappa|), 1.0, 2.6) m/s`, so its lap time is not a like-for-like reference. Unrounded values: `artifacts/trajectory_audit.json`.

![Frenet lateral offset and progress rate](docs/assets/frenet_boundary_surfing.svg)

*Top: `|d|` along the lap against the 0.88 m trigger and the 1.0 m boundary. Bottom: `ds/dt` against the 4.0 m/s cap and the reconstructed speed.*

| Solo lap, 26.9 s | Traffic lap, 26.5 s | Held-out lap, 25.4 s |
| :---: | :---: | :---: |
| ![Solo](artifacts/solo_trajectory.svg) | ![Traffic](artifacts/traffic_trajectory.svg) | ![Held-out](artifacts/heldout_trajectory.svg) |

Episode summary over evaluation seeds 101, 202, 303 (`artifacts/*.csv`; means of three seeds, lap time over completed laps; caused contacts 0 everywhere):

| Policy | Train steps | Completions | Lap time (s) | Wall contacts | Off-track exits |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Untrained | 0 | 0/3 | DNF | 1.00 | 1.00 |
| Pure Pursuit | - | 3/3 | 77.30 | 1.00 | 0.00 |
| Solo PPO 11 / 22 / 33 | 30,720 each | 3/3 / 3/3 / 3/3 | 26.90 / 26.97 / 29.20 | 0.00 / 0.33 / 0.00 | 0.00 / 0.00 / 0.00 |
| Traffic PPO 11 / 22 / 33 | 40,960 | 1/3 / 3/3 / 2/3 | 26.50 / 26.97 / 27.75 | 0.67 / 1.00 / 2.00 | 0.67 / 0.00 / 0.33 |
| Held-out PPO 11 / 22 / 33 | frozen | 3/3 / 3/3 / 2/3 | 25.40 / 25.80 / 26.85 | 0.00 / 0.00 / 1.67 | 0.00 / 0.00 / 0.33 |

Wall contacts count rising edges (one continuous scrape is 1). The held-out circuit is a deterministic perturbation of the training control points, not an independent track.

## Post-mortem

My first reward (`v1`) paid `4.0 * abs(ds)`, so reversing over covered track earned as much as new track (ten `+0.1 / -0.1 m` round trips: `+8.00`, see `python experiment.py exploit`). `v2` fixed the sign and added the reverse and wall penalties. No policy was trained under `v1`; that bug was found by inspection. Everything below is `v2`.

1. **The denominator.** On the inside of a corner (`sign(d) = sign(kappa)`) the term `1 - kappa * d` is below 1, so the same speed yields more `ds/dt`, up to 2x once `kappa * d >= 0.5`. With `+4.0 * ds` the only positive term, this is the direction the reward points, and the PPO laps record `ds/dt > 4.0 m/s` on 64-69% of steps and the inside line on 86-87% of corner steps (baseline 61.5%). The geometry is honest (the inside line is shorter); nothing in the simulator gives a reason not to take it flat out.
2. **The margin.** The wall penalty is a step function at `|d| = 0.88 m` and does not terminate, so the rewarded place to be is just inside it: peak `|d|` of 0.875, 0.873 and 0.860 m (5.2, 7.3 and 19.6 mm inside the trigger), with no wall penalty or off-track exit in those laps. The three PPO episodes that did leave the track (traffic seed 11 on eval seed 202, traffic seed 33 on 303, held-out seed 33 on 202) all exited after 88-91 m; their traces are not saved, so I cannot show the mechanism for those.
3. **Why this would not transfer.** Nothing limits lateral acceleration. Following the centreline at 4.0 m/s needs `v^2 |kappa|`: 5.6 m/s^2 at `|kappa| = 0.35` (38.8% of the track), 16 m/s^2 at `|kappa| = 1`, 49 m/s^2 at the track maximum. With `mu` of 0.8-1.1, tires sustain roughly `mu * g` = 8-11 m/s^2, so most of these corners would mean understeer or a slide on real hardware or in any dynamic vehicle model. The speed profile is a property of a simulator without tires.

## Limitations and what I would change

- Kinematic simulator only: no tire forces, slip or load transfer, 24 ideal rays, no sensor noise, one scripted opponent.
- Geometry: at 30 of 738 samples (4.1%) `|kappa| > 1 / half-width`, so the inner wall folds through itself and neighbouring-ribbon walls are visible to the rays; the geometry test checks the centreline only.
- Evidence: one deterministic lap (seed 101) per checkpoint is the only per-step trace; there are no training curves and no `v1`-trained checkpoint. I make no claim about real hardware.
- Changes, in order: clamp the `1 / (1 - kappa * d)` multiplier at 1 or score Euclidean travel; replace the step penalty with a smooth barrier `c * max(0, |d| - d_safe)^2`; add a friction-circle bound `v^2 |kappa_path| <= mu g`; keep `|kappa| < 1 / half_width` when generating the spline and test both walls; and check track-boundary and time-to-collision limits with an explicit safety filter or temporal-logic monitor outside the reward sum rather than by re-weighting penalties.

## Reproduction

```bash
git clone https://github.com/Devarajan-Maheshwaran/racer_lidar_ppo_f1tenth.git && cd racer_lidar_ppo_f1tenth
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\Activate.ps1
pip install -r requirements.txt                     # for the env, tests and probe; the audit script needs none of it
python3 scripts/analyze_committed_rollouts.py       # prints the seed-101 table; writes artifacts/trajectory_audit.json and docs/assets/frenet_boundary_surfing.svg
python experiment.py exploit                        # v1 vs v2 round-trip arithmetic, no training
pytest tests/
```

The audit script takes no arguments, uses only the Python standard library, never opens a checkpoint, and exits non-zero if its constants drift from `racing_env.py` or its reconstruction disagrees with the CSVs.

## License

MIT License, see [LICENSE](LICENSE).
