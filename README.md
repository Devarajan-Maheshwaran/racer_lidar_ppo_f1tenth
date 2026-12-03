# racer-lidar-ppo-f1tenth

![Python](https://img.shields.io/badge/Python-3.13-3776AB.svg?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.14-EE4C2C.svg?logo=pytorch&logoColor=white)
![Gymnasium](https://img.shields.io/badge/Gymnasium-1.4-008080.svg)
![Stable-Baselines3](https://img.shields.io/badge/Stable--Baselines3-2.9-EE7F2D.svg)
![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)

*Trajectory audit, baseline comparison, and a boundary-surfing post-mortem in a custom 2D Frenet-Ackermann simulator.*

I started this as a curiosity project to understand how PPO learns to drive in a small simulator, and how its behavior changes when I change the reward. I compared it with a simple scripted controller, then inspected the saved trajectories rather than relying on reward totals alone. The main lesson was that a fast simulated lap can reflect the reward and the simulator's assumptions as much as good driving: the trained policies take the inside line and run within 5-20 mm of the wall-penalty threshold, and nothing in the simulator makes that costly.

## The simulator

- **Kinematic bicycle, no tires.** Forward Euler at `dt = 0.1 s`: steering low-pass filtered toward `a[0] * 0.45 rad`, speed integrating `a[1] * 2.5 m/s^2` and clamped to `[-0.8, 4.0] m/s`, yaw rate `v * tan(delta) / L`, `L = 0.33 m`. No slip, friction circle or load transfer.
- **Frenet frame.** State `(s, d, theta_e)` along a closed Catmull-Rom centerline (738 samples, 114.64 m lap), integrated as

  ```
  ds/dt       = v * cos(theta_e) / max(0.5, 1 - kappa(s) * d)
  dd/dt       = v * sin(theta_e)
  dtheta_e/dt = v * tan(delta) / L - kappa(s) * ds/dt
  ```

  The `max(0.5, ...)` floor caps the progress multiplier at 2x. The track reaches `|kappa| = 3.05`; 38.8% of samples exceed `|kappa| = 0.35`, where the observation's curvature channels saturate.
- **Observation and action.** 33 floats in `[-1, 1]`: 24 LiDAR rays over 270 degrees (`8.0 m` max, exact ray/segment intersection against both walls), speed, steering, heading error, lateral offset, curvature at `s`, `s + 4 m`, `s + 8 m`, and with traffic the opponent gap and relative speed. Action `[steering, acceleration]` in `[-1, 1]^2`.
- **Reward (`v2`) and boundaries.** Half-width `1.0 m`. `+4.0 * ds` per step, `+25.0` on lap completion, `-1.5` per step at `|d| >= 0.88 m` (no termination), `-20.0` and termination at `|d| > 1.0 m`, `-2.0` per reverse step, and with traffic `-25.0` (terminate) for a collision within `0.42 m`, plus `-10.0` if the ego is more than `0.2 m/s` faster. Episodes truncate at 800 steps. No velocity term, no survival bonus. The logged `wall_contacts` and `track_limit_violations` count entries into those two regions, not physical collisions.
- **Policy and evaluation.** Stable-Baselines3 PPO, `MlpPolicy`, Tanh `[64, 64]`, CPU, training seeds `11, 22, 33`: 30,720 solo steps each (PPO rounds the requested 30,000 up to a multiple of `n_steps = 1024`), then `+10,240` steps with a `steady` opponent. Evaluation on seeds `101, 202, 303` with a `weaver` opponent; episode reward is not used as a result.

## Results

### One lap in detail (evaluation seed 101)

The four trajectory images embed the per-step `(x, y)` positions of one completed lap each. `scripts/analyze_committed_rollouts.py` rebuilds the centerline, projects every point into `(s, d)` and agrees with the CSV `distance` column to within 0.002 m on all four laps.

| Policy | Condition | Steps | Mean speed (m/s) | Mean progress `ds/dt` (m/s) | Peak `|d|` (m) | Inside-corner share |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `pure_pursuit` (scripted baseline) | solo | 773 | 1.49 | 1.48 | 0.886 | 61.5% |
| PPO (`v2`, seed 11) | solo | 269 | 3.89 | 4.27 | 0.875 | 85.9% |
| PPO (`v2`, seed 11) | traffic, weaver | 265 | 3.87 | 4.33 | 0.873 | 86.6% |
| PPO (`v2`, seed 11) | held-out curvature | 254 | 3.85 | 4.32 | 0.860 | 85.5% |

Mean speed is reconstructed as `|dP| / dt` from consecutive trace positions because the environment's own speed is not logged (medians 1.32, 4.00, 3.99, 3.99 m/s). Inside-corner share is the fraction of steps with `sign(d) = sign(kappa)` among steps with `|kappa| >= 0.05`. The scripted baseline steers with curvature feed-forward `atan(L * kappa)` looked up 1.2 m ahead plus feedback on heading error and lateral offset, which is not the usual Pure Pursuit look-ahead-point construction, and caps its speed at `clip(2.8 / (1 + 5 |kappa|), 1.0, 2.6) m/s`, so its lap time is not a like-for-like reference. Unrounded values: `artifacts/trajectory_audit.json`.

The diagnostic figure shows, in the top panel, `|d|` along each lap against the 0.88 m trigger and the 1.0 m boundary, and in the bottom panel `ds/dt` against the 4.0 m/s cap together with the reconstructed speed. The trajectory images are the selected completed laps only, not a summary of every episode; none of them shows a failure, and none shows the `v1` reversing loophole, whose evidence is the reward probe described below.

![Frenet lateral offset and progress rate](docs/assets/frenet_boundary_surfing.svg)

| `pure_pursuit` lap, 77.3 s | Solo PPO lap, 26.9 s | Traffic PPO lap, 26.5 s | Held-out PPO lap, 25.4 s |
| :---: | :---: | :---: | :---: |
| ![Baseline](artifacts/preview.svg) | ![Solo](artifacts/solo_trajectory.svg) | ![Traffic](artifacts/traffic_trajectory.svg) | ![Held-out](artifacts/heldout_trajectory.svg) |

`artifacts/traffic_demo.html` is an animated replay of the traffic lap: download it and open it in a browser, since GitHub's file view shows the source rather than running the animation.

### Every episode (evaluation seeds 101, 202, 303)

Episode-level summary from the committed CSVs (`artifacts/solo_smoke.csv`, `traffic_smoke.csv`, `heldout_circuit.csv`), separate from the trajectory reconstruction above. Means over three evaluation seeds; lap time over completed laps only.

| Policy | Train steps | Completions | Lap time (s) | Wall contacts | Off-track exits |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Untrained | 0 | 0/3 | DNF | 1.00 | 1.00 |
| `pure_pursuit` | - | 3/3 | 77.30 | 1.00 | 0.00 |
| Solo PPO 11 / 22 / 33 | 30,720 each | 3/3 / 3/3 / 3/3 | 26.90 / 26.97 / 29.20 | 0.00 / 0.33 / 0.00 | 0.00 / 0.00 / 0.00 |
| Traffic PPO 11 / 22 / 33 | 40,960 | 1/3 / 3/3 / 2/3 | 26.50 / 26.97 / 27.75 | 0.67 / 1.00 / 2.00 | 0.67 / 0.00 / 0.33 |
| Held-out PPO 11 / 22 / 33 | frozen | 3/3 / 3/3 / 2/3 | 25.40 / 25.80 / 26.85 | 0.00 / 0.00 / 1.67 | 0.00 / 0.00 / 0.33 |

Four trained-PPO episodes ended off-track, each with one track-limit exit and no caused contact: traffic seed 11 on evaluation seeds 202 (90.47 m) and 303 (91.61 m), traffic seed 33 on 303 (90.80 m), and held-out seed 33 on 202 (88.23 m). Their per-step traces were not saved, so I cannot say how they left the track. The untrained policy leaves after roughly 17 m in every seed. Caused contacts are 0 in every episode. The held-out circuit is a deterministic perturbation of the training control points (109.59 m lap against 114.64 m), so it tests sensitivity to a changed curvature profile, not generalization to an independent track.

## What the trajectories show

Three findings, at three different levels of evidence.

**1. The `v1` reward has a demonstrable loophole.** `v1` pays `4.0 * abs(ds)` per step, so driving back and forth over the same track earns as much as new track. `python experiment.py exploit` calls the reward function directly with ten prescribed `+0.1 / -0.1 m` progress pairs: `v1` returns `+8.000`, `v2` returns `-20.000`. That is a demonstration on the reward function, not an environment rollout, and there is no `v1`-trained checkpoint, so it is not a learned exploit. The repository retains the flawed `v1` reward for this demonstration; every committed policy was trained with `v2`.

**2. The `v2` policies prefer the inside of corners.** In the audited laps the car is on the inside (`sign(d) = sign(kappa)`) for 85.5-86.6% of corner steps, against 61.5% for the baseline, and `ds/dt` exceeds 4.0 m/s on 64-69% of steps. The second number is not a speed-cap violation: the progress rate `v * cos(theta_e) / (1 - kappa * d)` is larger than the speed on the inside of a corner because the inside line is shorter. A shorter line is also a faster lap, so the behavior is consistent with the progress objective; what lets the policy take it at full speed is the missing tire model below. On this evidence I would not call it a simulator bug or a deliberate exploit.

**3. The `v2` policies run just inside the wall-penalty threshold.** Peak `|d|` in the three audited `v2` laps is 0.875, 0.873 and 0.860 m, within 5.2, 7.3 and 19.6 mm of the 0.88 m trigger, with no wall contact recorded in those laps; the baseline crosses it (0.886 m). The observed trajectories approach the threshold without crossing it, which is what a per-step penalty beyond 0.88 m and none below it would produce. I did not move the threshold and retrain, so this is consistency with the reward structure, not causal proof that the policy learned the exact threshold.

The missing tire model, the folded inner wall, the saturated curvature inputs and the four failed episodes are separate limitations and open questions, listed next.

## Limitations and what I would investigate next

What the simulator lacks: tire forces, slip or load transfer, so there is no lateral-acceleration limit; sensor noise on the 24 ideal rays; more than one scripted opponent; valid inner-wall geometry at 30 of 738 samples (4.1%), where `|kappa| > 1 / half_width` and the inner offset folds through itself (the geometry test checks the centerline only); per-step traces other than the four seed-101 laps, so there are no training curves and no trace of a failed episode. As an illustration of what tire physics would change, holding 4.0 m/s on the centerline needs `v^2 |kappa|` of 5.6 m/s^2 where `|kappa| = 0.35` (38.8% of the track), 16 m/s^2 where `|kappa| = 1` and 49 m/s^2 at the track maximum, against roughly `mu * g` = 8-11 m/s^2 for `mu` of 0.8-1.1. That is a centerline calculation at the cap, not a measurement of the policies' lateral acceleration (they drive offset paths and their per-step speed was not logged), but it is why I make no claim about real hardware.

Nothing below has been implemented; each is an experiment with a trade-off:

- Reward alternatives to `ds`: clamping the `1 / (1 - kappa * d)` multiplier at 1 removes the inside-line bonus but changes the integrated motion, because `s` and `theta_e` are both integrated with that term; rewarding Euclidean travel `|dP|` leaves the Frenet frame out but pays for any movement, including sideways wiggling and reversing; paying for signed forward travel `v * cos(theta_e) * dt` avoids both, but then a lap's progress reward depends on the line driven rather than on centerline distance covered.
- A smooth barrier such as `c * max(0, |d| - d_safe)^2` in place of the step penalty at 0.88 m, so the optimum is not pinned to the threshold.
- A friction-circle bound `v^2 |kappa_path| <= mu * g` or a simple tire model, so cornering has a cost.
- `|kappa| < 1 / half_width` when generating the circuit, and a self-intersection test on both walls.
- Per-step logging for every episode, including failures, so off-track exits can be explained.
- A safety filter or monitor that checks track-limit and time-to-collision constraints outside the reward sum, instead of re-weighting penalties.

## Reproduction

```bash
git clone https://github.com/Devarajan-Maheshwaran/racer_lidar_ppo_f1tenth.git && cd racer_lidar_ppo_f1tenth
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\Activate.ps1
pip install -r requirements.txt                     # for the env, tests and probe; the audit script needs none of it
python3 scripts/analyze_committed_rollouts.py       # prints the seed-101 table; writes artifacts/trajectory_audit.json and docs/assets/frenet_boundary_surfing.svg
python experiment.py exploit                        # v1 vs v2 round-trip arithmetic on the reward function, no training
pytest tests/
```

The audit script takes no arguments, uses only the Python standard library, never opens a checkpoint, and exits non-zero if its constants drift from `racing_env.py` or its reconstruction disagrees with the CSVs. The checkpoints in `artifacts/*.zip` and the training run (CPU, Python 3.13) are not needed for any of the above.

## License

MIT License, see [LICENSE](LICENSE).
