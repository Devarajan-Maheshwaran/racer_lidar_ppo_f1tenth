# 2D LiDAR Racing with PPO

![Python](https://img.shields.io/badge/Python-3.13-3776AB.svg?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.14-EE4C2C.svg?logo=pytorch&logoColor=white)
![Gymnasium](https://img.shields.io/badge/Gymnasium-1.4-008080.svg)
![Stable-Baselines3](https://img.shields.io/badge/Stable--Baselines3-2.9-EE7F2D.svg)
![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)

A 2D autonomous racing project built to explore how PPO handles continuous steering/throttle control, curriculum overtaking, and reward shaping.

The environment (`racing_env.py`) is a lightweight custom Gymnasium simulator modeled around F1TENTH vehicle dimensions (`0.33 m` wheelbase, `2.0 m` track width, `dt = 0.1 s`). It uses a kinematic Ackermann bicycle model in Frenet track coordinates `(s, d)` along a closed Catmull-Rom spline with 24-ray, 270-degree 2D ray-casting.

## Running It

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
pytest tests/                                       # unit tests for track geometry, LiDAR, and reward terms
python experiment.py exploit                        # check v1 vs v2 reward behavior on forward/reverse steps
python3 scripts/analyze_committed_rollouts.py       # compute Frenet lateral offset & speed stats from saved rollouts
```

## Environment & Reward Setup

- **Observation (`33` floats in `[-1, 1]`):** 24 normalized LiDAR ray distances (`8.0 m` max range), ego speed, steering angle, heading error, lateral offset `d`, centerline curvature lookahead at `s, s+4 m, s+8 m`, and relative opponent distance/closing speed.
- **Action (`2` floats in `[-1, 1]`):** Target steering angle (low-pass smoothed to `[-0.45, 0.45] rad`) and longitudinal acceleration (`v` clamped to `[-0.8, 4.0] m/s`).
- **Policy:** Stable-Baselines3 `PPO` (`MlpPolicy`, `[64, 64]` Tanh actor and critic) trained on CPU for `30,720` steps on the solo track (`seeds 11, 22, 33`) and fine-tuned for `+10,240` steps with an opponent car.

| Reward Term (`v2`) | Weight | Condition | Terminates Episode? |
| :--- | :--- | :--- | :--- |
| Track progress | `+4.0 * ds` | Signed centerline arc-length change per step | No |
| Lap completion | `+25.0` | Full lap completed | Yes |
| Wall proximity | `-1.5` / step | Lateral offset `abs(d) >= 0.88 m` | No |
| Off-track | `-20.0` | Lateral offset `abs(d) > 1.00 m` (half-width) | Yes |
| Opponent collision | `-25.0` | Euclidean distance to opponent `< 0.42 m` | Yes |
| At-fault contact | `-10.0` | Collision while `v > v_opp + 0.2 m/s` | With collision |
| Reversing | `-2.0` / step | `ds < 0` | No |

## Evaluation Results

Each checkpoint is evaluated across 3 fixed seeds (`101, 202, 303`). The scripted pure-pursuit baseline uses a conservative curvature-dependent speed cap (`1.0` to `2.6 m/s`), whereas PPO can command up to `4.0 m/s`.

| Policy | Train Steps | Completions | Mean Lap Time (s) | Wall Contacts | Off-Track Exits | Overtakes | Net Progress (m) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Untrained policy | 0 | 0/3 | DNF | 1.00 | 1.00 | 0.00 | 17.63 |
| Pure pursuit (scripted) | - | 3/3 | 77.30 | 1.00 | 0.00 | 0.00 | 114.75 |
| Solo PPO (seed 11) | 30,720 | 3/3 | 26.90 | 0.00 | 0.00 | 0.00 | 114.92 |
| Solo PPO (seed 22) | 30,720 | 3/3 | 26.97 | 0.33 | 0.00 | 0.00 | 114.76 |
| Solo PPO (seed 33) | 30,720 | 3/3 | 29.20 | 0.00 | 0.00 | 0.00 | 114.92 |
| Traffic PPO (seed 11) | 40,960 | 1/3 | 26.50 | 0.67 | 0.67 | 1.00 | 98.92 |
| Traffic PPO (seed 22) | 40,960 | 3/3 | 26.97 | 1.00 | 0.00 | 1.00 | 114.89 |
| Traffic PPO (seed 33) | 40,960 | 2/3 | 27.75 | 2.00 | 0.33 | 1.00 | 106.90 |
| Held-out PPO (seed 11) | frozen | 3/3 | 25.40 | 0.00 | 0.00 | 1.00 | 109.69 |
| Held-out PPO (seed 22) | frozen | 3/3 | 25.80 | 0.00 | 0.00 | 1.00 | 109.98 |
| Held-out PPO (seed 33) | frozen | 2/3 | 26.85 | 1.67 | 0.33 | 1.00 | 102.65 |

## What the Policy Actually Learned (Reward-Shaping Notes)

Building the reward function took two iterations, and inspecting the saved rollout trajectories revealed how PPO exploited the simulator mechanics in both cases:

1. **Unsigned progress farming (`v1 -> v2`):** My initial `v1` reward scored `4.0 * abs(ds)`. Because `abs(ds)` is sign-blind, oscillating forward and backward accumulates positive reward without going anywhere (`python experiment.py exploit`). Switching to signed `4.0 * ds` with a `-2.0` reverse penalty and a `-1.5/step` wall penalty at `abs(d) >= 0.88 m` fixed the sign bug.
2. **Frenet curvature boost and boundary surfing (`v2`):** When I reconstructed the lateral offset `d` and progress rate `ds/dt` from the saved `v2` rollout traces (`scripts/analyze_committed_rollouts.py`), I noticed the car was averaging **4.27 to 4.33 m/s of centerline progress** even though physical speed is hard-capped at **4.00 m/s**:

| Saved Rollout (Eval Seed 101) | Steps | Mean `ds/dt` | Mean Speed `v` | Mean `abs(d)` | Peak `abs(d)` | Inside-Corner Steps |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Pure pursuit baseline | 773 | 1.48 m/s | 1.49 m/s | 0.062 m | 0.886 m | 62% |
| Solo PPO (seed 11) | 269 | 4.27 m/s | 3.89 m/s | 0.347 m | 0.875 m | 86% |
| Traffic PPO (seed 11) | 265 | 4.33 m/s | 3.87 m/s | 0.420 m | 0.873 m | 87% |
| Held-out PPO (seed 11) | 254 | 4.32 m/s | 3.85 m/s | 0.412 m | 0.860 m | 86% |

In Frenet coordinates, centerline progress updates as `ds = v * cos(theta_e) * dt / max(0.5, 1 - kappa * d)`. Because the kinematic bicycle model has no tire-grip limit, PPO learned to take corners flat-out at `4.0 m/s` while hugging the inside wall (`kappa * d > 0` on 86-87% of corner steps), shrinking the `1 - kappa * d` denominator to inflate progress per step. Because the `-1.5` wall penalty is a hard step function at `0.88 m`, the policy parks its peak lateral offset at **0.875 m, 0.873 m, and 0.860 m**—just millimetres shy of the penalty trigger. On the perturbed held-out track, that razor-thin margin is why Seed 33 clipped the boundary (`abs(d) > 1.0 m`) on one of its three evaluation runs.

![Frenet lateral offset and progress rate](docs/assets/frenet_boundary_surfing.svg)

| Solo Rollout (`26.9 s`) | Traffic Rollout (`26.5 s`) | Held-Out Circuit (`25.4 s`) |
| :---: | :---: | :---: |
| ![Solo](artifacts/solo_trajectory.svg) | ![Traffic](artifacts/traffic_trajectory.svg) | ![Held-out](artifacts/heldout_trajectory.svg) |

## Limitations & What I Would Change Next

- **Score Euclidean travel and smooth the wall boundary:** Clamping the `1 / (1 - kappa * d)` multiplier in the reward calculation and replacing the hard `abs(d) >= 0.88 m` step cliff with a smooth quadratic cost `c * max(0, abs(d) - d_safe)^2` would stop the policy from riding millimetres inside the penalty threshold.
- **Add a lateral tire-grip bound:** Adding a simple friction-circle limit (`v^2 * abs(kappa) <= mu * g`) would prevent flat-out `4.0 m/s` hairpins and force the policy to learn actual braking zones.
- **Constrain spline curvature (`abs(kappa) < 1 / half_width`):** At 4.1% of spline samples on the current track, radius of curvature drops below the `1.0 m` half-width, causing the inner wall polyline to fold over itself.
- **Separate safety constraints from the scalar reward:** Tweaking scalar weights after each loophole just moves the exploit somewhere else. Enforcing track-boundary and time-to-collision limits through an explicit safety filter or temporal constraint monitor outside the reward sum is the cleaner direction.

## License

MIT License — see [LICENSE](LICENSE).
