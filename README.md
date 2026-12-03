# racer-lidar-ppo-f1tenth

![Python](https://img.shields.io/badge/Python-3.13-3776AB.svg?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.14-EE4C2C.svg?logo=pytorch&logoColor=white)
![Gymnasium](https://img.shields.io/badge/Gymnasium-1.4-008080.svg)
![Stable-Baselines3](https://img.shields.io/badge/Stable--Baselines3-2.9-EE7F2D.svg)
![NumPy](https://img.shields.io/badge/NumPy-2.5-013243.svg?logo=numpy&logoColor=white)
![pytest](https://img.shields.io/badge/pytest-9.2-0A9EDC.svg?logo=pytest&logoColor=white)
![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)

![track: Montmeló Mini, 114.64 m](https://img.shields.io/badge/track-Montmel%C3%B3_Mini%20%C2%B7%20114.64%20m-0b3d25)
![observation: 33-dim, 24 LiDAR rays](https://img.shields.io/badge/observation-33--dim%20%C2%B7%2024%20LiDAR%20rays-0b3d25)
![policy: PPO, 64x64 Tanh MLP](https://img.shields.io/badge/policy-PPO%20%C2%B7%2064x64%20Tanh%20MLP-0b3d25)
![evidence: 39 episodes, 4 audited traces](https://img.shields.io/badge/evidence-39%20episodes%20%C2%B7%204%20audited%20traces-0b3d25)

*Trajectory audit, baseline comparison, and a boundary-surfing post-mortem in a custom 2D Frenet-Ackermann simulator.*

I started this as a curiosity project to understand how PPO learns to drive in a small simulator, and how reward choices can create unintended incentives. I compared it with a simple scripted controller, then inspected the saved trajectories rather than relying on reward totals alone. The main lesson was that a fast simulated lap can reflect the reward and the simulator's assumptions as much as good driving: the trained policies take the inside line, their closest approaches in the three audited PPO laps were approximately 5-20 mm inside the wall-penalty threshold, and nothing in the simulator makes that costly.

<img src="docs/assets/circuit_map.svg" alt="Labelled map of the training circuit: asphalt, walls, curbs at the corners, 41 control points, start/finish, a decorative pit lane and the named sections with their measured lengths and radii" width="1000"/>

*Figure 1: the training circuit, drawn locally from the committed control points. Red and white curbs mark where `|kappa| >= 0.07`; blue rings are the 41 spline control points; the dashed white line is start/finish; the yellow U is a decorative pit lane. The section names are mine, borrowed from the real Circuit de Barcelona-Catalunya (see the circuit section).*

## What this project is

A small Gymnasium environment (`racing_env.py`) in which a kinematic car drives a 2.0 m-wide spline circuit in the Frenet frame, a PPO policy trained on it with Stable-Baselines3 (`experiment.py`), a scripted baseline for comparison, and an audit of what the trained policies actually did (`scripts/analyze_committed_rollouts.py`). The seed-101 trajectory metrics can be reconstructed with the standard-library audit script. Multi-seed episode summaries come from the committed CSVs; training settings are documented in the experiment code.

| | Path | What it is |
| :--- | :--- | :--- |
| <img src="docs/assets/icons/icon-env.svg" width="20" alt="environment"> | `racing_env.py` | the environment: track spline, Frenet integrator, LiDAR, opponent, reward `v1`/`v2` |
| <img src="docs/assets/icons/icon-policy.svg" width="20" alt="training"> | `experiment.py` | training, evaluation, the scripted baseline, the `v1`/`v2` reward probe, SVG and HTML writers |
| <img src="docs/assets/icons/icon-eval.svg" width="20" alt="tests"> | `tests/test_racing_env.py` | unit tests on geometry, observation bounds and the reward contract |
| <img src="docs/assets/icons/icon-audit.svg" width="20" alt="audit"> | `scripts/analyze_committed_rollouts.py` | the audit: rebuilds the geometry, projects the traces to `(s, d)`, writes the JSON and Figure 6 |
| <img src="docs/assets/icons/icon-data.svg" width="20" alt="artifacts"> | `artifacts/` | 6 checkpoints, 3 episode CSVs, 4 trajectory SVGs, the HTML replay, the audit JSON |
| <img src="docs/assets/icons/icon-reward.svg" width="20" alt="notes"> | `reward_contract.md`, `experiment_notes.md` | the reward's intended behaviour, and the findings in brief |

Where the images come from: the trajectory SVGs, the HTML replay and the CSVs were generated locally by the project itself, written by `experiment.py` in its `preview`, `train-solo`, `train-traffic`, `demo` and `heldout` commands; Figure 6 is written by the audit script; Figures 1, 3 and 5 were drawn locally from the committed control points and traces (the drawing code is not part of the repository); Figure 2 is a hand-drawn diagram.

## How one step works

<img src="docs/assets/architecture.svg" alt="System diagram: policy, action, Frenet integrator, track geometry and sensors form the environment loop; the reward feeds PPO training during training only; the bottom band is the offline audit of the committed CSVs and SVG traces" width="1000"/>

*Figure 2: the environment loop (blue), the reward and PPO training (red and yellow), and the offline audit of the committed evidence (bottom band).*

- **Observation.** 33 floats in `[-1, 1]`: 24 LiDAR rays over 270 degrees (`8.0 m` range, exact ray-segment intersection with both walls), speed, steering, heading error, lateral offset, curvature at `s`, `s + 4 m` and `s + 8 m` (clipped at `0.35`), and with traffic the opponent gap and relative speed. The previous action is not included.
- **Action.** `[steering, acceleration]` in `[-1, 1]^2`. Steering is low-pass filtered (`0.7` previous + `0.3` new) and scaled to `0.45 rad`; acceleration is `2.5 m/s^2`, with speed clamped to `[-0.8, 4.0] m/s`.
- **Integration.** A kinematic bicycle in the Frenet frame, forward Euler at `dt = 0.1 s`, wheelbase `L = 0.33 m` (equations below). There is no tire model: no slip, friction circle or load transfer.
- **Reward (`v2`).** `+4.0 * ds` per step and `+25.0` for a completed lap (which ends the episode); `-1.5` per step at `|d| >= 0.88 m` (no termination), `-20.0` and termination at `|d| > 1.0 m`, `-2.0` per reverse step, and with traffic `-25.0` (terminate) for a collision within `0.42 m` plus `-10.0` if the ego was more than `0.2 m/s` faster. There is no speed or survival term. Episodes truncate at 800 steps.
- **Learning.** PPO with a Tanh `[64, 64]` MLP, CPU only. Every committed policy was trained with `v2`; `v1` was my first reward design and is kept in the code because its loophole is instructive (see the findings).

### The Frenet frame, and why it matters here

<img src="docs/assets/frenet_frame.svg" alt="Frenet frame illustration: one corner to scale with the car 0.87 m inside, the tangent, normal, heading error, the 0.88 m and 1.0 m lines, and a chart of the progress multiplier 1 / max(0.5, 1 - kappa d) against kappa times d" width="1000"/>

*Figure 3: left, one corner drawn to scale with the car `0.87 m` inside; right, the progress multiplier `1 / max(0.5, 1 - kappa * d)`. The dashed grey curve is what the divisor would do without the floor.*

The car's state is `(s, d, theta_e)`: distance along the centerline, signed lateral offset (positive toward the left-hand normal) and heading error against the centerline tangent. Progress along the centerline is

```
ds/dt       = v * cos(theta_e) / max(0.5, 1 - kappa(s) * d)
dd/dt       = v * sin(theta_e)
dtheta_e/dt = v * tan(delta) / L - kappa(s) * ds/dt
```

On the inside of a corner (`sign(d) = sign(kappa)`) the divisor is below 1, so one metre driven is worth more than one metre of centerline: `1.41` at `d = 0.87 m` in an `R = 3 m` corner, and up to 2 once `kappa * d >= 0.5`, where the floor holds it. That is honest geometry (the inside line is shorter). The same divisor is also where the frame breaks down: at `1 - kappa * d = 0` the Frenet coordinate mapping becomes locally singular. Tight curvature relative to track width also produces invalid offset-wall geometry on this circuit. These are related geometry limitations, but the 30-of-738 sample count (`|kappa| > 1 / half_width`) is a curvature-width check, not a count of wall intersections. Both come back under limitations.

## The circuit: "Montmeló Mini" (a homage to Barcelona-Catalunya)

The primary training environment is a miniature homage to the Circuit de Barcelona-Catalunya at Montmeló: a closed Catmull-Rom spline through 41 control points, 114.64 m long and 2.0 m wide, roughly 1:40 the real circuit's 4.657 km. It compresses the real track's rhythm into one lap: a 15.0 m main straight, a tightening Turn 1-2 complex (Elf), an infield section with the lap's tightest corner (Campsa; the real corner climbs, but a 2D simulator has no elevation, so the climb is in name only), a quick curbed stadium complex, and a long sweep back onto the straight (Curva Renault). Two honest caveats: the homage is mirrored (the real circuit runs clockwise, this one counter-clockwise, so every corner is handed the other way), and the names are attached by driving character, not corner for corner. The lengths and radii below are measured along the spline through the committed control points.

| Section | s (m) | Measured geometry |
| :--- | :--- | :--- |
| Start/finish and main straight | 0-16 | 15.0 m straight; permits higher speeds under both controllers' configured limits |
| Turns 1-2, "Elf" | 16-52 | left 25 m tightening from R 2.6 m to R 0.7 m (the longest and highest-load turn on the lap), then right 10 m at R 0.9 m |
| "Campsa" (infield) | 52-69 | a kinked short straight, then a left hairpin of R 0.33 m (`\|kappa\|` = 3.05), the lap's tightest corner, where the inner-offset geometry is invalid (see limitations) |
| Stadium complex | 69-90 | right 12 m (R 1.3 to 0.8 m), left 6 m (R 0.8 m), right 3 m (R 0.4 m); curbed throughout |
| "Curva Renault" sweep | 90-114 | left 23 m (R 0.7 to 2.7 m), easing onto the straight |

<p align="center">
  <img src="artifacts/preview.svg" alt="Circuit de Barcelona-Catalunya Mini Circuit" width="850"/>
  <em>Figure 4: the circuit as the simulator's own renderer draws it, with red and white curbs where <code>|kappa| >= 0.07</code>, the start/finish line, a decorative pit lane outside the main straight (the simulator has no pit lane), and the scripted baseline's lap. This file is generated locally by the project itself (<code>python experiment.py preview</code>).</em>
</p>

The held-out circuit uses the same generator with perturbed control points (109.59 m lap, `|kappa|` up to 3.17); it checks sensitivity to a changed curvature profile, not generalization to an independent track.

## Training and evaluation setup

| | |
| :--- | :--- |
| Algorithm | PPO (Stable-Baselines3 2.9.2), `MlpPolicy`, Tanh `[64, 64]`, CPU |
| Hyperparameters | learning rate `3e-4`, `n_steps` 1024, batch 64, 10 epochs, `gamma` 0.99, GAE 0.95, clip 0.2 |
| Training seeds | 11, 22, 33 |
| Budget | 30,720 solo steps each (PPO rounds the requested 30,000 up to 30 rollouts of 1024), then `+10,240` with a `steady` opponent for the traffic checkpoints |
| Evaluation | frozen checkpoints on seeds 101, 202, 303 against a `weaver` opponent; episodes of at most 800 steps (80 s) |
| Logged per episode (`artifacts/*.csv`) | completion, lap time, wall contacts, off-track exits, caused contacts, overtakes, reverse steps, distance |
| Logged per step | the `(x, y)` of one completed lap per checkpoint (seed 101), as SVG written by `experiment.py`; `artifacts/traffic_demo.html` replays the traffic lap in a browser |
| Not logged | training curves, the per-step speed, traces of failed episodes |

## Results

### The two laps, replayed

<img src="docs/assets/lap_replay.svg" alt="Animated replay of the solo PPO lap and the scripted baseline lap on the training circuit" width="1000"/>

*Figure 5: the two committed traces replayed locally at 4x speed with one keyframe per 0.1 s step, so each dot covers exactly the distance its car covered in that step. Red: solo PPO, 269 steps = 26.9 s. Yellow: the scripted baseline, 773 steps = 77.3 s (its speed is capped at `clip(2.8 / (1 + 5 |kappa|), 1.0, 2.6) m/s`, so this is not a like-for-like lap time).*

### One lap in detail (evaluation seed 101)

The four committed trajectory SVGs embed the per-step `(x, y)` positions of one completed lap each. `scripts/analyze_committed_rollouts.py` rebuilds the centerline, projects every point into `(s, d)` and agrees with the CSV `distance` column to within 0.002 m on all four laps.

| Policy | Condition | Steps | Mean speed (m/s) | Mean progress `ds/dt` (m/s) | Peak `|d|` (m) | Inside-corner share |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `pure_pursuit` (scripted baseline) | solo | 773 | 1.49 | 1.48 | 0.886 | 61.5% |
| PPO (`v2`, seed 11) | solo | 269 | 3.89 | 4.27 | 0.875 | 85.9% |
| PPO (`v2`, seed 11) | traffic, weaver | 265 | 3.87 | 4.33 | 0.873 | 86.6% |
| PPO (`v2`, seed 11) | held-out curvature | 254 | 3.85 | 4.32 | 0.860 | 85.5% |

Mean speed is reconstructed as `|dP| / dt` from consecutive trace positions because the environment's own speed is not logged (medians 1.32, 4.00, 3.99, 3.99 m/s). Inside-corner share is the fraction of steps with `sign(d) = sign(kappa)` among steps with `|kappa| >= 0.05`. The scripted baseline, named `pure_pursuit` in the code and CSVs, steers with curvature feed-forward `atan(L * kappa)` looked up 1.2 m ahead plus feedback on heading error and lateral offset, which is not the usual Pure Pursuit look-ahead-point construction, and caps its speed at `clip(2.8 / (1 + 5 |kappa|), 1.0, 2.6) m/s`, so its lap time is not a like-for-like reference. Unrounded values: `artifacts/trajectory_audit.json`.

The diagnostic figure shows, in the top panel, `|d|` along each lap against the 0.88 m trigger and the 1.0 m boundary, and in the bottom panel `ds/dt` against the 4.0 m/s cap together with the reconstructed speed. The trajectory images are the selected completed laps only, not a summary of every episode; none of them shows a failure, and none shows the `v1` reversing loophole, whose evidence is the reward probe described below.

<img src="docs/assets/frenet_boundary_surfing.svg" alt="Diagnostic figure: lateral offset along the lap against the 0.88 m trigger and 1.0 m boundary, and centerline progress rate against the 4.0 m/s cap" width="1000"/>

*Figure 6: lateral offset and progress rate along the four audited laps.*

| Solo PPO lap, 26.9 s | Traffic PPO lap, 26.5 s | Held-out PPO lap, 25.4 s |
| :---: | :---: | :---: |
| ![Solo](artifacts/solo_trajectory.svg) | ![Traffic](artifacts/traffic_trajectory.svg) | ![Held-out](artifacts/heldout_trajectory.svg) |

*Figure 7: the three PPO laps of the table above, as `experiment.py` drew them when it evaluated the checkpoints (Figure 4 shows the baseline's).*

### Every episode (evaluation seeds 101, 202, 303)

Episode-level summary from the committed CSVs (`artifacts/solo_smoke.csv`, `traffic_smoke.csv`, `heldout_circuit.csv`), separate from the trajectory reconstruction above. Means over three evaluation seeds; lap time over completed laps only.

| Policy | Train steps | Completions | Lap time (s) | Wall contacts | Off-track exits |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Untrained | 0 | 0/3 | DNF | 1.00 | 1.00 |
| `pure_pursuit` | - | 3/3 | 77.30 | 1.00 | 0.00 |
| Solo PPO 11 / 22 / 33 | 30,720 each | 3/3 / 3/3 / 3/3 | 26.90 / 26.97 / 29.20 | 0.00 / 0.33 / 0.00 | 0.00 / 0.00 / 0.00 |
| Traffic PPO 11 / 22 / 33 | 40,960 | 1/3 / 3/3 / 2/3 | 26.50 / 26.97 / 27.75 | 0.67 / 1.00 / 2.00 | 0.67 / 0.00 / 0.33 |
| Held-out PPO 11 / 22 / 33 | frozen | 3/3 / 3/3 / 2/3 | 25.40 / 25.80 / 26.85 | 0.00 / 0.00 / 1.67 | 0.00 / 0.00 / 0.33 |

Wall contacts and off-track exits count entries into the two regions (one continuous scrape is one contact), not physical collisions. Four trained-PPO episodes ended off-track, each with one track-limit exit and no caused contact: traffic seed 11 on evaluation seeds 202 (90.47 m) and 303 (91.61 m), traffic seed 33 on 303 (90.80 m), and held-out seed 33 on 202 (88.23 m). Their per-step traces were not saved, so I cannot say how they left the track. The untrained policy leaves after roughly 17 m in every seed. Caused contacts are 0 in every episode.

## What the trajectories show

Three findings, at three different levels of evidence.

**1. The first reward (`v1`) had a displacement loophole.** `v1` pays `4.0 * abs(ds)` per step, so driving back and forth over the same track earns as much as new track. I checked whether the reward could be increased without completing a lap and confirmed the forward-reverse loophole with a deterministic probe. `python experiment.py exploit` calls the reward function directly with ten prescribed `+0.1 / -0.1 m` progress pairs: `v1` returns `+8.000`, `v2` returns `-20.000`. The committed evidence is that probe on the reward function, not an environment rollout, and no `v1`-trained checkpoint is kept, so this is not shown as a learned exploit. The repository retains `v1` as a demonstration; every committed policy was trained with `v2`.

**2. The `v2` policies prefer the inside of corners.** In the audited laps the car is on the inside (`sign(d) = sign(kappa)`) for 85.5-86.6% of corner steps, against 61.5% for the baseline, and `ds/dt` exceeds 4.0 m/s on 64-69% of steps. The second number is not a speed-cap violation: the progress rate `v * cos(theta_e) / (1 - kappa * d)` (Figure 3) is larger than the speed on the inside of a corner because the inside line is shorter. A shorter line is also a faster lap, so the behavior is consistent with the progress objective. The missing tire model allows aggressive cornering without a tire-force or lateral-acceleration constraint.

**3. The `v2` policies run just inside the wall-penalty threshold.** Peak `|d|` in the three audited `v2` laps is 0.875, 0.873 and 0.860 m, within 5.2, 7.3 and 19.6 mm of the 0.88 m trigger, with no wall contact recorded in those laps; the baseline crosses it (0.886 m). The observed trajectories approach the threshold without crossing it, which is what a per-step penalty beyond 0.88 m and none below it would produce. I did not move the threshold and retrain, so this is consistency with the reward structure, not causal proof that the policy learned the exact threshold.

The missing tire model, the folded inner wall, the saturated curvature inputs and the four failed episodes are separate limitations and open questions, listed next.

## Limitations and what I would investigate next

What the simulator lacks: tire forces, slip or load transfer, so there is no lateral-acceleration limit; sensor noise on the 24 ideal rays; more than one scripted opponent; valid inner-wall geometry: 30 of 738 samples (4.1%) have `|kappa| > 1 / half_width`, a curvature-width check on which the inner offset curve is locally invalid, and the wall-polygon test in the audit separately finds 1 inner-wall and 3 outer-wall self-intersections on the training circuit (the geometry unit test checks the centerline only); per-step traces other than the four seed-101 laps, so there are no training curves and no trace of a failed episode. As an illustration of what tire physics would change, holding 4.0 m/s on the centerline needs `v^2 |kappa|` of 5.6 m/s^2 where `|kappa| = 0.35` (38.8% of the track), 16 m/s^2 where `|kappa| = 1` and 49 m/s^2 at the track maximum, against roughly `mu * g` = 8-11 m/s^2 for `mu` of 0.8-1.1. That is a centerline calculation at the cap, not a measurement of the policies' lateral acceleration (they drive offset paths and their per-step speed was not logged), but it is why I make no claim about real hardware.

Nothing below has been implemented; each is an experiment with a trade-off:

- Reward alternatives to `ds`: clamping the `1 / (1 - kappa * d)` multiplier at 1 removes the inside-line bonus but changes the integrated motion, because `s` and `theta_e` are both integrated with that term; rewarding Euclidean travel `|dP|` leaves the Frenet frame out but pays for any movement, including sideways wiggling and reversing; paying for signed forward travel `v * cos(theta_e) * dt` avoids both, but then a lap's progress reward depends on the line driven rather than on centerline distance covered.
- Compare a smooth proximity penalty (for example `c * max(0, |d| - d_safe)^2`) with the current step penalty at 0.88 m, then measure whether it changes clearance, completion and lap time.
- A friction-circle bound `v^2 |kappa_path| <= mu * g` or a simple tire model, so cornering has a cost.
- `|kappa| < 1 / half_width` when generating the circuit, and a self-intersection test on both walls.
- Per-step logging for every episode, including failures, so off-track exits can be explained.
- A safety filter or monitor that checks track-limit and time-to-collision constraints outside the reward sum, instead of re-weighting penalties.

## Reproduction

```bash
git clone https://github.com/Devarajan-Maheshwaran/racer_lidar_ppo_f1tenth.git && cd racer_lidar_ppo_f1tenth
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\Activate.ps1
pip install -r requirements.txt                     # for the env, the tests and the experiment.py commands; the audit script needs none of it
python3 scripts/analyze_committed_rollouts.py       # prints the seed-101 table; rewrites artifacts/trajectory_audit.json and Figure 6 from the committed traces
python experiment.py preview                        # redraws artifacts/preview.svg (Figure 4): the scripted baseline's lap on the training circuit
python experiment.py exploit                        # v1 vs v2 round-trip arithmetic on the reward function, no training
pytest tests/
```

The audit script takes no arguments, uses only the Python standard library, never opens a checkpoint, and exits non-zero if its constants drift from `racing_env.py` or its reconstruction disagrees with the CSVs. `preview` and `exploit` need the installed environment but no checkpoint. The checkpoints in `artifacts/*.zip` and the training run (CPU, Python 3.13) are not needed for any of the above.

## License

MIT License, see [LICENSE](LICENSE).
