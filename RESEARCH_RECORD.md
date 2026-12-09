# F1TENTH-inspired racing simulator — Research and implementation record

This document preserves the detailed README from the previous project revision, including its results, equations, figures, numerical tables, simulator audit and reproduction instructions. The root [README](README.md) is the plain-language introduction. Read the sections here when you need the full technical account.

**Scope reminder:** this is a custom 2D simulator study. It is not a physical F1TENTH car, a real LiDAR deployment or a sim-to-real evaluation. The later scripted-controller diagnostics are kept separate from PPO checkpoint results.

---

# racer-lidar-ppo-f1tenth

![Python](https://img.shields.io/badge/Python-3.13-3776AB.svg?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.14-EE4C2C.svg?logo=pytorch&logoColor=white)
![Gymnasium](https://img.shields.io/badge/Gymnasium-1.4-008080.svg)
![Stable-Baselines3](https://img.shields.io/badge/Stable--Baselines3-2.9-EE7F2D.svg)
![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)
![track: Montmeló Mini, 114.64 m](https://img.shields.io/badge/track-Montmel%C3%B3_Mini%20%C2%B7%20114.64%20m-0b3d25)
![observation: 33-dim, 24 LiDAR rays](https://img.shields.io/badge/observation-33--dim%20%C2%B7%2024%20LiDAR%20rays-0b3d25)
![policy: PPO, 64x64 Tanh MLP](https://img.shields.io/badge/policy-PPO%20%C2%B7%2064x64%20Tanh%20MLP-0b3d25)
![evidence: saved checkpoints and trajectory audit](https://img.shields.io/badge/evidence-saved%20checkpoints%20%2B%20trajectory%20audit-0b3d25)

*PPO on 24 LiDAR rays in a custom F1TENTH-inspired 2D Frenet-frame simulator, with a scripted baseline and an audit of the saved trajectories (simulator only; no physical car or sim-to-real validation).*

A curiosity project about how PPO learns to drive a small simulator, and how reward choices can create unintended incentives. I trained a policy, compared it with a scripted controller, and audited the saved trajectories rather than trusting reward totals. A fast simulated lap reflects the reward and the simulator's assumptions as much as driving skill: the trained policies take the inside line, their closest approaches in the three audited PPO laps were approximately 5-20 mm inside the wall-penalty threshold, and nothing in the simulator makes that costly.

<img src="docs/assets/circuit_map.svg" alt="Labelled map of the training circuit: asphalt, walls, curbs at the corners, 41 control points, start/finish, a decorative pit lane and the named sections with their measured lengths and radii" width="1000"/>

Figure 1: the training circuit, drawn locally from the committed control points. Curbs mark the corners (curvature magnitude at least 0.07); 41 spline control points; start/finish; a decorative pit lane (the simulator has none).

## What this project is

| | Path | Role |
| :--- | :--- | :--- |
| <img src="docs/assets/icons/icon-env.svg" width="20" alt="environment"> | `racing_env.py` | Gymnasium environment: track spline, Frenet integrator, LiDAR, opponent, reward `v1`/`v2` |
| <img src="docs/assets/icons/icon-policy.svg" width="20" alt="training"> | `experiment.py` | PPO training, evaluation, scripted baseline, `v1`/`v2` reward probe, SVG/HTML writers |
| <img src="docs/assets/icons/icon-eval.svg" width="20" alt="tests"> | `tests/test_racing_env.py` | geometry, observation bounds, reward contract |
| <img src="docs/assets/icons/icon-audit.svg" width="20" alt="audit"> | `scripts/analyze_committed_rollouts.py` | the audit: rebuilds the geometry, projects the traces to $(s, d)$, writes the JSON and Figure 6 |
| <img src="docs/assets/icons/icon-data.svg" width="20" alt="artifacts"> | `artifacts/` | 6 checkpoints, 3 episode CSVs, 4 trajectory SVGs, HTML replay, audit JSON |
| <img src="docs/assets/icons/icon-reward.svg" width="20" alt="notes"> | `reward_contract.md`, `experiment_notes.md` | the reward's intended behaviour; findings in brief |

The seed-101 trajectory metrics can be reconstructed with the standard-library audit script. Multi-seed episode summaries come from the committed CSVs; training settings are documented in the experiment code.

Images: `experiment.py` writes the trajectory SVGs, the HTML replay and the CSVs; the audit script writes Figure 6; Figures 1, 3 and 5 were drawn locally from the committed geometry and traces (drawing code not in the repository); Figure 2 is hand-drawn.

## How one step works

<img src="docs/assets/architecture.svg" alt="System diagram: policy, action, Frenet integrator, track geometry and sensors form the environment loop; the reward feeds PPO training during training only; the bottom band is the offline audit of the committed CSVs and SVG traces" width="1000"/>

Figure 2: the environment loop (blue), reward and PPO training (red, yellow), and the offline audit (bottom band).

- **Observation** (33 floats in $[-1, 1]$): 24 LiDAR rays over 270 degrees ($8.0\ \mathrm{m}$, exact ray-segment hits on both walls), speed $v$, steering, heading error $\theta_e$, lateral offset $d$, curvature at $s$, $s + 4\ \mathrm{m}$ and $s + 8\ \mathrm{m}$ (clipped at $0.35$), and with traffic the opponent gap and relative speed. No previous action.
- **Action** ($[-1, 1]^2$): steering, low-pass filtered ($0.7$ old + $0.3$ new) and scaled to $0.45\ \mathrm{rad}$; acceleration $2.5\ \mathrm{m/s^2}$, speed clamped to $[-0.8, 4.0]\ \mathrm{m/s}$.
- **Integration:** kinematic bicycle in the Frenet frame, forward Euler, $\Delta t = 0.1\ \mathrm{s}$, wheelbase $L = 0.33\ \mathrm{m}$. No tire model.
- **Learning:** PPO, Tanh $[64, 64]$ MLP, CPU. Every committed policy was trained with `v2`; `v1`, the first reward design, is kept because its loophole is instructive (Finding 1).
- **Reward `v2`:** the per-step expression below, with $d$ in metres. The lap, off-track and collision terms terminate the episode; the collision and caused terms apply only with traffic (collision within $0.42\ \mathrm{m}$; caused = collision while the ego is more than $0.2\ \mathrm{m/s}$ faster). No speed or survival term; episodes truncate at 800 steps.

$$
r_t = 4\,\Delta s_t + 25\,\mathbf{1}[\text{lap}] - 1.5\,\mathbf{1}[\lvert d\rvert \ge 0.88] - 20\,\mathbf{1}[\lvert d\rvert > 1.0] - 2\,\mathbf{1}[\Delta s_t < 0] - 25\,\mathbf{1}[\text{collision}] - 10\,\mathbf{1}[\text{caused}]
$$

### The Frenet frame

<img src="docs/assets/frenet_frame.svg" alt="Frenet frame illustration: one corner to scale with the car 0.87 m inside, the tangent, normal, heading error, the 0.88 m and 1.0 m lines, and a chart of the progress multiplier 1 / max(0.5, 1 - kappa d) against kappa times d" width="1000"/>

Figure 3: one corner to scale with the car 0.87 m inside, and the progress multiplier of the first equation (dashed: without the 0.5 floor).

State $(s, d, \theta_e)$: arc length, signed lateral offset (positive toward the left normal) and heading error against the tangent; $\delta$ is the steering angle.

$$
\begin{aligned}
\dot{s} &= \frac{v\cos\theta_e}{\max(0.5,\ 1 - \kappa(s)\,d)}\\
\dot{d} &= v\sin\theta_e\\
\dot{\theta}_e &= \frac{v\tan\delta}{L} - \kappa(s)\,\dot{s}
\end{aligned}
$$

On the inside of a corner ($\mathrm{sign}\,d = \mathrm{sign}\,\kappa$) the divisor is below 1, so a metre driven earns more than a metre of centerline: $1 / (1 - 0.87 / 3.0) \approx 1.41$ at $d = 0.87\ \mathrm{m}$ in an $R = 3\ \mathrm{m}$ corner, up to 2 once $\kappa d \ge 0.5$. That is honest geometry (the inside line is shorter). The same divisor is also where the frame breaks down: at $1 - \kappa d = 0$ the Frenet coordinate mapping becomes locally singular. Tight curvature relative to track width also produces invalid offset-wall geometry on this circuit. These are related geometry limitations, but the 30-of-738 sample count ($\lvert\kappa\rvert > 1 / \text{half-width}$) is a curvature-width check, not a count of wall intersections. Both come back under limitations.

The floor is not free. Wherever $\kappa d > 0.5$ the simulated car's progress along $s$ no longer follows from its speed: a car holding 4.0 m/s at $d = 0.5$ on a $\kappa = 3$ corner advances 8 m/s in $s$, and from a standing start at that state the point it is drawn at moves at 5.7 m/s in the first step (measured; the known-speed test in the audit peaks at 5.6 m/s against 4.1 m/s with the fix). That is the mechanism behind the peak speeds above the cap in the committed PPO traces (6.64, 6.34 and 6.02 m/s against a 4.0 m/s cap, 45-48 steps each), reproduced by `python scripts/run_evaluation.py --speed-audit`. A second defect sits underneath it: one 0.1 s Euler step is too coarse where $1 - \kappa d$ is small, because $\Delta s = v\,\Delta t/(1 - \kappa d)$ spans the whole corner. The environment therefore now integrates the same equations without the floor over 20 substeps per control step and ends an episode with the reason `frenet_singular` once $1 - \kappa d$ falls to a validity margin of 0.05. The margin is part of the definition, not a tuning knob: near the fold the sampled, piecewise-linear `geometry()` is no longer a true offset of a smooth curve (its arc length per metre of $s$ is not $1 - \kappa d$), so a formally valid state at $1 - \kappa d = 0.01$ is drawn at about 20 m/s for $v = 4$; the baseline never gets closer than about 0.2 on either circuit, so the margin changes none of its laps. Away from that band the consistent mode keeps the drawn speed within 10% of $v$ (known-speed test: peak 4.1 m/s against the 4.0 m/s cap; the residual is a zero-mean mix of Euler error and the polyline metric, each about 2%). The committed results stay reproducible with the legacy dynamics (`--dynamics legacy`, `frenet_validity="clamp"`). The committed checkpoints were trained under the legacy dynamics.

## The circuit: "Montmeló Mini"

A closed Catmull-Rom spline through 41 control points, 114.64 m long and 2.0 m wide, about 1:40 the real Circuit de Barcelona-Catalunya (4.657 km). The section names are borrowed by driving character, not corner for corner, and the homage is mirrored: the real track runs clockwise, this one counter-clockwise. Lengths and radii are measured along the spline.

| Section | s (m) | Geometry |
| :--- | :--- | :--- |
| Main straight | 0-16 | 15.0 m; permits higher speeds under both controllers' configured limits |
| Turns 1-2, "Elf" | 16-52 | left 25 m tightening from R 2.6 m to 0.7 m, then right 10 m at R 0.9 m |
| "Campsa" infield | 52-69 | kinked straight, then a left hairpin of R 0.33 m ($\lvert\kappa\rvert = 3.05$); the inner-offset geometry is invalid here (see limitations) |
| Stadium complex | 69-90 | right 12 m (R 1.3 to 0.8 m), left 6 m (R 0.8 m), right 3 m (R 0.4 m), all curbed |
| "Curva Renault" sweep | 90-114 | left 23 m (R 0.7 to 2.7 m) back onto the straight |

<img src="artifacts/preview.svg" alt="Circuit de Barcelona-Catalunya Mini Circuit" width="850"/>

Figure 4: the circuit as `python experiment.py preview` renders it: curbs at the corners, start/finish, a decorative pit lane, and the scripted baseline's lap.

The held-out geometry evaluation perturbs the control points deterministically (109.59 m, $\lvert\kappa\rvert$ up to 3.17); it tests sensitivity to a changed curvature profile, not generalization to an independent or unseen track.

## Training and evaluation

| | |
| :--- | :--- |
| Algorithm | PPO (Stable-Baselines3 2.9.2), `MlpPolicy`, Tanh $[64, 64]$, CPU |
| Hyperparameters | learning rate $3\times 10^{-4}$, `n_steps` 1024, batch 64, 10 epochs, $\gamma$ 0.99, GAE 0.95, clip 0.2 |
| Training | seeds 11, 22, 33; 30,720 solo steps each (30 rollouts of 1024), then $+10{,}240$ with a `steady` opponent for the traffic checkpoints |
| Evaluation | frozen checkpoints on seeds 101, 202, 303 against a `weaver` opponent; at most 800 steps (80 s) per episode |
| Logged | per episode (CSV): completion, lap time, wall contacts, off-track exits, caused contacts, overtakes, reverse steps, distance. Per step: the $(x, y)$ of one completed lap per checkpoint (seed 101) as SVG, plus `artifacts/traffic_demo.html`. Not logged: training curves, per-step speed, failed episodes |

## Results

### The two laps, replayed

<img src="docs/assets/lap_replay.svg" alt="Animated replay of the solo PPO lap and the scripted baseline lap on the training circuit" width="1000"/>

Figure 5: the two committed traces at 4x, one keyframe per 0.1 s step. Red: solo PPO, 269 steps = 26.9 s. Yellow: scripted baseline, 773 steps = 77.3 s (its speed target is capped at 2.6 m/s, so not a like-for-like lap time).

### One lap in detail (evaluation seed 101)

`scripts/analyze_committed_rollouts.py` rebuilds the centerline, projects every trace point to $(s, d)$ and matches the CSV `distance` column to within 0.002 m on all four laps.

| Policy | Condition | Steps | Mean speed (m/s) | Mean progress $\dot{s}$ (m/s) | Peak $\lvert d\rvert$ (m) | Inside-corner share |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `pure_pursuit` (scripted baseline) | solo | 773 | 1.49 | 1.48 | 0.886 | 61.5% |
| PPO (`v2`, seed 11) | solo | 269 | 3.89 | 4.27 | 0.875 | 85.9% |
| PPO (`v2`, seed 11) | traffic, weaver | 265 | 3.87 | 4.33 | 0.873 | 86.6% |
| PPO (`v2`, seed 11) | held-out geometry | 254 | 3.85 | 4.32 | 0.860 | 85.5% |

Mean speed is reconstructed as $\lvert\Delta P\rvert / \Delta t$ from consecutive trace points because the environment's speed is not logged (medians 1.32, 4.00, 3.99, 3.99 m/s); inside-corner share is the fraction of steps with $\mathrm{sign}\,d = \mathrm{sign}\,\kappa$ among steps with $\lvert\kappa\rvert \ge 0.05$. Unrounded values: `artifacts/trajectory_audit.json`.

The baseline, named `pure_pursuit` in the code and CSVs (`curvature_feedforward` is accepted as an alias), is not the usual Pure Pursuit look-ahead construction but curvature feed-forward with heading and offset feedback and a curvature-dependent speed target, so its lap time is not a like-for-like reference:

$$
\begin{aligned}
\delta_{\mathrm{ff}} &= \arctan\left(L\,\kappa(s + 1.2\ \mathrm{m})\right)\\
u_{\mathrm{steer}} &= \mathrm{clip}\left(\frac{\delta_{\mathrm{ff}} - 1.4\,\theta_e - 0.8\,d}{0.45\ \mathrm{rad}},\ -1,\ 1\right)\\
v_{\mathrm{target}} &= \mathrm{clip}\left(\frac{2.8}{1 + 5\lvert\kappa\rvert},\ 1.0,\ 2.6\right)\ \mathrm{m/s}\\
u_{\mathrm{acc}} &= \mathrm{clip}\left(\frac{v_{\mathrm{target}} - v}{1.5},\ -1,\ 1\right)
\end{aligned}
$$

<img src="docs/assets/frenet_boundary_surfing.svg" alt="Diagnostic figure: lateral offset along the lap against the 0.88 m trigger and 1.0 m boundary, and centerline progress rate against the 4.0 m/s cap" width="1000"/>

Figure 6: lateral offset against the 0.88 m trigger and the 1.0 m boundary (top), and progress rate against the 4.0 m/s cap with the reconstructed speed (bottom), along the four audited laps. All trajectory images show completed laps only; none shows a failure or the `v1` reversing loophole.

| Solo PPO lap, 26.9 s | Traffic PPO lap, 26.5 s | Held-out PPO lap, 25.4 s |
| :---: | :---: | :---: |
| ![Solo](artifacts/solo_trajectory.svg) | ![Traffic](artifacts/traffic_trajectory.svg) | ![Held-out](artifacts/heldout_trajectory.svg) |

Figure 7: the three PPO laps of the table above, as `experiment.py` drew them when evaluating the checkpoints.

### Episode outcomes under each policy's own configuration (evaluation seeds 101, 202, 303)

Means over three evaluation seeds from the committed CSVs (`artifacts/solo_smoke.csv`, `traffic_smoke.csv`, `heldout_circuit.csv`); lap time over completed laps only.

> **Not a like-for-like comparison.** The scripted baseline's speed target is capped at 2.6 m/s,
> so its lap time is not comparable to the PPO policies'. The table reports what each policy did
> under its own configuration; it is not a speedup claim.

| Policy | Train steps | Completions | Lap time (s) | Wall contacts | Off-track exits |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Untrained | 0 | 0/3 | DNF | 1.00 | 1.00 |
| `pure_pursuit` | - | 3/3 | 77.30 | 1.00 | 0.00 |
| Solo PPO 11 / 22 / 33 | 30,720 each | 3/3 / 3/3 / 3/3 | 26.90 / 26.97 / 29.20 | 0.00 / 0.33 / 0.00 | 0.00 / 0.00 / 0.00 |
| Traffic PPO 11 / 22 / 33 | 40,960 | 1/3 / 3/3 / 2/3 | 26.50 / 26.97 / 27.75 | 0.67 / 1.00 / 2.00 | 0.67 / 0.00 / 0.33 |
| Held-out PPO 11 / 22 / 33 | frozen | 3/3 / 3/3 / 2/3 | 25.40 / 25.80 / 26.85 | 0.00 / 0.00 / 1.67 | 0.00 / 0.00 / 0.33 |

Wall contacts and off-track exits count entries into the two regions, not physical collisions. Four trained-PPO episodes ended off-track, each with one exit and no caused contact: traffic seed 11 on evaluation seeds 202 (90.47 m) and 303 (91.61 m), traffic seed 33 on 303 (90.80 m), held-out seed 33 on 202 (88.23 m); their traces were not saved, so I cannot say how they left the track. The untrained policy leaves after about 17 m in every seed. Caused contacts are 0 in every episode.

## What the trajectories show

Three findings, at three levels of evidence.

**1. `v1`, the first reward, had a displacement loophole (demonstrated on the reward function).** `v1` pays $4\,\lvert\Delta s\rvert$ per step, so reversing over driven track earns as much as new track. I checked whether the reward could be increased without completing a lap and confirmed the forward-reverse loophole with a deterministic probe. `python experiment.py exploit` calls the reward function directly with ten prescribed $+0.1 / -0.1\ \mathrm{m}$ progress pairs: `v1` returns `+8.000`, `v2` returns `-20.000`. That is not an environment rollout and no `v1` checkpoint is kept, so it is not shown as a learned exploit; `v1` stays in the code as a demonstration.

**2. The `v2` policies prefer the inside of corners (observed).** Inside for 85.5-86.6% of corner steps against 61.5% for the baseline, with $\dot{s}$ above 4.0 m/s on 64-69% of steps. The latter is not a speed-cap violation: $\dot{s} = v\cos\theta_e / (1 - \kappa d)$ exceeds the speed on the inside because that line is shorter (Figure 3). A shorter line is also a faster lap, so this is consistent with the progress objective. The missing tire model allows aggressive cornering without a tire-force or lateral-acceleration constraint.

**3. The `v2` policies run just inside the wall-penalty threshold (observed).** Peak $\lvert d\rvert$ in the three audited laps is 0.875, 0.873 and 0.860 m, within 5.2, 7.3 and 19.6 mm of the 0.88 m trigger, with no wall contact recorded; the baseline crosses it (0.886 m). A per-step penalty above 0.88 m and none below it would produce exactly this; I did not move the threshold and retrain, so it is consistency with the reward structure, not causal proof.

### Checkpoint evaluation (legacy reproduction and cross-dynamics run)

`python experiment.py evaluate-checkpoints` loads the committed checkpoints read-only and evaluates each under the configuration it was trained in. Under `--dynamics legacy` the nine checkpoints reproduce the committed seed-101 rows of `solo_smoke.csv`, `traffic_smoke.csv` and `heldout_circuit.csv` on completion, lap time, wall contacts, track-limit violations, caused contacts, overtakes, reverse steps and distance (`artifacts/checkpoint_evaluation_legacy/checkpoint_evaluation.csv`); in those laps `1 - \kappa d` reaches 0.086 at best and -0.248 at worst, i.e. one committed lap crossed the fold, which the floor absorbed silently. Running the same legacy-trained checkpoints under `--dynamics consistent` is a cross-dynamics evaluation, not a validation of those policies. In the first such run, made before the validity margin existed (`artifacts/checkpoint_evaluation_consistent/checkpoint_evaluation.csv`), 2/9 complete and 7/9 terminate with `frenet_singular` at 77-79% progress; two of the runs reach drawn speeds of 7.3 and 9.9 m/s in the last steps before the fold, which is the polyline effect the margin now converts into an earlier, explicit termination. Both runs used evaluation seed 101 only; the 27-row runs below cover all three evaluation seeds.

With `evaluate-checkpoints` updated to all three evaluation seeds (`101`, `202`, `303`) and `frenet_validity_margin = 0.05` active in consistent mode (`artifacts/checkpoint_evaluation_legacy_v2/checkpoint_evaluation.csv` and `artifacts/checkpoint_evaluation_consistent_v2/checkpoint_evaluation.csv`; the earlier CSVs remain as the pre-margin seed-101 record), `--dynamics legacy` reproduces 27/27 committed rows on all logged metrics, and all four historical DNFs (`traffic_seed_11` on `202` at 90.47 m and `303` at 91.61 m, `traffic_seed_33` on `303` at 90.80 m, `heldout_seed_33` on `202` at 88.23 m) terminate with `track_limit`. Under `--dynamics consistent` (a cross-dynamics evaluation of the legacy-trained checkpoints, not a validation), 3/27 complete (`traffic_seed_22` on all three seeds, 26.8 s conditional on completion), 24/27 terminate with `frenet_singular`, 0 terminate with `track_limit`, and the maximum drawn Cartesian speed across all 27 runs is 4.72 m/s (with `frenet_floor_steps == 0` everywhere); that maximum occurs in the last valid steps before a `frenet_singular` termination, where $1 - \kappa d$ is between the 0.05 margin and about 0.15 and the sampled geometry still draws up to 18% above $v$, the residual the margin bounds rather than removes.

## Limitations and next steps

No tire forces (so no lateral-acceleration limit), no sensor noise on the ideal rays, one scripted opponent, curvature inputs clipped at $0.35$ against a track maximum of 3.05, and invalid inner-wall geometry: 30 of 738 samples (4.1%) have $\lvert\kappa\rvert > 1 / \text{half-width}$, a curvature-width check on which the inner offset curve is locally invalid, while the audit's wall-polygon test separately finds 1 inner-wall and 3 outer-wall self-intersections on the training circuit (the unit test checks the centerline only). Only the four seed-101 laps were traced for the committed results, so there are no training curves or committed traces of the failed PPO episodes; `scripts/run_evaluation.py` now records a per-step trace for every episode it runs, failures included, under `artifacts/instrumented/`. For scale: holding 4.0 m/s on the centerline needs $v^2\lvert\kappa\rvert$ of $5.6\ \mathrm{m/s^2}$ where $\lvert\kappa\rvert = 0.35$ (38.8% of the track), $16\ \mathrm{m/s^2}$ where $\lvert\kappa\rvert = 1$ and $49\ \mathrm{m/s^2}$ at the maximum, against $\mu g$ of roughly $8$ to $11\ \mathrm{m/s^2}$ for $\mu$ of 0.8 to 1.1. A centerline calculation, not a measurement of the policies; it is why I make no claim about real hardware.

Nothing below is implemented; each is an experiment with a trade-off:

- Progress alternatives to $\Delta s$: clamp $1 / (1 - \kappa d)$ at 1 (removes the inside-line bonus but changes the integrated motion, since $s$ and $\theta_e$ share the term); reward Euclidean travel $\lvert\Delta P\rvert$ (pays for any movement, including wiggling and reversing); reward $v\cos\theta_e\,\Delta t$ (avoids both, but a lap's reward then depends on the line driven).
- Compare a smooth proximity penalty (for example $c\,\max(0, \lvert d\rvert - d_{\mathrm{safe}})^2$) with the current step penalty at 0.88 m, then measure whether it changes clearance, completion and lap time.
- A friction-circle bound $v^2\lvert\kappa_{\mathrm{path}}\rvert \le \mu g$, or a simple tire model.
- Retrain under the consistent dynamics, and on circuits generated with $\lvert\kappa\rvert < 1 / \text{half-width}$ (`make_track_spec` refuses designs that fold, and `TrackSpec.validate()` now tests both walls).
- A safety filter or monitor outside the reward sum.

## Reproduction

```bash
git clone https://github.com/Devarajan-Maheshwaran/racer_lidar_ppo_f1tenth.git && cd racer_lidar_ppo_f1tenth
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\Activate.ps1
pip install -r requirements.txt                     # for the env, the tests and the experiment.py commands; the audit script needs none of it
python3 scripts/analyze_committed_rollouts.py       # prints the seed-101 table; rewrites artifacts/trajectory_audit.json and Figure 6
python experiment.py preview                        # redraws artifacts/preview.svg (Figure 4)
python experiment.py exploit                        # v1 vs v2 round-trip arithmetic on the reward function, no training
pytest tests/                                       # 46 tests collected via .venv/Scripts/python.exe -m pytest --collect-only (pytest 9.2.0): env contract, geometry table, Frenet validity, speed identity, traces
python scripts/run_evaluation.py --speed-audit      # re-derives the committed-trace speeds; PASS/FAIL on the known-speed test
python scripts/run_evaluation.py --out artifacts/instrumented_rerun   # per-step traces + summary for the scripted baseline and a random policy
# PPO checkpoints (needs the pinned environment above: Python 3.13, torch 2.14.1 CPU build, sb3 2.9.2):
python experiment.py evaluate-checkpoints --dynamics legacy      --out artifacts/checkpoint_evaluation_local_legacy      # fresh directory; expect the 27 rows of artifacts/checkpoint_evaluation_legacy_v2
python experiment.py evaluate-checkpoints --dynamics consistent --out artifacts/checkpoint_evaluation_local_consistent  # fresh directory; compare with artifacts/checkpoint_evaluation_consistent_v2
```

The audit script needs only the standard library and no checkpoint, and exits non-zero if its constants drift from `racing_env.py` or its reconstruction disagrees with the CSVs. `evaluate-checkpoints` and the evaluation runner refuse an output directory that already holds a run, which is why the commands above name fresh directories rather than the committed ones. `experiment.py` defaults to `--dynamics legacy`, so every command above reproduces the committed files (`preview` regenerates Figure 4 byte for byte, `evaluate-checkpoints` the committed CSV rows); `--dynamics consistent` selects the audited fix for new runs and is printed on every invocation, with a notice when a command would replace committed artifacts. The `RacingEnv` class itself defaults to the consistent dynamics for new code. `evaluate-checkpoints --trace` additionally writes the evaluation runner's compact per-step CSV for every checkpoint episode, failures included (`traces/` under the output directory); the committed `_v2` runs predate that option and hold summaries only. `preview`, `exploit` and the evaluation runner need the installed environment but no checkpoint. `evaluate-checkpoints` loads the six committed checkpoints read-only, evaluates each under the configuration it was trained in (solo: no traffic, train circuit; traffic and held-out: `weaver` opponent) and writes one CSV to a new directory; it never trains and never writes into `artifacts/` itself. Every row carries `trained_dynamics` (always `legacy` for the committed checkpoints) and `eval_dynamics`, so a run under the consistent dynamics is a cross-dynamics evaluation, not a validation of that policy. Both the pre-margin seed-101 runs and the 27-row `_v2` runs were made with Python 3.13.7, torch 2.14.1+cpu, stable-baselines3 2.9.2, numpy 2.5.4 and gymnasium 1.4.0 on Windows 11 (CPU); the training run (CPU, Python 3.13) is not needed for any of the above.

## Later instrumented diagnostic runs

The repository also contains three later instrumented runs. They are useful checks of the simulator and scripted controller, but they are **not additional PPO training or PPO robustness results**.

### Scripted and random policies on the original circuits

[`artifacts/instrumented/`](artifacts/instrumented/) contains 24 episodes: the scripted Pure Pursuit controller and a random policy, each tested on the training and deterministically perturbed circuit, under both the legacy and consistent dynamics, with three evaluation seeds per setting. The scripted controller completed all 12 episodes; the random policy completed none. This run used ideal LiDAR input (no added noise or dropout).

### Scripted controller on generated circuits

[`artifacts/instrumented_generalisation/`](artifacts/instrumented_generalisation/) contains 18 episodes of the scripted controller on three deterministically generated circuits, under both dynamics settings and three evaluation seeds. All 18 completed without wall contacts or track-limit violations. This is a scripted-baseline geometry check, not evidence that the PPO policy generalizes to unseen tracks.

### Scripted-controller sensor perturbation

[`artifacts/instrumented_sensor_robustness/`](artifacts/instrumented_sensor_robustness/) contains three episodes of the scripted controller on the training circuit using the consistent dynamics, with LiDAR noise (standard deviation 0.05) and 20% ray dropout. All three completed; the run recorded three wall-contact entries. This does not test PPO robustness to sensor noise.

The configurations are recorded in each directory's `run_config.json`, and summaries are in `summary.json`. Do not pool these runs with the saved PPO checkpoint evaluations: they use different policies and answer different questions.

## License

MIT License, see [LICENSE](LICENSE).
