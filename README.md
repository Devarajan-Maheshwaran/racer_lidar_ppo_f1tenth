# PPO LiDAR Racing on a Custom F1TENTH-Scale Simulator, and a Reward-Shaping Post-Mortem

![simulator: custom RacingEnv, not f1tenth_gym](https://img.shields.io/badge/simulator-custom_RacingEnv,_not_f1tenth__gym-8a6d3b.svg)
![Python](https://img.shields.io/badge/Python-3.13.7-3776AB.svg?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.14.1%2Bcpu-EE4C2C.svg?logo=pytorch&logoColor=white)
![Gymnasium](https://img.shields.io/badge/Gymnasium-1.4.0-008080.svg)
![Stable-Baselines3](https://img.shields.io/badge/Stable--Baselines3-2.9.2-EE7F2D.svg)
![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)

**What this is.** A curiosity-driven, hobby-scale project: a small PPO agent
(stable-baselines3) learns to drive a custom **F1TENTH-scale** (wheelbase
`0.33 m`) **2D Gymnasium environment**, `RacingEnv` in `racing_env.py`. The car
is an **Ackermann kinematic bicycle model** integrated in a **Frenet frame**
along a closed Catmull-Rom spline, sensed by a **24-ray, 270-degree analytic
ray-casting** LiDAR. It is **not** the external C++/ROS `f1tenth_gym` package,
has no engine, tire, or sensor noise model, and never touched a physical car.
Everything below is grounded in the code and the committed artifacts; where
evidence is missing, the README says so.

The reason the repository exists is a small, concrete observation about reward
shaping: after the first obvious exploit was patched, the optimizer did not
learn "realistic racing" -- it found the next gap in the specification. The
post-mortem in Section 4 is the centerpiece; the racing results are context.

---

## 1. The actual pipeline

```
  +------------------------+   obs_t: 33 floats in [-1, 1]   +----------------------------+
  |  RacingEnv             | --------------------------------> |  PPO MlpPolicy (SB3 2.9.2)  |
  |  (racing_env.py)       |                                   |  actor : 33-64-64-Tanh-2    |
  |  Frenet Ackermann      |   a_t = [steer_cmd, accel_cmd]    |  critic: 33-64-64-Tanh-1    |
  |  bicycle, dt = 0.1 s   | <--------------------------------- |  deterministic predict      |
  +------------------------+     both components in [-1, 1]     +----------------------------+
          |                                                                ^
          |  step internals (racing_env.py:444-510)                        |  gradient updates
          v                                                                |  only in train-solo / train-traffic
  a_t[0] -> steering <- 0.7*steering + 0.3*a_t[0]*0.45 rad                 (:448)
  a_t[1] -> speed     <- clip(speed + a_t[1]*2.5*dt, -0.8, 4.0) m/s         (:449-455)
  state (s, d, theta_e):                                                    (:458-466)
      ds       = speed * cos(theta_e) * dt / max(0.5, 1 - kappa(s) * d)
      dd       = speed * sin(theta_e) * dt
      dtheta_e = (speed * tan(steering) / L - kappa(s) * ds/dt) * dt
  hazards:   wall = abs(d) >= 0.88,  out = abs(d) > 1.0,  collision/caused (traffic only)   (:400-410)
  reward v2: 4.0*ds + 25.0*lap - 1.5*wall - 20.0*out - 25.0*collision - 10.0*caused - 2.0*reverse   (:433-441)
  done:       terminated = lap or out or collision;  truncated at 800 steps (80 s)             (:500-501)
  obs_{t+1}:  [ 24 LiDAR ranges / 8.0 | speed/4.0 | steering/0.45 | theta_e/pi | d/1.0 |
                kappa(s)/0.35 | kappa(s+4 m)/0.35 | kappa(s+8 m)/0.35 | gap/L | (v_opp - v)/4.0 ]   (:365-398)
```

| Component | Value | Where |
| :--- | :--- | :--- |
| Observation | `Box(-1, 1, (33,), float32)`; 24 LiDAR beams uniformly spaced over `[-135, +135]` deg, range `/8.0`; 9 state/curvature/traffic channels | `racing_env.py:288`, `:289-291`, `:365-398` |
| Action | `Box(-1, 1, (2,), float32)` = `[steering_command, acceleration_command]` | `racing_env.py:287`, `:446-455` |
| Dynamics | wheelbase `L = 0.33 m`, `dt = 0.1 s`, speed in `[-0.8, 4.0] m/s`, acceleration `2.5 m/s^2`, max steering `0.45 rad`, steering low-pass `0.7/0.3` | `racing_env.py:255-262`, `:448` |
| Track | closed Catmull-Rom spline through 41 control points x 18 samples = 738 centreline samples; lap length `114.64 m`; half-width `1.0 m`; a "held-out" circuit is a deterministic perturbation of the same control points | `racing_env.py:17-24`, `:183-247` |
| LiDAR | analytic ray/segment intersection against both wall polylines; opponent rendered as a `0.24 m` radius disc | `racing_env.py:151-178`, `:329-363` |
| Episode | `max_steps = 800`; terminates on lap completion, leaving the track, or collision | `racing_env.py:271`, `:500-501` |
| Algorithm | PPO, `MlpPolicy`, `device="cpu"`, `n_envs = 1` | `experiment.py:24-45` |
| Policy network | Tanh MLPs, separate actor and critic, `pi = [64, 64]`, `vf = [64, 64]` | `experiment.py:27-28` |
| PPO hyperparameters | `learning_rate = 3e-4`, `n_steps = 1024`, `batch_size = 64`, `n_epochs = 10`, `gamma = 0.99`, `gae_lambda = 0.95`, `clip_range = 0.2`, `ent_coef = 0.0`, `vf_coef = 0.5`, `max_grad_norm = 0.5`, no TensorBoard logging | `experiment.py:32-44`; identical values are serialized inside each checkpoint |
| Seeds | training `11, 22, 33` (plus `999` for the untrained baseline); evaluation `101, 202, 303` | `experiment.py:18-19` |
| Budget | solo: `30,720` steps per seed (30 rollouts x 1024); traffic: `+10,240` steps (`40,960` cumulative). The code requests 30,000 / 10,000; PPO rounds up to `n_steps` multiples | `experiment.py:20-21`; checkpoint `num_timesteps` |

Every value in this table was checked against the `data` record serialized
inside the six committed checkpoints; they agree.

---

## 2. The reward function, exactly

`RacingEnv._reward` (`racing_env.py:412-441`) returns `sum(terms)`. Two
profiles exist; **only `v2` was ever trained** (`train_solo` and
`train_traffic` hard-code `reward_profile="v2"`, `experiment.py:443`, `:499`).

| Term | v1 (flawed probe) | v2 (training contract) | Flag definition | Code |
| :--- | :--- | :--- | :--- | :--- |
| progress | `+4.0 * abs(ds)` | `+4.0 * ds` | `ds` = signed centreline arc-length advanced this step | `:424`, `:434` |
| lap bonus | `+25.0 * lap` | `+25.0 * lap` | `floor(max(0, s) / L)` increments (terminates) | `:425`, `:435`, `:472-473` |
| wall proximity | `0.0` | `-1.5 * wall` | `abs(d) >= half_width - 0.12 = 0.88`, **per step**, no termination | `:426`, `:436`, `:402` |
| out of track | `-2.0 * out` | `-20.0 * out` | `abs(d) > 1.0`, **per step**, terminates | `:427`, `:437`, `:403` |
| collision | `-2.0 * collision` | `-25.0 * collision` | distance to opponent `< 0.42 m` (traffic only), terminates | `:428`, `:438`, `:408` |
| caused contact | `0.0` | `-10.0 * caused` | collision **and** `speed > v_opp + 0.2` | `:429`, `:439`, `:409` |
| reverse | `0.0` | `-2.0 * (ds < 0)` | per step with negative progress | `:430`, `:440` |

```python
# racing_env.py:432-441 (v2)
else:
    terms = {
        "progress": 4.0 * delta_progress,
        "lap": 25.0 * float(lap_event),
        "wall": -1.5 * float(wall),
        "out": -20.0 * float(out),
        "collision": -25.0 * float(collision),
        "caused": -10.0 * float(caused),
        "reverse": -2.0 * float(delta_progress < 0.0),
    }
return float(sum(terms.values())), terms
```

Terms that do **not** exist in either profile: a velocity bonus, a per-step
survival/alive bonus, a steering or smoothness penalty, and a LiDAR-clearance
penalty. Speed is rewarded only through `ds`, which is proportional to
`speed * cos(theta_e)`. There is therefore no idle or slow-crawl attractor in
`v2`; reward is strictly tied to forward progress.

---

## 3. Evaluation results as committed

All numbers are from the three committed CSVs (one row per episode; three
deterministic evaluation seeds per checkpoint; `deterministic=True`). The
`+-` is the population standard deviation over the three seeds.

| Policy | Training steps | Completion | Lap time (completed laps) | Wall contacts | Track-limit violations | Caused contacts | Overtakes | Reverse steps | Net progress |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Untrained (seed 999 init) | 0 | 0/3 | DNF | 1.00 +- 0.00 | 1.00 +- 0.00 | 0.00 | 0.00 | 0.00 | 17.63 m |
| Pure pursuit (scripted) | - | 3/3 | 77.30 s | 1.00 +- 0.00 | 0.00 +- 0.00 | 0.00 | 0.00 | 0.00 | 114.75 m |
| Solo PPO, seed 11 | 30,720 | 3/3 | 26.90 s | 0.00 +- 0.00 | 0.00 +- 0.00 | 0.00 | 0.00 | 0.00 | 114.92 m |
| Solo PPO, seed 22 | 30,720 | 3/3 | 26.97 s | 0.33 +- 0.47 | 0.00 +- 0.00 | 0.00 | 0.00 | 0.00 | 114.76 m |
| Solo PPO, seed 33 | 30,720 | 3/3 | 29.20 s | 0.00 +- 0.00 | 0.00 +- 0.00 | 0.00 | 0.00 | 0.00 | 114.92 m |
| Traffic PPO, seed 11 (weaver) | 40,960 | 1/3 | 26.50 s | 0.67 +- 0.47 | 0.67 +- 0.47 | 0.00 | 1.00 +- 0.00 | 1.00 +- 1.41 | 98.92 m |
| Traffic PPO, seed 22 (weaver) | 40,960 | 3/3 | 26.97 s | 1.00 +- 0.00 | 0.00 +- 0.00 | 0.00 | 1.00 +- 0.00 | 0.00 | 114.89 m |
| Traffic PPO, seed 33 (weaver) | 40,960 | 2/3 | 27.75 s | 2.00 +- 0.82 | 0.33 +- 0.47 | 0.00 | 1.00 +- 0.00 | 1.00 +- 1.41 | 106.90 m |
| Held-out, traffic PPO seed 11 | frozen | 3/3 | 25.40 s | 0.00 +- 0.00 | 0.00 +- 0.00 | 0.00 | 1.00 +- 0.00 | 0.00 | 109.69 m |
| Held-out, traffic PPO seed 22 | frozen | 3/3 | 25.80 s | 0.00 +- 0.00 | 0.00 +- 0.00 | 0.00 | 1.00 +- 0.00 | 0.00 | 109.98 m |
| Held-out, traffic PPO seed 33 | frozen | 2/3 | 26.85 s | 1.67 +- 0.47 | 0.33 +- 0.47 | 0.00 | 1.00 +- 0.00 | 0.67 +- 0.94 | 102.65 m |

Notes on reading the table:

- The held-out seed 33 row (2/3, eval seed 202 DNF with 2 wall contacts) was
  present in `artifacts/heldout_circuit.csv` but omitted from the previous
  version of this README. It is included here.
- "Wall contacts" counts **rising edges** (`wall and not previous_wall`,
  `racing_env.py:482-483`), so one continuous scrape is 1, not 80. The reward's
  wall penalty is per step and is a different quantity.
- The pure-pursuit baseline is deliberately slow: its target speed is
  `clip(2.8 / (1 + 5*abs(kappa)), 1.0, 2.6) m/s` (`experiment.py:57`), whereas
  PPO may command up to `4.0 m/s` and the simulator has no cornering limit
  (Section 4.2). The 77.3 s vs 27 s lap times therefore reflect the baseline's
  speed cap as much as path choice, and are not a like-for-like comparison.
- Traffic training ran against a `steady` opponent (`experiment.py:499`) and
  was evaluated against a `weaver` (`:511`, `:589`).
- The "held-out" circuit is not an independent track: it is the same 41 control
  points scaled and sinusoidally shifted (`racing_env.py:228-234`), so
  zero-shot transfer here means "robust to a smooth perturbation", not "new
  circuit".

---

## 4. Reward-shaping post-mortem

Two things went wrong, in sequence. The first was found by inspection and a
synthetic probe; the second is visible in the committed evaluation rollouts.

### 4.1 Iteration 1: `v1` paid for distance, not progress

`v1` rewarded `4.0 * abs(ds)`. Reversing over track already covered is
indistinguishable from covering new track:

```
  forward step, ds = +0.1 m :  +0.40
  reverse step, ds = -0.1 m :  +0.40          (abs())
  10 round trips             :  +8.00   with zero net progress
```

The same arithmetic under `v2` (`+4.0*ds` plus the `-2.0` reverse penalty):

```
  forward step, ds = +0.1 m :  +0.40
  reverse step, ds = -0.1 m :  -2.40
  10 round trips             : -20.00
```

These numbers come from `python experiment.py exploit` (`experiment.py:402-413`)
and are reproduced, without the simulator, by
`scripts/analyze_committed_rollouts.py` (`reward_probe` in
`artifacts/trajectory_audit.json`). The probe calls `_reward()` directly with
synthetic `ds` values; it demonstrates a property of the formula, not a
rollout. **No policy was ever trained under `v1`**, and the repository contains
no recording of any agent performing the oscillation. The `v1 -> v2` change
also added the per-step wall-proximity penalty (`-1.5` at `abs(d) >= 0.88`)
and raised the out/collision penalties (`racing_env.py:433-441`).

### 4.2 Iteration 2: what `v2` PPO actually learned

The four committed trajectory SVGs embed the per-step `(x, y)` ego position of
one recorded rollout each (evaluation seed 101). `scripts/analyze_committed_rollouts.py`
rebuilds the centreline in pure Python, projects every point into the Frenet
frame, and verifies itself against the CSV `distance` column (agreement within
`0.002 m` on all four traces; `artifacts/trajectory_audit.json`).

| Rollout (eval seed 101) | Steps | Mean ds/dt | Median chord speed | Mean abs(d) | Max abs(d) | Gap to 0.88 m trigger | Steps inside the corner (abs(kappa) >= 0.05) | Steps with ds/dt > 4.0 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Pure pursuit baseline | 773 | 1.48 m/s | 1.32 m/s | 0.062 m | 0.886 m | crosses it (its one wall contact) | 61.5% | 0% |
| Solo PPO, seed 11 | 269 | **4.27 m/s** | 4.00 m/s | 0.347 m | **0.875 m** | **5 mm** | **85.9%** | 67% |
| Traffic PPO, seed 11 | 265 | **4.33 m/s** | 3.99 m/s | 0.420 m | **0.873 m** | **7 mm** | **86.6%** | 64% |
| Traffic PPO, seed 11, held-out | 254 | **4.32 m/s** | 3.99 m/s | 0.412 m | **0.860 m** | **20 mm** | **85.5%** | 69% |

Over all steps (straights included), the PPO laps are on the inside of the
local corner 71-78% of the time versus 58% for the baseline. The reconstructed
`v2` reward of the solo lap is 484.9, of which progress contributes 459.9
(94.8% of the gross positive), lap bonus 25.0, wall 0.0, reverse 0.0.

![Frenet lateral offset and progress rate](docs/assets/frenet_boundary_surfing.svg)

*Figure 1. Reconstructed from `artifacts/solo_trajectory.svg`,
`traffic_trajectory.svg`, `heldout_trajectory.svg` and `preview.svg`
(evaluation seed 101). Top: lateral offset `abs(d)` along the lap against the
wall-penalty trigger (0.88 m) and the track boundary (1.00 m). Every PPO peak
stops just below the trigger. Bottom: Frenet progress rate `ds/dt` against the
`4.0 m/s` speed cap and the reconstructed Cartesian chord speed.*

![Solo PPO trajectory](artifacts/solo_trajectory.svg)

*Figure 2. The recorded solo lap of seed 11 (`artifacts/solo_trajectory.svg`,
26.9 s): the policy holds the inside of every corner.*

![Held-out trajectory](artifacts/heldout_trajectory.svg)

*Figure 3. The same traffic checkpoint on the perturbed held-out circuit
(`artifacts/heldout_trajectory.svg`, 25.4 s).*

Two mechanisms produce this behaviour, and the reward does not discourage
either:

1. **The Frenet denominator.** Centreline progress is integrated as
   `ds = v * cos(theta_e) * dt / max(0.5, 1 - kappa * d)` (`racing_env.py:458-459`).
   On the inside of a corner (`kappa * d > 0`) the same Cartesian speed yields
   more centreline progress; at the floor (`kappa * d >= 0.5`) it yields twice
   as much. The track reaches `abs(kappa) = 3.05`, 38.8% of its samples have
   `abs(kappa) > 0.35` (the observation clip), and in the infield bends
   `kappa * d` reaches 0.5-0.9, so the floor is active. That is how
   the laps record **4.27-4.33 m/s of centreline progress while the bicycle
   speed is capped at 4.0 m/s** (`ds/dt > 4.0` on 64-69% of steps). This part
   is geometrically honest -- the inside line really is shorter -- and the
   reward is faithfully paying for it.
2. **No tire-grip model.** Yaw rate is `v * tan(steering) / L` with no
   lateral-acceleration bound (`racing_env.py:461`), so a hairpin can be taken
   at full speed. A physical F1TENTH could not; the simulator can. The reward
   never penalizes cornering speed, and the observation's curvature channels
   saturate at `abs(kappa) > 0.35`, so the policy cannot even tell a tight
   corner from a tighter one.

Term by term, under `v2`:

| Term | Why the learned line is locally optimal |
| :--- | :--- |
| `+4.0 * ds` | Maximized by `v = 4.0` always (no speed-dependent cost) **and** by `kappa * d > 0` (inside line). Both push to "flat out on the inside". |
| `-1.5 * wall` at `abs(d) >= 0.88` | A step function. The optimum is `abs(d) -> 0.88` from below: all of the inside-line gain, none of the penalty. The laps peak at 0.875, 0.873 and 0.860 m. |
| `-20.0 * out`, terminates | Never triggered in any recorded PPO lap; 0 track-limit violations on every completed lap. |
| `+25.0 * lap`, terminates | Single-lap objective; nothing after the line matters. |
| `-2.0 * reverse` | Closes the `v1` farm; 0 reverse steps on every completed PPO lap. |
| `-25.0 * collision`, `-10.0 * caused` | Traffic only. `caused` is a speed threshold (`v > v_opp + 0.2`), so a slow rear-end is "not at fault"; both terminate, so they only differ on the last step. Not reconstructible from the SVGs; the CSVs show 0 caused contacts. |

What the artifacts **do not** show: any training-time curve, any per-step
reward log, any episode in which a policy farmed `v1`. The repository has no
TensorBoard/Monitor logs (`tensorboard_log=None` in all six checkpoints), no
GIF/MP4, and `rollout()` discards `info["reward_terms"]` (`experiment.py:85`).
The per-step evidence is one deterministic evaluation rollout per checkpoint
(seed 101). Section 4.1 is a property of a formula; Section 4.2 is four laps.

---

## 5. Known simulator and evaluation limitations

These are properties of the code, listed so nobody reads more into the numbers
than they carry.

- **Geometry.** The inner wall folds where `abs(kappa) > 1 / half_width`
  (30 of 738 samples, 4.1%); both wall polylines self-intersect in places
  (outer 3, inner 1 crossings on the train circuit); non-neighbouring
  centreline sections come as close as `0.89 m` with a `2.0 m` ribbon, so the
  ribbon overlaps itself in the infield and LiDAR rays hit the adjacent
  section's walls. The unit test for self-intersection checks the centreline
  only (`tests/test_racing_env.py`).
- **Dynamics.** Kinematic bicycle, no slip, no grip limit, no actuator delay
  beyond the steering low-pass, no sensor noise. The Frenet-to-Cartesian map
  degenerates where `kappa * d -> 1`, so per-step Cartesian chord speed
  reconstructed from positions is only a proxy for `v` when `abs(kappa * d)`
  is small; medians are reliable, individual infield steps are not.
- **LiDAR.** 24 rays over 270 degrees, `8 m` range, exact distances, no
  occlusion beyond the opponent disc.
- **Traffic.** One scripted opponent (`steady` or `weaver`), trained against
  one and evaluated against the other.
- **Metrics.** `wall_contacts` is a rising-edge count; the reward penalty is
  per step. "Lap time" is `step_count * dt` at the termination step.
- **Evaluation.** Three seeds per checkpoint, one lap each, deterministic
  policy; the held-out circuit is a perturbation of the training circuit.
- **Reproducibility across platforms.** Checkpoints were produced on Windows
  with Python 3.13.7 and `torch 2.14.1+cpu`; replaying them on another OS or
  torch build may shift trajectories by a step or two against the committed
  CSVs.

---

## 6. Why heuristic reward tuning fails

The reward function is a proxy specification: a hand-written scalar that
stands in for "drive the lap quickly and stay on the track". Goodhart's law is
the observation that once a measure becomes the target, it stops being a good
measure -- and a scalar reward is exactly a measure turned into a target.

Both iterations above are instances of the same pattern. In `v1`, the proxy
disagreed with the intent on one point (direction), and the disagreement was
enough to define a whole behaviour. In `v2`, the proxy agrees with the intent
everywhere the simulator is faithful, but the simulator is not faithful: it
has no notion of tire grip, and its progress accounting rewards the inside
line, which is correct geometry. The optimizer went to the inside at full
speed. Re-weighting the wall penalty, adding a curvature-dependent speed
penalty, or clipping `kappa` in the observation would each relocate the
boundary the policy surfs (`0.88 m` today, some other number tomorrow); none
of them states what is actually wanted, which is a set of conditions that must
hold on every step regardless of what the reward says.

---

## 7. Takeaways: why scalar reward patching is whack-a-mole

Fixing the obvious `v1` sign bug did not produce racing; it moved the policy
to the next gap, where unmodeled tire physics and the `1 - kappa * d` Frenet
denominator let it buy progress by riding the inside of corners at the speed
cap, stopping 5-20 mm short of the `0.88 m` penalty boundary. Each patch was a
reaction to a behaviour we happened to observe, in a simulator we happened to
be running, and the next exploit was waiting one term away. The lesson is not
a better weight vector; it is that hard physical and safety constraints --
"never exceed lateral acceleration g(v, kappa)", "always remain inside the
track envelope", "reach the waypoint before t" -- should be stated separately
from the progress reward and checked before or during execution, not
approximated by penalties and discovered after training. Formal temporal-logic
specifications with verifier-backed plan checking, as in SELP-style
constrained planning (Section 8), are one way to make that separation
explicit.

---

## 8. Toward verifiable constraints (future direction; not implemented here)

Nothing in this section exists in the repository. It is the direction the
post-mortem points to.

SELP ("Generating Safe and Efficient Task Plans for Robot Agents with Large
Language Models", ICRA 2025, <https://lt-asset.github.io/selp/>) addresses a
different planning setting -- natural-language tasks for robot agents -- but
its core move is the one this project lacked. Instead of trusting a
scalar proxy, it turns intent into a **Linear Temporal Logic (LTL)
specification** and makes the plan answerable to it *before* execution:

1. **Equivalence voting.** Several LTL formulas are sampled from the natural-
   language command, equivalent formulas are grouped, and the majority group
   is adopted as the specification -- so the spec itself is checked for
   consistency rather than taken from a single sample.
2. **Constrained decoding.** An automaton is constructed from the LTL formula
   and used to constrain the autoregressive generation of the plan, so that
   the emitted action sequence conforms to the specification by construction
   rather than by post-hoc inspection.
3. **Domain-specific fine-tuning** improves the planner's efficiency within a
   task domain.

Translated to this project's vocabulary: "stay inside the envelope",
"never exceed the grip limit", "complete the lap" become formulas such as
`G (abs(d) < 1.0)` and `G (v^2 * abs(kappa) <= a_lat,max)`, checked against
the plan or policy output on every step, with the scalar progress reward
demoted to a preference among plans that already satisfy them. A natural
follow-up for learning-based controllers is sample-efficient constrained RL,
in which such specifications enter as hard constraints (shielded or
Lagrangian) during training instead of as penalties discovered afterwards.

---

## 9. Reproducing the audit (standard library only)

```bash
python3 scripts/analyze_committed_rollouts.py
```

Reads `artifacts/*.svg`, `artifacts/*_smoke.csv`, `artifacts/heldout_circuit.csv`,
parses `racing_env.py` and `experiment.py` to cross-check its mirrored
constants, and writes:

- `artifacts/trajectory_audit.json` -- per-trace Frenet metrics, implied `v2`
  reward breakdown, track-geometry statistics, the `v1`/`v2` reward probe,
  and the verification results (exit status is non-zero if any check fails);
- `docs/assets/frenet_boundary_surfing.svg` -- Figure 1.

No dependencies beyond Python's standard library; it never imports numpy,
torch or stable-baselines3, never opens a checkpoint, and never steps the
simulator.

## 10. Running the environment, tests and training (reference)

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\Activate.ps1
pip install -r requirements.txt                        # see the provenance notes in that file
pytest tests/                                          # unit tests: geometry, LiDAR, hazards, reward probe, termination
python experiment.py preview                           # env check + pure-pursuit baseline SVG
python experiment.py exploit                           # v1/v2 round-trip arithmetic (no training)
python experiment.py train-solo                        # RETRAINS 3 seeds x 30,720 steps; overwrites artifacts/solo_*
python experiment.py train-traffic                     # RETRAINS +10,240 steps per passing seed; overwrites artifacts/traffic_*
python experiment.py demo                              # HTML replay from the first traffic checkpoint
python experiment.py heldout                           # held-out evaluation; overwrites artifacts/heldout_*
```

The last four commands retrain and overwrite committed artifacts; the audit in
Section 9 does not.

---

## 11. Repository layout

```
racer_lidar_ppo_f1tenth/
|-- README.md
|-- LICENSE                       MIT
|-- requirements.txt              5 pins + checkpoint provenance notes
|-- racing_env.py                 TrackSpec, RacingEnv, reward (v1/v2), LiDAR, Frenet dynamics
|-- experiment.py                 PPO factory, pure-pursuit baseline, train/eval/demo/heldout CLI
|-- reward_contract.md            prose description of the reward contract
|-- experiment_notes.md           three-sentence note on the v1 finding
|-- scripts/
|   `-- analyze_committed_rollouts.py   stdlib-only audit (Section 9)
|-- tests/
|   `-- test_racing_env.py
|-- docs/assets/
|   `-- frenet_boundary_surfing.svg     Figure 1 (generated)
`-- artifacts/
    |-- solo_seed_{11,22,33}.zip        SB3 checkpoints, 30,720 steps, reward v2
    |-- traffic_seed_{11,22,33}.zip     SB3 checkpoints, 40,960 cumulative steps, reward v2
    |-- solo_smoke.csv, traffic_smoke.csv, heldout_circuit.csv
    |-- solo_summary.json               curriculum gate state (seeds, steps, passing seeds)
    |-- trajectory_audit.json           generated by the audit script
    |-- preview.svg, solo_trajectory.svg, traffic_trajectory.svg, heldout_trajectory.svg
    `-- traffic_demo.html               canvas replay, traffic_seed_11, eval seed 101
```

---

## 12. Citation

```bibtex
@software{maheshwaran2026lidarppo,
  author = {Devarajan Maheshwaran},
  title = {PPO LiDAR Racing on a Custom F1TENTH-Scale Simulator, and a Reward-Shaping Post-Mortem},
  year = {2026},
  publisher = {GitHub},
  howpublished = {\\url{https://github.com/Devarajan-Maheshwaran/racer_lidar_ppo_f1tenth}}
}
```

## 13. License

MIT. See `LICENSE`.
