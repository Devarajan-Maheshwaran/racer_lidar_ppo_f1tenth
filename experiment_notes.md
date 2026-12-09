> **Reader's guide:** these are concise observations about reward design and saved trajectories. The [root README](README.md) is the project overview; the [full research record](RESEARCH_RECORD.md) contains the complete evaluation tables, simulator audit and reproduction steps. The additional scripted-controller diagnostics below must not be confused with PPO evaluation.

# Notes: reward loophole and trajectory observations

## Reward `v1` loophole (the first reward; demonstrated on the reward function)

`python experiment.py exploit` calls `_reward()` directly with ten prescribed `+0.1 / -0.1 m` progress pairs: `v1` (absolute progress) returns `+8.000`, `v2` returns `-20.000`. This is a deterministic demonstration on the reward function, not an environment rollout, and no `v1`-trained checkpoint is kept. The repository retains the flawed `v1` reward for this demonstration; every committed policy was trained with `reward_profile="v2"`. Evaluation does not report episode reward as the result.

## Inside-line behavior under `v2` (observed)

In the audited seed-101 laps the trained policies are on the inside of corners for 85.5-86.6% of corner steps (`|kappa| >= 0.05`) against 61.5% for the scripted baseline, and centerline progress `ds/dt = v cos(theta_e) / (1 - kappa d)` exceeds the speed cap on 64-69% of steps. The progress rate is larger than the speed on the inside because that line is shorter; this is not a speed-cap violation. The behavior is consistent with the progress objective and with the absence of a tire model, and is not evidence of a simulator bug.

## Near-threshold behavior under `v2` (observed)

Peak `|d|` in the three audited `v2` laps is 0.875, 0.873 and 0.860 m against the 0.88 m wall-penalty trigger, with no wall contact recorded in those laps. The trajectories approach the threshold without crossing it, which is consistent with the reward structure (a per-step penalty beyond 0.88 m, none below). No threshold-shift retraining was run, so this is consistency rather than causal proof.

## Open questions

Four trained-PPO episodes ended off-track (traffic seed 11 on evaluation seeds 202 and 303, traffic seed 33 on 303, held-out seed 33 on 202), each after 88.2-91.6 m; their per-step traces were not saved, so the mechanism is unknown. The inner offset wall folds at 30 of 738 centerline samples (`|kappa| > 1 / half_width`), and the curvature observations saturate above `|kappa| = 0.35`. Proposed follow-up experiments and their trade-offs are listed in the README.


## Later scripted-controller diagnostics

The following later runs are committed as separate instrumented records. They extend the simulator checks, not the PPO checkpoint evaluation described in the root README.

- **Original circuits and dynamics:** `artifacts/instrumented/` evaluates the scripted Pure Pursuit baseline and a random policy on the training and deterministically perturbed circuit, under legacy and consistent dynamics, with three evaluation seeds per setting. Pure Pursuit completed all 12 episodes; the random policy completed none and went off track in all 12. The run used no added LiDAR noise or dropout.
- **Generated circuits:** `artifacts/instrumented_generalisation/` evaluates only the scripted Pure Pursuit baseline on three deterministic generated circuits, under both dynamics modes and three seeds. All 18 episodes completed without wall contacts or track-limit violations. This is not PPO generalization evidence.
- **Sensor perturbation:** `artifacts/instrumented_sensor_robustness/` evaluates only the scripted Pure Pursuit baseline on the training circuit, using consistent dynamics, LiDAR noise standard deviation 0.05 and ray dropout 0.20. All three episodes completed, with three wall-contact entries. This is not PPO sensor-robustness evidence.

Each directory's `run_config.json` records the settings and `summary.json` records the outcomes. Keep these diagnostic runs separate from the legacy-trained PPO checkpoint tables.
