# Notes: reward loophole and trajectory observations

## Reward `v1` loophole (the first reward; demonstrated on the reward function)

`python experiment.py exploit` calls `_reward()` directly with ten prescribed `+0.1 / -0.1 m` progress pairs: `v1` (absolute progress) returns `+8.000`, `v2` returns `-20.000`. This is a deterministic demonstration on the reward function, not an environment rollout, and no `v1`-trained checkpoint is kept. The loophole was found deliberately; the repository retains the flawed `v1` reward for this demonstration; every committed policy was trained with `reward_profile="v2"`. Evaluation does not report episode reward as the result.

## Inside-line behavior under `v2` (observed)

In the audited seed-101 laps the trained policies are on the inside of corners for 85.5-86.6% of corner steps (`|kappa| >= 0.05`) against 61.5% for the scripted baseline, and centerline progress `ds/dt = v cos(theta_e) / (1 - kappa d)` exceeds the speed cap on 64-69% of steps. The progress rate is larger than the speed on the inside because that line is shorter; this is not a speed-cap violation. The behavior is consistent with the progress objective and with the absence of a tire model, and is not evidence of a simulator bug.

## Near-threshold behavior under `v2` (observed)

Peak `|d|` in the three audited `v2` laps is 0.875, 0.873 and 0.860 m against the 0.88 m wall-penalty trigger, with no wall contact recorded in those laps. The trajectories approach the threshold without crossing it, which is consistent with the reward structure (a per-step penalty beyond 0.88 m, none below). No threshold-shift retraining was run, so this is consistency rather than causal proof.

## Open questions

Four trained-PPO episodes ended off-track (traffic seed 11 on evaluation seeds 202 and 303, traffic seed 33 on 303, held-out seed 33 on 202), each after 88.2-91.6 m; their per-step traces were not saved, so the mechanism is unknown. The inner offset wall folds at 30 of 738 centerline samples (`|kappa| > 1 / half_width`), and the curvature observations saturate above `|kappa| = 0.35`. Proposed follow-up experiments and their trade-offs are listed in the README.
