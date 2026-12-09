Context: this is a preserved checkpoint-evaluation record for the legacy-trained PPO policies. The [root README](../../README.md) explains the project; the [full research record](../../RESEARCH_RECORD.md) explains the checkpoint study, the difference between legacy and consistent dynamics, and the interpretation limits. A cross-dynamics run is not a validation of the policy.

Produced by the local run described in the README (Python 3.13.7, torch 2.14.1+cpu,
stable-baselines3 2.9.2, numpy 2.5.4, Windows 11, CPU) with
    python experiment.py evaluate-checkpoints --dynamics consistent --out artifacts/checkpoint_evaluation_consistent
BEFORE frenet_validity_margin (0.05) existed, i.e. with the singular check at 1 - kappa*d <= 0,
and with the command then evaluating EVAL_SEEDS[0] = 101 only (9 rows, columns: seed = training seed).
trained_dynamics = legacy for every row: this is a cross-dynamics evaluation of legacy-trained
checkpoints, not a validation. Re-running the command now writes 27 rows (3 evaluation seeds) and
terminates at the margin; this file is kept unchanged as the record of the first run.
