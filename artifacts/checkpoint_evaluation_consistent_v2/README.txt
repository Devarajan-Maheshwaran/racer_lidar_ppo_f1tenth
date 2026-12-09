Context: this is a preserved checkpoint-evaluation record for the legacy-trained PPO policies. The [root README](../../README.md) explains the project; the [full research record](../../RESEARCH_RECORD.md) explains the checkpoint study, the difference between legacy and consistent dynamics, and the interpretation limits. A cross-dynamics run is not a validation of the policy.

Produced on Windows 11 (CPU) with Python 3.13.7, torch 2.14.1+cpu, stable-baselines3 2.9.2,
numpy 2.5.4, gymnasium 1.4.0, with
    python experiment.py evaluate-checkpoints --dynamics consistent --out artifacts/checkpoint_evaluation_consistent_v2
27 rows: 3 configurations (solo / traffic / held-out) x training seeds 11, 22, 33 x evaluation
seeds 101, 202, 303 (columns train_seed, eval_seed). Summaries only; --trace did not exist yet.
frenet_validity_margin = 0.05 active (singular check at 1 - kappa*d <= 0.05).
trained_dynamics = legacy for every row: this is a cross-dynamics evaluation of legacy-trained checkpoints, not a validation.
