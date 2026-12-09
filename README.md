# racer-lidar-ppo-f1tenth

A small 2D racing simulator built to test whether a reinforcement-learning driver can actually drive, or only appears to.

I trained a simulated car using LiDAR-like distance readings and a reward that encourages it to complete laps. The experiment exposed two problems: an early reward could pay the car for reversing over the same stretch, and the later trained policies learned to cut inside corners and run close to the wall-penalty boundary.

A further audit found problems in the simulator's own track geometry and motion calculations. **This is a simulator study, not a physical car or a sim-to-real result.** See [limitations](#what-the-results-do-not-show) before interpreting the lap traces.

[Full research and implementation record](RESEARCH_RECORD.md) · [Reward contract](reward_contract.md) · [Experiment notes](experiment_notes.md) · [Trajectory audit script](scripts/analyze_committed_rollouts.py)

## The circuit

![Montmeló Mini training circuit](docs/assets/circuit_map.svg)

*Figure 1. The training circuit, drawn from the committed control points. The pit lane is decorative; the simulator does not model a pit lane.*

## What the experiment found

**The first reward had a loophole.** It rewarded absolute progress, so moving forward and then reversing over the same section could earn positive reward without completing a lap. I demonstrated this directly against the reward function. It was not a learned exploit, and there is no checkpoint trained with that first reward.

**The trained policies preferred the inside of corners.** On the audited completed laps, the PPO car spent more cornering time on the inside line than the scripted baseline. It also came close to the wall-penalty threshold. That behavior is consistent with the reward design; it does not demonstrate safe or realistic driving.

**The simulator affected the result.** The motion model used a shortcut near tight corners, and the circuit contains sections where the inner wall geometry folds. When the saved, legacy-trained PPO checkpoints were evaluated with the corrected motion calculation, most stopped at the simulator's geometry-validity boundary. This is a diagnostic finding about the environment, not evidence that the corrected setup validates the policy.

The lap-time comparison with the scripted baseline is not like-for-like: the baseline uses a lower configured speed limit. The headline is therefore not that PPO was faster. The useful outcome is the reward and simulator audit.

## How the simulator is put together

![Simulator and evaluation flow](docs/assets/architecture.svg)

*Figure 2. The simulated driving loop and the separate offline audit of saved trajectories.*

The policy receives simulated distance readings and vehicle state, chooses steering and acceleration, and receives a reward based on progress and penalties. PPO updates the policy during training. The saved trajectories are then inspected separately; a high reward or a completed lap is not treated as sufficient evidence of good driving.

### A note on the coordinate system

![Frenet frame and inside-corner geometry](docs/assets/frenet_frame.svg)

*Figure 3. The car's position is described relative to the track centreline. On the inside of a bend, the path is shorter than the centreline; near tight bends, this coordinate system can also become invalid.*

The equations, integration choices, validity checks and the reason the old shortcut distorted motion are documented in the [technical record](RESEARCH_RECORD.md).

## Circuit and trajectory figures

![Montmeló Mini rendered circuit](artifacts/preview.svg)

*Figure 4. The circuit rendered by the project preview command, including curbs, start/finish and the scripted baseline's lap.*

![Replay of PPO and scripted-baseline laps](docs/assets/lap_replay.svg)

*Figure 5. Replay of the two saved completed laps. Their times should not be compared as a speedup because the scripted baseline has a lower configured speed limit.*

![Trajectory diagnostics](docs/assets/frenet_boundary_surfing.svg)

*Figure 6. Lateral position relative to the wall-penalty and track boundaries, alongside progress rate and reconstructed speed for the audited laps.*

| Solo PPO | PPO with traffic | PPO on perturbed circuit |
| :---: | :---: | :---: |
| ![Solo PPO trajectory](artifacts/solo_trajectory.svg) | ![Traffic PPO trajectory](artifacts/traffic_trajectory.svg) | ![Perturbed-circuit PPO trajectory](artifacts/heldout_trajectory.svg) |

*Figure 7. Saved completed PPO trajectories. These figures do not show the episodes that left the track or the reward-function probe.*

## What the results do not show

- No physical vehicle was used. The LiDAR readings are simulated; there is no sim-to-real validation.
- The simulator has no tire-force model, so it does not enforce realistic lateral-acceleration limits.
- The training circuit has tight sections where the inner offset wall is geometrically invalid. A corrected motion calculation exposes singular states rather than silently continuing through them.
- The evaluation circuit is a deterministic perturbation of the training circuit, not an independent real-world track.
- The saved trajectory images show completed laps. They do not show every failure.
- The additional generated-track and sensor-perturbation diagnostics use the scripted controller, not PPO. They are not evidence of PPO generalization or sensor robustness.

The full record includes the per-seed tables, reward-probe values, simulator audit, cross-dynamics checkpoint evaluation, later scripted-controller diagnostics and exact reproduction commands. See [RESEARCH_RECORD.md](RESEARCH_RECORD.md).

## Reproducing the audit

The standard-library trajectory audit can be run without training a policy or loading a checkpoint:

```bash
python scripts/analyze_committed_rollouts.py
```

The complete environment setup, tests, preview, reward probe and checkpoint-evaluation commands are documented in the [research and implementation record](RESEARCH_RECORD.md#reproduction).

## License

MIT License, see [LICENSE](LICENSE).
