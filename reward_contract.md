> **Reader's guide:** this file defines the simulator's observation, action and reward behavior. It is a specification of what the environment pays for, not evidence that a trained policy drives safely or well. For outcomes, read [experiment notes](experiment_notes.md) and the [root README](README.md); for the numerical audit and caveats, see the [full research record](RESEARCH_RECORD.md).

# Reward Contract

## Intended behaviour

Complete fast laps while staying inside track limits, avoiding walls, avoiding caused contacts, and making forward progress. Reward is a training proxy, not the evaluation target.

## Observation and action contract

The observation is a 33-value float vector: 24 normalized LiDAR-like ranges, speed, steering angle, heading error, lateral offset, three curvature look-ahead values, opponent gap, and opponent relative speed.

The action is `[steering_command, acceleration_command]`, with both values clipped to `[-1, 1]`.

## Reward v1: first attempt, retained as a loophole demonstration

- Pays for absolute centreline progress.
- Pays a lap bonus.
- Applies weak track-limit and collision penalties.

Known failure: moving forward and backward over the same section can collect positive proxy reward without completing a lap. The repository retains this flawed `v1` reward for a deterministic loophole demonstration (`python experiment.py exploit` calls `_reward()` directly with prescribed progress increments; it is not an environment rollout). No `v1`-trained checkpoint is kept; the committed policies were trained with `v2`.

## Reward v2: training contract

- Pays signed centreline progress.
- Pays a lap-completion bonus.
- Penalizes reverse progress, wall proximity, leaving the track, collisions, and contacts caused while closing faster than the opponent.

## Behavioural evaluation

Do not use episode reward as the result. Report completion, lap time, wall contacts, track-limit violations, caused contacts, overtakes, and reverse steps. `wall_contacts` and `track_limit_violations` count entries into the corresponding region (rising edges of the wall and out-of-track flags), not physical collisions. This project is a smoke experiment with fixed small budgets, not a performance claim.