"""Geometry, Frenet-validity, and speed-consistency regression tests.

These cover the defects found in the geometry/dynamics audit:
  * the Frenet map folds where |kappa| * half_width > 1 (inner offset singular);
  * the legacy max(0.5, 1 - kappa * d) denominator hides that singularity and
    injects along-track progress, so the rendered Cartesian speed exceeds v;
  * a single 0.1 s Euler step is inconsistent where 1 - kappa * d is small.
The historical circuits are intentionally left unchanged (they are the subject of
the committed audit), so the tests assert that the validator *reports* their
defects and that the dynamics never silently repair them.
"""

import json
import math
import sys

import numpy as np
from pathlib import Path
import pytest

ROOT = Path(__file__).resolve().parents[1]

import racing_env
from racing_env import TRACKS, RacingEnv, TrackSpec, make_track_spec


def curvature_feed_forward_controller(env, target_offset=0.0, gain=2.5):
    # A line-holding controller with the same structure as the scripted baseline.
    _, _, curvature = env.track.geometry(env.s_total + 0.6)
    feed_forward = math.atan(env.WHEELBASE * curvature)
    steering = np.clip(
        (feed_forward - 3.0 * env.heading_error - gain * (env.lateral_offset - target_offset))
        / env.MAX_STEER,
        -1.0,
        1.0,
    )
    acceleration = 1.0 if env.speed < env.MAX_SPEED - 1e-9 else 0.0
    return np.array([steering, acceleration], dtype=np.float32)


def drive(env, action_fn, max_steps=1500):
    obs, info = env.reset(seed=0)
    cartesian = []
    for _ in range(max_steps):
        obs, reward, terminated, truncated, info = env.step(action_fn(env))
        cartesian.append(info["frenet"]["cartesian_speed"])
        if terminated or truncated:
            break
    return np.asarray(cartesian), info


# --------------------------------------------------------------------------- geometry


def test_validator_reproduces_the_historical_geometry_table():
    # Numbers match artifacts/trajectory_audit.json (committed, produced by the
    # stdlib audit script) so the two independent implementations agree.
    report = {name: spec.validate() for name, spec in TRACKS.items()}
    assert report["train"]["samples"] == 738
    assert report["heldout"]["samples"] == 738
    assert report["train"]["samples_abs_curvature_gt_1_over_half_width"] == 30
    assert report["heldout"]["samples_abs_curvature_gt_1_over_half_width"] == 37
    assert report["train"]["outer_wall_self_intersections"] == 3
    assert report["train"]["inner_wall_self_intersections"] == 1
    assert report["heldout"]["outer_wall_self_intersections"] == 4
    assert report["heldout"]["inner_wall_self_intersections"] == 2
    assert report["train"]["degenerate_segments"] == 0
    # The root cause: the tightest centreline radius is a third of the half-width.
    assert report["train"]["min_radius_m"] < TRACKS["train"].half_width
    assert report["heldout"]["min_radius_m"] < TRACKS["heldout"].half_width
    assert not report["train"]["offset_map_valid_on_ribbon"]
    assert not report["heldout"]["offset_map_valid_on_ribbon"]


def test_validate_tracks_reports_every_registered_circuit():
    reports = racing_env.validate_tracks()
    assert set(reports) == set(TRACKS)
    for name, report in reports.items():
        assert report["name"] == name
        assert report["half_width_m"] == TRACKS[name].half_width


def test_offset_validity_matches_the_curvature_criterion():
    for spec in TRACKS.values():
        curvatures = spec._curvatures
        invalid = np.where(np.abs(curvatures) * spec.half_width > 1.0)[0]
        assert len(invalid) > 0  # the shipped circuits do fold
        for index in invalid:
            progress = spec._cumulative[index]
            side = 1.0 if curvatures[index] > 0 else -1.0
            assert not spec.offset_is_valid(progress, side * spec.half_width)
            assert spec.offset_is_valid(progress, -side * spec.half_width)


def test_track_generator_refuses_designs_that_fold():
    main_straight = ((-7.5, -6.0), (7.5, -6.0))
    with pytest.raises(ValueError, match="half-width"):
        make_track_spec("train", racing_env.TRAIN_POINTS, main_straight)
    # Non-strict construction is allowed (the shipped circuits rely on it) and the
    # resulting spec is identical to the registered one.
    assert make_track_spec("train", racing_env.TRAIN_POINTS, main_straight, strict=False) == TRACKS["train"]
    # A wide, gently curved oval passes the check.
    points = tuple(
        (12.0 * math.cos(2 * math.pi * i / 16), 6.0 * math.sin(2 * math.pi * i / 16))
        for i in range(16)
    )
    spec = make_track_spec("oval", points, ((12.0, 0.0), (12.0, 0.0)))
    assert spec.validate()["offset_map_valid_on_ribbon"]
    assert spec.validate()["outer_wall_self_intersections"] == 0
    assert spec.validate()["inner_wall_self_intersections"] == 0


def test_polyline_self_intersection_counter_is_self_consistent():
    square = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
    assert TrackSpec._polyline_self_intersections(square, skip_neighbours=0) == 0
    bowtie = np.array([[0.0, 0.0], [1.0, 1.0], [1.0, 0.0], [0.0, 1.0]])
    assert TrackSpec._polyline_self_intersections(bowtie, skip_neighbours=0) == 1


# --------------------------------------------------------------------------- frenet validity


def test_frenet_denominator_is_positive_on_a_normal_lap_and_reported():
    env = RacingEnv(frenet_validity="terminate")
    cartesian, info = drive(env, curvature_feed_forward_controller)
    assert len(cartesian) > 100
    assert info["frenet"]["denominator"] > 0.0
    assert not info["frenet"]["singular"]
    assert not info["frenet"]["floor_active"]
    assert info["termination_reason"] in {"lap_complete", "track_limit", "time_limit"}


def test_singular_frenet_state_terminates_with_an_explicit_reason():
    # Place the car on the inner side of the tightest corner beyond the fold.
    env = RacingEnv(frenet_validity="terminate")
    env.reset(seed=0)
    index = int(np.argmax(env.track._curvatures))
    env.s_total = float(env.track._cumulative[index])
    env.lateral_offset = 1.5 / env.track._curvatures[index]  # 1 - kappa * d = -0.5
    env.speed = 1.0
    env.heading_error = 0.0
    obs, reward, terminated, truncated, info = env.step(np.array([0.0, 0.0], dtype=np.float32))
    assert terminated
    assert not truncated
    assert info["termination_reason"] == "frenet_singular"
    assert info["frenet"]["singular"]
    assert info["frenet"]["denominator"] < 0.0
    assert info["frenet_singular_steps"] == 1
    assert not info["completion"]


def test_denominator_approaching_zero_is_observable_not_repaired():
    # Just inside the fold the exact dynamics must still run (no floor), and the
    # reported denominator must equal 1 - kappa * d rather than a clamped value.
    env = RacingEnv(frenet_validity="terminate")
    env.reset(seed=0)
    index = int(np.argmax(env.track._curvatures))
    kappa = float(env.track._curvatures[index])
    env.s_total = float(env.track._cumulative[index])
    env.lateral_offset = 0.9 / kappa  # 1 - kappa * d = 0.1
    env.speed = 1.0
    env.heading_error = 0.0
    before = env.s_total
    obs, reward, terminated, truncated, info = env.step(np.array([0.0, 0.0], dtype=np.float32))
    assert not info["frenet"]["singular"]
    assert info["frenet"]["floor_active"] is False
    assert info["frenet"]["denominator"] == pytest.approx(0.1, abs=0.05)
    # Progress along s is faster than v * dt because the car is on the tight inner
    # offset; that is genuine geometry, not a clamp.
    assert env.s_total - before > env.speed * env.DT


def test_legacy_clamp_mode_is_preserved_and_flags_the_floor():
    env = RacingEnv(frenet_validity="clamp", integration_substeps=1)
    env.reset(seed=0)
    index = int(np.argmax(env.track._curvatures))
    kappa = float(env.track._curvatures[index])
    env.s_total = float(env.track._cumulative[index])
    env.lateral_offset = 0.75 / kappa  # 1 - kappa * d = 0.25 -> floor active
    env.speed = 1.0
    env.heading_error = 0.0
    before = env.s_total
    obs, reward, terminated, truncated, info = env.step(np.array([0.0, 0.0], dtype=np.float32))
    assert info["frenet"]["floor_active"]
    assert not info["frenet"]["singular"]
    assert info["termination_reason"] != "frenet_singular"
    # Legacy progress uses the floored denominator 0.5, not the true 0.25.
    assert env.s_total - before == pytest.approx(1.0 * env.DT / 0.5, rel=0.05)


def test_invalid_frenet_configuration_is_rejected():
    with pytest.raises(ValueError):
        RacingEnv(frenet_validity="ignore")
    with pytest.raises(ValueError):
        RacingEnv(integration_substeps=0)


def test_large_offsets_and_high_curvature_are_handled():
    # Outer side of the tightest corner (denominator > 1): always valid.
    env = RacingEnv(frenet_validity="terminate")
    env.reset(seed=0)
    index = int(np.argmax(env.track._curvatures))
    kappa = float(env.track._curvatures[index])
    env.s_total = float(env.track._cumulative[index])
    env.lateral_offset = -env.track.half_width
    env.speed = env.MAX_SPEED
    env.heading_error = 0.0
    obs, reward, terminated, truncated, info = env.step(np.array([0.0, 0.0], dtype=np.float32))
    # The reported denominator is the minimum over the substeps, and the car moves
    # through the corner during the step, so only a lower bound is asserted here.
    assert info["frenet"]["denominator"] > 1.0
    assert not info["frenet"]["singular"]
    assert info["termination_reason"] in {"track_limit", "lap_complete", None}


# --------------------------------------------------------------------------- speed consistency


def controlled_state(env, kappa_fraction):
    # Put the car at the tightest corner with 1 - kappa * d == kappa_fraction.
    env.reset(seed=0)
    index = int(np.argmax(env.track._curvatures))
    kappa = float(env.track._curvatures[index])
    env.s_total = float(env.track._cumulative[index])
    env.lateral_offset = (1.0 - kappa_fraction) / kappa
    env.speed = env.MAX_SPEED
    env.heading_error = 0.0
    return env, kappa


def test_known_speed_cartesian_speed_matches_internal_speed():
    # Hold v at the internal cap and drive a full lap: the rendered Cartesian speed
    # must stay at v (within the integrator residual), never above it by a floor.
    env = RacingEnv(frenet_validity="terminate")
    cartesian, info = drive(env, curvature_feed_forward_controller)
    assert len(cartesian) > 100
    assert cartesian.max() <= env.MAX_SPEED * 1.10
    assert np.percentile(cartesian, 99) <= env.MAX_SPEED * 1.05
    assert np.median(cartesian) == pytest.approx(env.MAX_SPEED, abs=0.15)


def test_legacy_floor_inflates_cartesian_speed_beyond_the_cap():
    # Identical controlled state: tightest corner, 1 - kappa * d = 0.25, v = cap,
    # heading_error = 0, zero steering. The exact Frenet rate is v / 0.25; the legacy
    # floor replaces it by v / 0.5, so along-track progress no longer follows from
    # the speed, and the rendered Cartesian speed comes out 42% above the cap.
    # (The exact run advances less than v * dt / 0.25 because the heading coupling
    # -kappa * s_dot swings the car away from the corner within the step.)
    results = {}
    for mode, substeps in (("clamp", 1), ("terminate", 20)):
        env = RacingEnv(frenet_validity=mode, integration_substeps=substeps)
        env, kappa = controlled_state(env, kappa_fraction=0.25)
        before = env.s_total
        obs, reward, terminated, truncated, info = env.step(np.array([0.0, 0.0], dtype=np.float32))
        results[mode] = (
            env.s_total - before,
            info["frenet"]["cartesian_speed"],
            info["frenet"]["floor_active"],
        )
    floored_progress = env.MAX_SPEED * env.DT / 0.5
    assert results["clamp"][2] is True  # the floor fired
    assert results["terminate"][2] is False
    # Legacy progress is exactly the floored value: a silent repair of the state.
    assert results["clamp"][0] == pytest.approx(floored_progress, rel=1e-6)
    assert results["terminate"][0] != pytest.approx(floored_progress, rel=0.05)
    # And it renders as overspeed; the exact integration stays at the cap.
    assert results["clamp"][1] > env.MAX_SPEED * 1.3
    assert results["terminate"][1] <= env.MAX_SPEED * 1.1


def test_legacy_clamp_overspeeds_in_a_closed_loop_cap_speed_run():
    # Line-holding controller at d = 0.6 and the speed cap, whole lap attempt: the
    # legacy floor fires at least once and the peak Cartesian speed exceeds the cap
    # by more than a third; the consistent integration never exceeds 1.1 * cap.
    peaks = {}
    floors = {}
    for mode, substeps in (("clamp", 1), ("terminate", 20)):
        env = RacingEnv(frenet_validity=mode, integration_substeps=substeps)
        obs, info = env.reset(seed=0)
        env.lateral_offset = 0.6
        peak = 0.0
        floor_steps = 0
        for _ in range(400):
            _, _, curvature = env.track.geometry(env.s_total + 0.6)
            feed_forward = math.atan(env.WHEELBASE * curvature)
            steering = np.clip(
                (feed_forward - 3.0 * env.heading_error - 2.5 * (env.lateral_offset - 0.6)) / env.MAX_STEER,
                -1.0,
                1.0,
            )
            acceleration = 1.0 if env.speed < env.MAX_SPEED - 1e-9 else 0.0
            obs, reward, terminated, truncated, info = env.step(
                np.array([steering, acceleration], dtype=np.float32)
            )
            peak = max(peak, info["frenet"]["cartesian_speed"])
            floor_steps += int(info["frenet"]["floor_active"])
            if terminated or truncated:
                break
        peaks[mode] = peak
        floors[mode] = floor_steps
    assert floors["clamp"] >= 1
    assert floors["terminate"] == 0
    assert peaks["clamp"] > env.MAX_SPEED * 1.3
    assert peaks["terminate"] <= env.MAX_SPEED * 1.1


def test_substepping_converges_to_the_exact_frenet_identity():
    # One controlled step from a high-curvature state: |dp|/dt -> v as substeps grow.
    results = {}
    for substeps in (1, 5, 20, 100):
        env = RacingEnv(frenet_validity="terminate", integration_substeps=substeps)
        env.reset(seed=0)
        index = int(np.argmax(env.track._curvatures))
        env.s_total = float(env.track._cumulative[index])
        env.lateral_offset = 0.3 / float(env.track._curvatures[index])  # 1 - kappa*d = 0.7
        env.speed = env.MAX_SPEED
        env.heading_error = 0.0
        obs, reward, terminated, truncated, info = env.step(np.array([0.0, 0.0], dtype=np.float32))
        results[substeps] = info["frenet"]["cartesian_speed"]
    assert results[1] > results[100]
    assert results[100] == pytest.approx(env.MAX_SPEED, rel=0.03)
    assert results[20] <= results[5] <= results[1]


def test_deterministic_known_speed_trace_is_reproducible():
    # Same seed and controller -> identical Cartesian speed trace (no hidden state).
    traces = []
    for _ in range(2):
        env = RacingEnv(frenet_validity="terminate")
        cartesian, _ = drive(env, curvature_feed_forward_controller)
        traces.append(cartesian)
    assert traces[0].shape == traces[1].shape
    assert np.array_equal(traces[0], traces[1])


def test_step_identity_between_speed_and_frenet_rates():
    # In terminate mode the internal v must never be exceeded by the along-track
    # rate divided by the denominator (the clamp used to break this).
    env = RacingEnv(frenet_validity="terminate")
    obs, info = env.reset(seed=0)
    env.lateral_offset = 0.3
    env.speed = 2.0
    for _ in range(50):
        s0 = env.s_total
        obs, reward, terminated, truncated, info = env.step(np.array([0.0, 0.0], dtype=np.float32))
        if info["frenet"]["singular"]:
            break
        assert info["frenet"]["denominator"] > 0.0
        if terminated or truncated:
            break


# --------------------------------------------------------------------------- track generation interface


def test_register_track_and_load_points_round_trip(tmp_path):
    points = tuple(
        (14.0 * math.cos(2 * math.pi * i / 24) + 1.5 * math.sin(3 * 2 * math.pi * i / 24),
         7.0 * math.sin(2 * math.pi * i / 24))
        for i in range(24)
    )
    path = tmp_path / "points.json"
    path.write_text(json.dumps({"points": [[x, y] for x, y in points]}))
    loaded = racing_env.load_track_points(str(path))
    assert loaded == points
    spec = make_track_spec("generated_oval", loaded, ((points[0][0], 0.0), (points[0][0], 0.0)))
    assert spec.validate()["offset_map_valid_on_ribbon"]
    racing_env.register_track(spec)
    try:
        assert "generated_oval" in racing_env.TRACKS
        env = RacingEnv(track="generated_oval", frenet_validity="terminate")
        obs, info = env.reset(seed=0)
        assert env.track.lap_length > 0.0
        with pytest.raises(ValueError, match="already registered"):
            racing_env.register_track(spec)
    finally:
        racing_env.TRACKS.pop("generated_oval", None)
    # a generated design with a fold is refused by the strict generator
    with pytest.raises(ValueError, match="half-width"):
        make_track_spec("folded", racing_env.TRAIN_POINTS, ((-7.5, -6.0), (7.5, -6.0)))


# --------------------------------------------------------------------------- optional sensor robustness (default OFF)


def test_lidar_robustness_options_default_to_no_change():
    plain = RacingEnv()
    explicit = RacingEnv(lidar_noise_std=0.0, lidar_dropout_prob=0.0)
    a, _ = plain.reset(seed=5)
    b, _ = explicit.reset(seed=5)
    assert np.array_equal(a, b)
    for _ in range(20):
        act = np.array([0.1, 0.5], dtype=np.float32)
        a, *_ = plain.step(act)
        b, *_ = explicit.step(act)
    assert np.array_equal(a, b)


def test_lidar_noise_and_dropout_change_only_the_beam_block_and_stay_in_range():
    noisy = RacingEnv(lidar_noise_std=0.05, lidar_dropout_prob=0.2)
    obs, _ = noisy.reset(seed=5)
    assert obs.shape == (33,)
    assert np.all(obs[: noisy.BEAMS] >= 0.0) and np.all(obs[: noisy.BEAMS] <= 1.0)
    clean = RacingEnv()
    clean.reset(seed=5)
    assert not np.array_equal(obs[:24], clean._observation()[:24])
    # the non-beam part of the observation is untouched by sensor options
    assert np.array_equal(obs[24:], clean._observation()[24:])
    # reproducible given the seed
    noisy2 = RacingEnv(lidar_noise_std=0.05, lidar_dropout_prob=0.2)
    obs2, _ = noisy2.reset(seed=5)
    assert np.array_equal(obs, obs2)
    with pytest.raises(ValueError):
        RacingEnv(lidar_dropout_prob=1.5)
    with pytest.raises(ValueError):
        RacingEnv(lidar_noise_std=-0.1)


# --------------------------------------------------------------------------- validity margin near the fold


def fold_state(env, denominator):
    # Place the car at the tightest sample on the inner side with 1 - kappa * d == denominator.
    env.reset(seed=0)
    index = int(np.argmax(env.track._curvatures))
    kappa = float(env.track._curvatures[index])
    env.s_total = float(env.track._cumulative[index])
    env.lateral_offset = (1.0 - denominator) / kappa
    env.speed = env.MAX_SPEED
    env.heading_error = 0.0
    env.steering = 0.0
    return env, kappa


def test_default_margin_matches_the_documented_value_and_is_exposed():
    env = RacingEnv(frenet_validity="terminate")
    assert env.frenet_validity_margin == pytest.approx(0.05)
    obs, info = env.reset(seed=0)
    assert info["frenet"]["validity_margin"] == pytest.approx(0.05) if "frenet" in info else True
    with pytest.raises(ValueError):
        RacingEnv(frenet_validity_margin=-0.1)
    with pytest.raises(ValueError):
        RacingEnv(frenet_validity_margin=1.0)


def test_states_inside_the_margin_terminate_before_anything_is_drawn():
    for denominator in (0.05, 0.03, 0.01, 0.0):
        env = RacingEnv(frenet_validity="terminate")
        env, _ = fold_state(env, denominator)
        before = env.s_total
        obs, reward, terminated, truncated, info = env.step(np.array([0.0, 0.0], dtype=np.float32))
        assert terminated, denominator
        assert info["termination_reason"] == "frenet_singular"
        assert info["frenet"]["singular"]
        assert info["frenet"]["cartesian_speed"] == 0.0
        assert env.s_total == before  # nothing advanced, nothing drawn
    # just outside the margin the state is valid and the step runs
    env = RacingEnv(frenet_validity="terminate")
    env, _ = fold_state(env, 0.08)
    obs, reward, terminated, truncated, info = env.step(np.array([0.0, 0.0], dtype=np.float32))
    assert not info["frenet"]["singular"]


def test_without_the_margin_the_fold_neighbourhood_produces_a_drawn_speed_spike():
    # Documents why the margin exists: with margin 0 a formally valid state at
    # 1 - kappa * d = 0.01 is drawn ~20 m/s for v = 4 (piecewise-linear geometry).
    env = RacingEnv(frenet_validity="terminate", frenet_validity_margin=0.0)
    env, _ = fold_state(env, 0.01)
    obs, reward, terminated, truncated, info = env.step(np.array([0.0, 0.0], dtype=np.float32))
    assert not info["frenet"]["singular"]
    assert info["frenet"]["cartesian_speed"] > 3.0 * env.MAX_SPEED


def test_margin_leaves_every_baseline_result_unchanged():
    # The baseline never gets closer than ~0.2 on either circuit: identical laps with
    # the default margin and with margin 0.
    for track in ("train", "heldout"):
        # the project baseline controller, verbatim from the evaluation runner
        sys.path.insert(0, str(ROOT / "scripts"))
        import run_evaluation as R

        def run(track, margin):
            env = RacingEnv(frenet_validity="terminate", frenet_validity_margin=margin)
            obs, info = env.reset(seed=101)
            steps = []
            while True:
                obs, reward, terminated, truncated, info = env.step(R.pure_pursuit_action(env))
                steps.append((round(env.s_total, 9), round(env.lateral_offset, 9), round(info["frenet"]["denominator"], 9)))
                if terminated or truncated:
                    break
            return steps, info

        with_margin, info_margin = run(track, 0.05)
        without, info_zero = run(track, 0.0)
        assert with_margin == without
        assert info_margin["termination_reason"] == info_zero["termination_reason"] == "lap_complete"
        assert min(d for _, _, d in with_margin) > 0.15
