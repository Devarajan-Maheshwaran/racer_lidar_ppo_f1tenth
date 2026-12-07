"""Tests for scripts/run_evaluation.py: every episode, including failures, leaves a trace."""

import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import run_evaluation as R  # noqa: E402
from racing_env import RacingEnv  # noqa: E402


def test_random_policy_failure_produces_a_trace_with_reason_and_final_state():
    # A random policy does not complete a lap: the trace must still carry the full
    # per-step record, an explicit termination reason, and the final state.
    ep = R.run_episode("random", seed=7, track="train", mode="consistent", traffic=False)
    sm = ep["summary"]
    assert sm["completion"] is False
    assert sm["status"] in {"terminated", "truncated"}
    assert sm["termination_reason"] in {"track_limit", "collision", "time_limit", "frenet_singular"}
    assert len(ep["steps"]) == sm["steps"] == ep["steps"][-1]["t"] / 0.1
    assert "position" in sm["final_state"] and len(sm["final_state"]["position"]) == 2
    for key in ("speed", "lateral_offset", "heading_error", "s_total"):
        assert key in sm["final_state"]
    # every step carries the required per-step fields
    needed = {"position", "speed", "heading_error", "lateral_offset", "curvature", "frenet_denominator",
              "frenet_singular", "action", "reward", "reward_terms", "lap_progress", "cartesian_speed"}
    assert needed <= set(ep["steps"][0])


def test_intentional_failure_by_forced_state_is_recorded():
    # Drive the car deliberately off the ribbon and make sure the reason is the
    # track limit and the final state records the violation.
    env = RacingEnv(frenet_validity="terminate", integration_substeps=20)
    env.reset(seed=3)
    env.lateral_offset = env.track.half_width + 0.2
    obs, reward, terminated, truncated, info = env.step(np.array([0.0, 0.0], dtype=np.float32))
    assert terminated and info["termination_reason"] == "track_limit"
    assert info["track_limit_violations"] == 1


def test_pure_pursuit_policy_is_deterministic_and_matches_the_controller():
    a = R.run_episode("pure_pursuit", 101, "train", "consistent", False)
    b = R.run_episode("pure_pursuit", 101, "train", "consistent", False)
    assert a["summary"] == b["summary"]
    assert [s["position"] for s in a["steps"]] == [s["position"] for s in b["steps"]]
    # the controller copy is the baseline from experiment.py: speed cap 2.6 m/s
    assert a["summary"]["speed_max"] <= 2.6 + 1e-6


def test_runner_writes_traces_for_every_episode_and_never_overwrites(tmp_path, monkeypatch):
    out = tmp_path / "instrumented"
    argv = ["--out", str(out), "--seeds", "101", "--tracks", "train", "--modes", "legacy", "consistent",
            "--policies", "pure_pursuit", "random"]
    assert R.main(argv) == 0
    episodes = list(csv_rows(out / "episodes.csv"))
    assert len(episodes) == 4
    traces = sorted((out / "traces").glob("*.csv"))
    assert len(traces) == 4
    for ep in episodes:
        lines = (out / ep["trace_file"]).read_text().splitlines()
        assert lines[0].startswith("# policy=") and f"seed={ep['seed']}" in lines[0]
        assert lines[1].startswith("# initial_state: ")
        header = lines[2].split(",")
        assert {"t", "position", "speed", "cartesian_speed", "frenet_denominator", "frenet_singular", "action"} <= set(header)
        rows = [l for l in lines[3:] if l.strip()]
        assert len(rows) == int(ep["steps"])
        assert json.loads(ep["final_state"])["speed"] == pytest.approx(float(rows[-1].split(",")[header.index("speed_after")]), abs=1e-5)
    config = json.loads((out / "run_config.json").read_text())
    assert config["episode_count"] == 4
    assert config["tracks"]["train"]["samples_abs_curvature_gt_1_over_half_width"] == 30
    # a second run into the same directory is refused rather than overwritten
    with pytest.raises(SystemExit):
        R.main(argv)
    # the random policy episodes (failures) are among the traces
    failed = [e for e in episodes if e["policy"] == "random"]
    assert len(failed) == 2 and all(e["completion"] == "False" for e in failed)
    assert all(e["termination_reason"] for e in failed)


def csv_rows(path):
    import csv
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


def test_summary_speed_statistics_are_consistent_with_steps():
    ep = R.run_episode("pure_pursuit", 202, "heldout", "legacy", False)
    sm = ep["summary"]
    speeds = [s["cartesian_speed"] for s in ep["steps"]]
    assert sm["cartesian_speed_max"] == pytest.approx(max(speeds))
    assert sm["cartesian_speed_median"] == pytest.approx(float(np.median(speeds)))
    assert sm["frenet_floor_steps"] == sum(int(s["frenet_floor_active"]) for s in ep["steps"])
    assert sm["steps"] == len(ep["steps"])
    assert all(not s["frenet_singular"] for s in ep["steps"])
    assert math.isfinite(sm["min_frenet_denominator"])


def test_experiment_checkpoint_evaluation_command_is_wired_and_labelled():
    # experiment.py cannot be imported without torch, so this checks the source contract
    # statically: the evaluation-only command exists, never trains, writes outside
    # artifacts/, and every row carries both the trained and the evaluated dynamics.
    source = (ROOT / "experiment.py").read_text()
    assert "def evaluate_checkpoints(" in source
    assert '"evaluate-checkpoints",' in source
    body = source[source.index("def evaluate_checkpoints("):source.index("def main():")]
    assert "model.learn(" not in body and "PPO(" not in body  # no training inside the evaluation command
    assert '"trained_dynamics": trained' in body and '"eval_dynamics": dynamics' in body
    assert 'CHECKPOINT_EVALUATIONS = (' in source
    # the three committed configurations, as trained
    assert '("solo", "solo_seed_{seed}.zip", False, "steady", "train", "legacy")' in source
    assert '("traffic", "traffic_seed_{seed}.zip", True, "weaver", "train", "legacy")' in source
    assert '("heldout", "traffic_seed_{seed}.zip", True, "weaver", "heldout", "legacy")' in source
    assert "already holds an evaluation" in body  # never overwrites
    assert "for eval_seed in EVAL_SEEDS:" in body  # every evaluation seed, not only the first
    assert '"train_seed": seed, "eval_seed": eval_seed' in body
    for name in ("solo_seed_11.zip", "solo_seed_22.zip", "solo_seed_33.zip", "traffic_seed_11.zip", "traffic_seed_22.zip", "traffic_seed_33.zip"):
        assert (ROOT / "artifacts" / name).exists()


# --------------------------------------------------------------------------- committed PPO checkpoint evaluations (CSV-only, no torch)


def _load_csv(path):
    import csv
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


def test_committed_checkpoint_evaluation_csvs_contract():
    # These CSVs are the record of a local run with the pinned torch stack (see the
    # README.txt beside them); the tests read them, they never load a checkpoint.
    for mode in ("legacy", "consistent"):
        csv_path = ROOT / "artifacts" / f"checkpoint_evaluation_{mode}" / "checkpoint_evaluation.csv"
        assert csv_path.exists(), f"missing {csv_path}"
        rows = _load_csv(csv_path)
        assert len(rows) == 9  # 3 configurations x 3 training seeds, evaluation seed 101
        for row in rows:
            assert row["trained_dynamics"] == "legacy"
            assert row["eval_dynamics"] == mode
            assert float(row["speed_max"]) <= 4.0 + 1e-9  # internal cap never exceeded
            if mode == "consistent":
                assert int(row["frenet_floor_steps"]) == 0
            else:
                assert int(row["frenet_floor_steps"]) > 0  # the committed laps used the floor
                assert int(row["frenet_singular_steps"]) == 0  # which hid the singularity
                assert float(row["cartesian_speed_max"]) > 4.0  # the reproduced speed excess
    # the committed legacy laps reached or crossed the fold: min 1 - kappa*d <= 0 in at least one
    legacy = _load_csv(ROOT / "artifacts" / "checkpoint_evaluation_legacy" / "checkpoint_evaluation.csv")
    assert min(float(r["min_frenet_denominator"]) for r in legacy) < 0.0


def test_legacy_checkpoint_evaluation_matches_committed_csvs():
    legacy_rows = {r["policy"]: r for r in _load_csv(ROOT / "artifacts" / "checkpoint_evaluation_legacy" / "checkpoint_evaluation.csv")}
    committed = {}
    for family, policy_prefix, csv_name in (("solo", "ppo_seed_", "solo_smoke.csv"),
                                            ("traffic", "traffic_ppo_seed_", "traffic_smoke.csv"),
                                            ("heldout", "traffic_ppo_seed_", "heldout_circuit.csv")):
        for seed in (11, 22, 33):
            committed[(family, seed)] = next(r for r in _load_csv(ROOT / "artifacts" / csv_name)
                                             if r["policy"] == f"{policy_prefix}{seed}" and r["seed"] == "101")
    assert set(legacy_rows) == {f"{f}_seed_{s}" for f, s in committed}
    for (family, seed), ref in committed.items():
        got = legacy_rows[f"{family}_seed_{seed}"]
        for col in ("completion", "wall_contacts", "track_limit_violations", "caused_contacts", "overtakes", "reverse_steps"):
            assert int(got[col]) == int(ref[col]), f"{family}_seed_{seed} {col}: {got[col]} != {ref[col]}"
        assert float(got["lap_time"]) == pytest.approx(float(ref["lap_time"]), abs=1e-9)
        assert float(got["distance"]) == pytest.approx(float(ref["distance"]), abs=1e-9)


def test_consistent_checkpoint_evaluation_summary_matches_the_readme_statement():
    rows = _load_csv(ROOT / "artifacts" / "checkpoint_evaluation_consistent" / "checkpoint_evaluation.csv")
    finished = [r for r in rows if r["status"] == "finished"]
    singular = [r for r in rows if r["termination_reason"] == "frenet_singular"]
    assert len(finished) == 2 and len(singular) == 7
    assert all(77.0 <= float(r["lap_progress"]) * 100 <= 79.0 for r in singular)
    # drawn speed spikes in the fold neighbourhood exist in this pre-margin run (the reason the margin exists)
    assert max(float(r["cartesian_speed_max"]) for r in rows) > 9.0


def test_v2_checkpoint_evaluation_csvs_contract():
    for mode in ("legacy", "consistent"):
        csv_path = ROOT / "artifacts" / f"checkpoint_evaluation_{mode}_v2" / "checkpoint_evaluation.csv"
        assert csv_path.exists(), f"missing {csv_path}"
        rows = _load_csv(csv_path)
        assert len(rows) == 27
        for row in rows:
            assert row["trained_dynamics"] == "legacy"
            assert row["eval_dynamics"] == mode
            assert float(row["speed_max"]) <= 4.0 + 1e-9
            if mode == "consistent":
                assert int(row["frenet_floor_steps"]) == 0
            else:
                assert int(row["frenet_floor_steps"]) > 0
                assert int(row["frenet_singular_steps"]) == 0


def test_v2_legacy_checkpoint_evaluation_matches_all_27_committed_rows():
    legacy_rows = {
        (r["policy"], r["eval_seed"]): r
        for r in _load_csv(ROOT / "artifacts" / "checkpoint_evaluation_legacy_v2" / "checkpoint_evaluation.csv")
    }
    committed = {}
    for family, policy_prefix, csv_name in (("solo", "ppo_seed_", "solo_smoke.csv"),
                                            ("traffic", "traffic_ppo_seed_", "traffic_smoke.csv"),
                                            ("heldout", "traffic_ppo_seed_", "heldout_circuit.csv")):
        for row in _load_csv(ROOT / "artifacts" / csv_name):
            if row["policy"].startswith(policy_prefix):
                train_seed = row["policy"][len(policy_prefix):]
                committed[(f"{family}_seed_{train_seed}", row["seed"])] = row
    assert set(legacy_rows) == set(committed) and len(committed) == 27
    dnf_count = 0
    for key, ref in committed.items():
        got = legacy_rows[key]
        for col in ("completion", "wall_contacts", "track_limit_violations", "caused_contacts", "overtakes", "reverse_steps"):
            assert int(got[col]) == int(ref[col]), f"{key} {col}: {got[col]} != {ref[col]}"
        if ref["lap_time"] == "":
            assert got["lap_time"] == ""
            assert int(got["completion"]) == 0
            assert got["termination_reason"] != ""
            dnf_count += 1
        else:
            assert float(got["lap_time"]) == pytest.approx(float(ref["lap_time"]), abs=1e-9)
        assert float(got["distance"]) == pytest.approx(float(ref["distance"]), abs=1e-9)
    assert dnf_count == 4


def test_experiment_cli_defaults_to_the_committed_dynamics():
    # Protection for the committed artifacts: experiment.py must default to the legacy
    # dynamics so `preview`, `heldout`, `demo` and the training commands reproduce the
    # committed files; the audited fix is opt-in via --dynamics consistent.
    source = (ROOT / "experiment.py").read_text()
    assert '_dynamics = DYNAMICS["legacy"]' in source and '_dynamics_name = "legacy"' in source
    main_block = source[source.index("def main():"):]
    assert 'default="legacy"' in main_block
    assert 'print(f"dynamics: {args.dynamics}"' in main_block
    assert "will replace files produced under the legacy dynamics" in main_block


def test_experiment_checkpoint_evaluation_trace_option():
    # Phase 4 completeness for PPO episodes: --trace writes the runner's compact per-step
    # CSV for every checkpoint episode, failures included; the summary CSV gains trace_file.
    source = (ROOT / "experiment.py").read_text()
    assert '"--trace",' in source
    body = source[source.index("def evaluate_checkpoints("):source.index("def main():")]
    assert "trace: bool = False" in body
    assert 'out_dir / "traces"' in body
    assert '"trace_file"]' in body
    for column in ("cartesian_speed", "frenet_denominator", "frenet_singular", "lap_progress", "action_steer"):
        assert column in body
