"""Instrumented evaluation: a complete per-step trace for every episode, failures included.

Historical evaluation kept only the positions of one completed lap per policy, so the
four DNF episodes in the committed CSVs have no trace at all. This runner records, for
every episode, the initial state, per-step kinematics, Frenet-map validity, actions,
reward terms, status and termination reason, and writes them to a new directory. It
never touches the historical artifacts.

Policies (both deterministic given the seed):
  pure_pursuit  the scripted curvature feed-forward controller from experiment.py
                (copied verbatim; `pure_pursuit` is its historical label, it is not a
                pure-pursuit controller; `curvature_feedforward` is an accepted alias)
  random        uniform actions from a seeded RNG, the "untrained" reference

Dynamics modes (identical observation/action/reward contract):
  legacy        frenet_validity="clamp", one 0.1 s Euler step (the committed dynamics)
  consistent    frenet_validity="terminate", 20 substeps, exact Frenet rates

Usage:
  python scripts/run_evaluation.py --out artifacts/instrumented [--seeds 101 202 303]
      [--tracks train heldout] [--modes legacy consistent] [--policies pure_pursuit random]
      [--traffic] ; python -m pytest tests/test_instrumented_evaluation.py
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from racing_env import RacingEnv, TRACKS, make_track_spec, load_track_points, register_track, validate_tracks  # noqa: E402

MODES = {"legacy": {"frenet_validity": "clamp", "integration_substeps": 1},
         "consistent": {"frenet_validity": "terminate", "integration_substeps": 20}}


def pure_pursuit_action(env: RacingEnv) -> np.ndarray:
    # Verbatim copy of experiment.py::pure_pursuit_action so the historical baseline
    # can be re-run without importing torch/SB3.
    _, _, curvature = env.track.geometry(env.s_total + 1.2)
    feed_forward = math.atan(env.WHEELBASE * curvature)
    steering = np.clip(
        (feed_forward - 1.4 * env.heading_error - 0.8 * env.lateral_offset) / env.MAX_STEER,
        -1.0,
        1.0,
    )
    target_speed = float(np.clip(2.8 / (1.0 + 5.0 * abs(curvature)), 1.0, 2.6))
    acceleration = np.clip((target_speed - env.speed) / 1.5, -1.0, 1.0)
    return np.array([steering, acceleration], dtype=np.float32)


def random_action(rng: np.random.Generator) -> np.ndarray:
    return rng.uniform(-1.0, 1.0, size=2).astype(np.float32)


def run_episode(policy: str, seed: int, track: str, mode: str, traffic: bool,
                lidar_noise_std: float = 0.0, lidar_dropout_prob: float = 0.0) -> dict:
    env = RacingEnv(traffic=traffic, opponent_style="weaver", reward_profile="v2", track=track, **MODES[mode],
                    lidar_noise_std=lidar_noise_std, lidar_dropout_prob=lidar_dropout_prob)
    obs, info = env.reset(seed=seed)
    rng = np.random.default_rng(seed)
    initial = {
        "s_total": env.s_total,
        "lateral_offset": env.lateral_offset,
        "heading_error": env.heading_error,
        "speed": env.speed,
        "steering": env.steering,
        "position": [float(x) for x in env.ego_position()],
    }
    steps = []
    terminated = truncated = False
    while not (terminated or truncated):
        action = pure_pursuit_action(env) if policy in ("pure_pursuit", "curvature_feedforward") else random_action(rng)
        position_before = env.ego_position()
        obs, reward, terminated, truncated, info = env.step(action)
        position = env.ego_position()
        f = info["frenet"]
        steps.append({
            "t": env.step_count * env.DT,
            "position": [float(position[0]), float(position[1])],
            "delta_xy": [float(position[0] - position_before[0]), float(position[1] - position_before[1])],
            "dt": env.DT,
            "speed": f["speed"],
            "speed_after": env.speed,
            "cartesian_speed": f["cartesian_speed"],
            "heading_error": env.heading_error,
            "steering": env.steering,
            "s_total": f["s_total"],
            "lateral_offset": f["lateral_offset"],
            "curvature": f["curvature"],
            "frenet_denominator": f["denominator"],
            "frenet_floor_active": f["floor_active"],
            "frenet_singular": f["singular"],
            "lap_progress": env.s_total / env.track.lap_length,
            "action": [float(action[0]), float(action[1])],
            "reward": float(reward),
            "reward_terms": {k: float(v) for k, v in info["reward_terms"].items()},
            "wall_contact": bool(abs(env.lateral_offset) >= env.track.half_width - 0.12),
            "off_track": bool(abs(env.lateral_offset) > env.track.half_width),
            "min_lidar_range": float(np.min(obs[: env.BEAMS]) * env.MAX_RANGE) if env.BEAMS else None,
        })
    summary = {
        "policy": policy,
        "seed": seed,
        "track": track,
        "mode": mode,
        "traffic": traffic,
        "lidar_noise_std": lidar_noise_std,
        "lidar_dropout_prob": lidar_dropout_prob,
        "steps": env.step_count,
        "duration_s": env.step_count * env.DT,
        "completion": bool(info["completion"]),
        "status": "finished" if info["completion"] else ("terminated" if terminated else "truncated"),
        "termination_reason": info["termination_reason"],
        "lap_time": info["lap_time"],
        "distance": info["distance"],
        "lap_progress": env.s_total / env.track.lap_length,
        "wall_contacts": info["wall_contacts"],
        "track_limit_violations": info["track_limit_violations"],
        "caused_contacts": info["caused_contacts"],
        "overtakes": info["overtakes"],
        "reverse_steps": info["reverse_steps"],
        "frenet_singular_steps": info["frenet_singular_steps"],
        "frenet_floor_steps": sum(int(s["frenet_floor_active"]) for s in steps),
        "speed_max": max((s["speed"] for s in steps), default=0.0),
        "cartesian_speed_max": max((s["cartesian_speed"] for s in steps), default=0.0),
        "cartesian_speed_median": float(np.median([s["cartesian_speed"] for s in steps])) if steps else 0.0,
        "steps_cartesian_above_cap": sum(int(s["cartesian_speed"] > env.MAX_SPEED * 1.0125) for s in steps),
        "min_frenet_denominator": min((s["frenet_denominator"] for s in steps), default=float("nan")),
        "min_abs_lateral_offset": min((abs(s["lateral_offset"]) for s in steps), default=0.0),
        "max_abs_lateral_offset": max((abs(s["lateral_offset"]) for s in steps), default=0.0),
        "final_state": {k: (float(v) if not isinstance(v, list) else v) for k, v in {
            "s_total": env.s_total, "lateral_offset": env.lateral_offset, "heading_error": env.heading_error,
            "speed": env.speed, "steering": env.steering, "position": [float(x) for x in env.ego_position()],
        }.items()},
    }
    return {"summary": summary, "initial_state": initial, "steps": steps}


def write_outputs(episodes: list[dict], out_dir: Path, args: argparse.Namespace) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    traces_dir = out_dir / "traces"
    traces_dir.mkdir(exist_ok=True)
    # Per-step traces are written as compact CSV (one row per step, floats rounded to
    # 5 decimals) with the episode header in the first comment lines; JSON is kept for
    # the summary and the run configuration.
    step_fields = list(episodes[0]["steps"][0].keys()) if episodes and episodes[0]["steps"] else []
    step_fields = [f for f in step_fields if f not in {"reward_terms", "delta_xy"}]
    for ep in episodes:
        sm = ep["summary"]
        name = f"{sm['policy']}_{sm['track']}_{sm['mode']}_{'traffic' if sm['traffic'] else 'solo'}_seed{sm['seed']}"
        ep["summary"]["trace_file"] = f"traces/{name}.csv"
        with open(traces_dir / f"{name}.csv", "w", newline="") as fh:
            fh.write(f"# policy={sm['policy']} track={sm['track']} mode={sm['mode']} traffic={sm['traffic']} seed={sm['seed']}\n")
            fh.write("# initial_state: " + json.dumps(ep["initial_state"], default=float) + "\n")
            writer = csv.writer(fh)
            writer.writerow(step_fields + ["dx", "dy"] + [f"reward_{k}" for k in (ep["steps"][0]["reward_terms"] if ep["steps"] else {})])
            for st in ep["steps"]:
                row = []
                for f in step_fields:
                    v = st[f]
                    if isinstance(v, list):
                        v = ";".join(f"{x:.5f}" for x in v)
                    elif isinstance(v, float):
                        v = f"{v:.5f}"
                    row.append(v)
                row += [f"{st['delta_xy'][0]:.5f}", f"{st['delta_xy'][1]:.5f}"]
                row += [f"{float(st['reward_terms'][k]):.5f}" for k in st["reward_terms"]]
                writer.writerow(row)
    fields = [k for k in episodes[0]["summary"].keys()] if episodes else []
    with open(out_dir / "episodes.csv", "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        for ep in episodes:
            writer.writerow({k: json.dumps(v) if isinstance(v, (dict, list)) else v for k, v in ep["summary"].items()})
    meta = {
        "numpy": np.__version__,
        "python": sys.version.split()[0],
        "config": {"seeds": args.seeds, "tracks": args.tracks, "modes": args.modes, "policies": args.policies, "traffic": args.traffic,
                   "lidar_noise_std": args.lidar_noise_std, "lidar_dropout_prob": args.lidar_dropout_prob},
        "mode_settings": MODES,
        "tracks": validate_tracks(),
        "episode_count": len(episodes),
    }
    with open(out_dir / "run_config.json", "w") as fh:
        json.dump(meta, fh, indent=1, default=float)


def speed_audit() -> dict:
    # Phase 3 audit: (a) re-derive the Cartesian speed along the committed trajectory
    # SVGs with the same projection code as the committed stdlib audit (the SVG holds
    # one ego_position() point per 0.1 s step), (b) state the internal speed cap, and
    # (c) run the deterministic known-speed test in both dynamics modes. Explicit
    # PASS/FAIL: the consistent mode must keep |dp|/dt within 10% of the cap; the
    # legacy mode is reported, not judged, because it is the mechanism under audit.
    sys.path.insert(0, str(ROOT / "scripts"))
    import analyze_committed_rollouts as A  # stdlib only; unmodified

    committed = {}
    for t in A.TRACES:
        track = A.Track(t["track"], A.TRAIN_POINTS if t["track"] == "train" else A.HELDOUT_POINTS)
        px, W, H, _ = A.read_trace_svg(ROOT / t["svg"])
        pts = A.to_world(px, track.bounds, W, H, A.SVG_PADDING, A.SVG_MARGIN)
        chord = np.linalg.norm(np.diff(pts, axis=0), axis=1) / 0.1
        committed[t["svg"]] = {
            "label": t["label"], "steps": int(len(chord)), "peak_mps": float(chord.max()),
            "median_mps": float(np.median(chord)),
            "steps_above_cap": int((chord > 4.0 * 1.0125).sum()),
        }
    known = {}
    for mode, settings in MODES.items():
        env = RacingEnv(traffic=False, reward_profile="v2", track="train", **settings)
        obs, info = env.reset(seed=0)
        env.lateral_offset = 0.6
        peak = 0.0
        floors = 0
        for _ in range(400):
            _, _, curvature = env.track.geometry(env.s_total + 0.6)
            ff = math.atan(env.WHEELBASE * curvature)
            steering = np.clip((ff - 3.0 * env.heading_error - 2.5 * (env.lateral_offset - 0.6)) / env.MAX_STEER, -1, 1)
            acceleration = 1.0 if env.speed < env.MAX_SPEED - 1e-9 else 0.0
            obs, reward, terminated, truncated, info = env.step(np.array([steering, acceleration], dtype=np.float32))
            peak = max(peak, info["frenet"]["cartesian_speed"])
            floors += int(info["frenet"]["floor_active"])
            if terminated or truncated:
                break
        known[mode] = {"peak_cartesian_mps": peak, "floor_steps": floors, "steps": env.step_count,
                       "termination_reason": info["termination_reason"],
                       "pass": bool(peak <= env.MAX_SPEED * 1.10) if mode == "consistent" else None}
    return {"internal_cap_mps": RacingEnv.MAX_SPEED, "committed_traces": committed,
            "known_speed_test": known,
            "pass": known["consistent"]["pass"] is True}


def summarize(out_dir: Path) -> list[dict]:
    # Group episodes.csv by (mode, policy, track) and report distributions over seeds,
    # never a single best lap. Returns the table rows (also printed by --summarize).
    with open(out_dir / "episodes.csv", newline="") as fh:
        rows = list(csv.DictReader(fh))
    groups: dict[tuple, list[dict]] = {}
    for r in rows:
        groups.setdefault((r["mode"], r["policy"], r["track"]), []).append(r)
    table = []
    for (mode, policy, track), eps in sorted(groups.items()):
        laps = [float(e["lap_time"]) for e in eps if e["completion"] == "True"]
        speeds = [float(e["speed_max"]) for e in eps]
        cart = [float(e["cartesian_speed_max"]) for e in eps]
        prog = [float(e["lap_progress"]) for e in eps]
        table.append({
            "mode": mode, "policy": policy, "track": track, "episodes": len(eps),
            "seeds": [int(e["seed"]) for e in eps],
            "completed": sum(e["completion"] == "True" for e in eps),
            "off_track": sum(e["termination_reason"] == "track_limit" for e in eps),
            "collision": sum(e["termination_reason"] == "collision" for e in eps),
            "time_limit": sum(e["termination_reason"] == "time_limit" for e in eps),
            "frenet_singular": sum(int(e["frenet_singular_steps"]) for e in eps),
            "frenet_floor_steps": sum(int(e["frenet_floor_steps"]) for e in eps),
            "steps_above_cap": sum(int(e["steps_cartesian_above_cap"]) for e in eps),
            "lap_time_s": {"min": min(laps), "median": sorted(laps)[len(laps) // 2], "max": max(laps)} if laps else None,
            "lap_progress": {"min": min(prog), "median": sorted(prog)[len(prog) // 2], "max": max(prog)},
            "speed_max_mps": {"min": min(speeds), "max": max(speeds)},
            "cartesian_speed_max_mps": {"min": min(cart), "max": max(cart)},
            "wall_contacts": sum(int(e["wall_contacts"]) for e in eps),
            "track_limit_violations": sum(int(e["track_limit_violations"]) for e in eps),
            "caused_contacts": sum(int(e["caused_contacts"]) for e in eps),
        })
    return table


def print_summary(table: list[dict]) -> None:
    print(f"{'mode':10s} {'policy':12s} {'track':10s} {'n':>2s} {'done':>4s} {'off':>3s} {'col':>3s} {'tlim':>4s} {'sing':>4s} {'floor':>5s} {'>cap':>4s} {'lap_s med (min-max)':>22s} {'progress med':>12s} {'v_max':>5s} {'cart_max':>9s}")
    for r in table:
        lap = r["lap_time_s"]; lap_s = f"{lap['median']:.1f} ({lap['min']:.1f}-{lap['max']:.1f})" if lap else "-"
        print(f"{r['mode']:10s} {r['policy']:12s} {r['track']:10s} {r['episodes']:2d} {r['completed']:4d} {r['off_track']:3d} {r['collision']:3d} {r['time_limit']:4d} "
              f"{r['frenet_singular']:4d} {r['frenet_floor_steps']:5d} {r['steps_above_cap']:4d} {lap_s:>22s} {r['lap_progress']['median']*100:11.1f}% "
              f"{r['speed_max_mps']['max']:5.2f} {r['cartesian_speed_max_mps']['max']:9.2f}")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default="artifacts/instrumented")
    parser.add_argument("--seeds", type=int, nargs="+", default=[101, 202, 303])
    parser.add_argument("--tracks", nargs="+", default=["train", "heldout"])
    parser.add_argument("--modes", nargs="+", default=["legacy", "consistent"], choices=list(MODES))
    parser.add_argument("--policies", nargs="+", default=["pure_pursuit", "random"])
    parser.add_argument("--traffic", action="store_true")
    parser.add_argument("--lidar-noise-std", type=float, default=0.0, help="optional LiDAR range noise (m); default OFF")
    parser.add_argument("--lidar-dropout-prob", type=float, default=0.0, help="optional LiDAR dropout probability; default OFF")
    parser.add_argument("--track-file", nargs=2, action="append", metavar=("NAME", "JSON"),
                        help="register a generated circuit from a JSON control-point file (Phase 6 interface)")
    parser.add_argument("--summarize", metavar="DIR",
                        help="print the distribution table for an existing run directory and exit")
    parser.add_argument("--speed-audit", action="store_true",
                        help="reproduce the committed-trace speed numbers and run the known-speed test")
    args = parser.parse_args(argv)
    if args.speed_audit:
        report = speed_audit()
        print(json.dumps(report, indent=1, default=float))
        print("SPEED AUDIT:", "PASS" if report["pass"] else "FAIL",
              "(consistent mode keeps the rendered Cartesian speed within 10% of the internal cap)")
        return 0 if report["pass"] else 1
    if args.summarize:
        table = summarize(ROOT / args.summarize)
        print_summary(table)
        with open(ROOT / args.summarize / "summary.json", "w") as fh:
            json.dump(table, fh, indent=1, default=float)
        return 0
    if args.track_file:
        for name, path in args.track_file:
            points = load_track_points(path)
            main_straight = (points[0], points[0])
            spec = make_track_spec(name, points, main_straight, strict=False)
            report = spec.validate()
            register_track(spec, replace=True)
            print(f"registered track {name!r} from {path}: lap {report['lap_length_m']:.2f} m, "
                  f"offset map valid on ribbon: {report['offset_map_valid_on_ribbon']}, "
                  f"|k|*w>1 samples: {report['samples_abs_curvature_gt_1_over_half_width']}")
    out_dir = ROOT / args.out
    if (out_dir / "episodes.csv").exists():
        # Never overwrite a previous run silently; the historical artifacts are untouchable.
        parser.error(f"{out_dir} already holds a run; choose a new --out directory")
    episodes = []
    for mode in args.modes:
        for policy in args.policies:
            for track in args.tracks:
                for seed in args.seeds:
                    ep = run_episode(policy, seed, track, mode, args.traffic, args.lidar_noise_std, args.lidar_dropout_prob)
                    episodes.append(ep)
                    sm = ep["summary"]
                    print(f"{mode:10s} {policy:12s} {track:7s} seed {seed}: {sm['steps']:4d} steps, {sm['status']:9s} "
                          f"({sm['termination_reason']}), progress {sm['lap_progress'] * 100:5.1f}%, "
                          f"v_max {sm['speed_max']:.2f}, cart_max {sm['cartesian_speed_max']:.2f}, "
                          f"floor {sm['frenet_floor_steps']}, singular {sm['frenet_singular_steps']}")
    write_outputs(episodes, out_dir, args)
    table = summarize(out_dir)
    with open(out_dir / "summary.json", "w") as fh:
        json.dump(table, fh, indent=1, default=float)
    print()
    print_summary(table)
    print(f"\nwrote {len(episodes)} traces + episodes.csv + summary.json + run_config.json to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
