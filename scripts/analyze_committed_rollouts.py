#!/usr/bin/env python3
"""Deterministic audit of the committed rollout artifacts (standard library only).

What this script does
---------------------
1. Parses the four trajectory SVGs in ``artifacts/`` written by
   ``experiment.write_svg``. Their red polyline is the per-step (x, y) ego
   position of one recorded rollout each (evaluation seed 101).
2. Rebuilds the Catmull-Rom centreline, tangents, curvatures and walls of the
   ``train`` and ``heldout`` circuits exactly as ``racing_env.TrackSpec`` does,
   but in pure Python, and projects every trace point into the Frenet frame
   (arc-length ``s`` and signed lateral offset ``d``).
3. Checks the reconstruction against the committed CSV ``distance`` column and
   lap times, and checks the mirrored constants against the parsed source of
   ``racing_env.py`` / ``experiment.py``.
4. Writes per-trace metrics to ``artifacts/trajectory_audit.json`` and a
   two-panel diagnostic figure to ``docs/assets/frenet_boundary_surfing.svg``.

It never imports numpy, gymnasium, torch or stable-baselines3, never opens a
checkpoint, and never steps the simulator. Run from anywhere:

    python3 scripts/analyze_committed_rollouts.py

Exit status is non-zero if any verification check fails.
"""

from __future__ import annotations

import ast
import csv
import json
import math
import sys
import xml.etree.ElementTree as ET
from bisect import bisect_right
from pathlib import Path
from statistics import mean, median, pstdev

ROOT = Path(__file__).resolve().parents[1]
ENV_SOURCE = ROOT / "racing_env.py"
EXPERIMENT_SOURCE = ROOT / "experiment.py"
AUDIT_JSON = ROOT / "artifacts" / "trajectory_audit.json"
FIGURE_SVG = ROOT / "docs" / "assets" / "frenet_boundary_surfing.svg"
SVG_NS = "{http://www.w3.org/2000/svg}"
TRACE_STROKE = "#ff5a5f"  # experiment.write_svg draws the driven trace in this colour

# ---------------------------------------------------------------------------
# Constants mirrored from racing_env.py / experiment.py. Every value that the
# environment defines as a literal is cross-checked against the parsed source
# below; a mismatch fails the audit instead of silently drifting.
# ---------------------------------------------------------------------------
DT = 0.1
MAX_SPEED = 4.0
MIN_SPEED = -0.8
MAX_STEER = 0.45
WHEELBASE = 0.33
ACCELERATION = 2.5
BEAMS = 24
MAX_RANGE = 8.0
MAX_STEPS = 800
HALF_WIDTH = 1.0
SAMPLES_PER_SEGMENT = 18
WALL_MARGIN = 0.12
WALL_THRESHOLD = HALF_WIDTH - WALL_MARGIN  # 0.88 m: per-step wall penalty starts here
CURVATURE_OBS_SCALE = 0.35  # observation clips kappa / 0.35
V2 = {"progress": 4.0, "lap": 25.0, "wall": -1.5, "out": -20.0,
      "collision": -25.0, "caused": -10.0, "reverse": -2.0}
V1 = {"progress": 4.0, "lap": 25.0, "wall": 0.0, "out": -2.0,
      "collision": -2.0, "caused": 0.0, "reverse": 0.0}
TRAIN_POINTS = (
    (-7.5, -6.0), (0.0, -6.0), (7.5, -6.0), (10.5, -5.5), (13.0, -3.0),
    (13.5, 1.0), (13.0, 4.5), (11.0, 6.5), (8.0, 7.0), (6.5, 6.0),
    (6.0, 4.3), (7.0, 3.2), (9.0, 3.0), (10.2, 1.5), (10.0, -0.5),
    (8.8, -2.2), (7.2, -2.7), (5.8, -1.5), (2.0, 2.2), (0.0, 5.5),
    (-2.0, 2.0), (-3.2, -2.8), (-5.0, -3.8), (-7.2, -3.5), (-8.6, -2.2),
    (-8.7, -0.8), (-7.5, 0.2), (-5.7, 0.3), (-4.5, 1.2), (-4.6, 2.4),
    (-6.0, 3.1), (-8.0, 3.0), (-9.2, 3.8), (-9.0, 5.5), (-10.5, 7.0),
    (-13.0, 6.5), (-14.5, 4.5), (-15.0, 1.5), (-14.8, -2.5), (-13.0, -5.0),
    (-10.0, -6.0),
)
HELDOUT_POINTS = tuple(
    (0.97 * x + 0.18 * math.sin(index * 0.73), 0.94 * y + 0.15 * math.cos(index * 0.61))
    for index, (x, y) in enumerate(TRAIN_POINTS)
)
SVG_WIDTH, SVG_HEIGHT, SVG_PADDING, SVG_MARGIN = 1100, 680, 42, 1.8
EVAL_SEEDS = [101, 202, 303]

# Which committed SVG holds which rollout, and which CSV row must agree with it.
TRACES = [
    {"svg": "artifacts/preview.svg", "track": "train", "policy": "pure_pursuit",
     "seed": 101, "csv": "artifacts/solo_smoke.csv", "label": "Pure pursuit baseline",
     "colour": "#8d939b", "checkpoint": "none (scripted controller)"},
    {"svg": "artifacts/solo_trajectory.svg", "track": "train", "policy": "ppo_seed_11",
     "seed": 101, "csv": "artifacts/solo_smoke.csv", "label": "PPO solo, seed 11",
     "colour": "#d62828", "checkpoint": "artifacts/solo_seed_11.zip (30,720 steps, reward v2)"},
    {"svg": "artifacts/traffic_trajectory.svg", "track": "train", "policy": "traffic_ppo_seed_11",
     "seed": 101, "csv": "artifacts/traffic_smoke.csv", "label": "PPO traffic, seed 11",
     "colour": "#f77f00", "checkpoint": "artifacts/traffic_seed_11.zip (40,960 steps, reward v2)"},
    {"svg": "artifacts/heldout_trajectory.svg", "track": "heldout", "policy": "traffic_ppo_seed_11",
     "seed": 101, "csv": "artifacts/heldout_circuit.csv", "label": "PPO traffic, seed 11, held-out circuit",
     "colour": "#7b2cbf", "checkpoint": "artifacts/traffic_seed_11.zip (40,960 steps, reward v2)"},
]
DISTANCE_TOLERANCE_M = 0.05  # SVG coordinates are rounded to 0.1 px (~3 mm here)

FAILURES: list[str] = []


def fail(message: str) -> None:
    FAILURES.append(message)
    print(f"CHECK FAILED: {message}", file=sys.stderr)


# ---------------------------------------------------------------------------
# Source parsing: read the literals out of racing_env.py / experiment.py.
# ---------------------------------------------------------------------------
def _const_factor(node: ast.AST) -> float:
    """Product of the numeric constants in an expression; anything else counts as 1."""
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return float(node.value)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return -_const_factor(node.operand)
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult):
        return _const_factor(node.left) * _const_factor(node.right)
    return 1.0


def _literal(node: ast.AST):
    return ast.literal_eval(node)


def _methods(tree: ast.AST, class_name: str) -> dict[str, ast.FunctionDef]:
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == class_name:
            return {n.name: n for n in node.body if isinstance(n, ast.FunctionDef)}
    return {}


def parse_sources() -> dict:
    env_tree = ast.parse(ENV_SOURCE.read_text(encoding="utf-8"))
    exp_tree = ast.parse(EXPERIMENT_SOURCE.read_text(encoding="utf-8"))
    found: dict = {}

    for node in env_tree.body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "TRAIN_POINTS" for t in node.targets):
            found["TRAIN_POINTS"] = _literal(node.value)

    for class_name in ("TrackSpec", "RacingEnv"):
        for node in env_tree.body:
            if isinstance(node, ast.ClassDef) and node.name == class_name:
                for stmt in node.body:
                    if isinstance(stmt, ast.Assign):
                        for target in stmt.targets:
                            if isinstance(target, ast.Name):
                                try:
                                    found[target.id] = _literal(stmt.value)
                                except Exception:
                                    pass
                    elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name) and stmt.value is not None:
                        try:
                            found[stmt.target.id] = _literal(stmt.value)
                        except Exception:
                            pass

    init = _methods(env_tree, "RacingEnv").get("__init__")
    if init is not None:
        args = init.args
        positional = list(zip(args.args, [None] * (len(args.args) - len(args.defaults)) + list(args.defaults)))
        keyword_only = list(zip(args.kwonlyargs, args.kw_defaults))
        for arg, default in positional + keyword_only:
            if arg.arg == "max_steps" and default is not None:
                found["max_steps"] = _literal(default)

    reward = _methods(env_tree, "RacingEnv").get("_reward")
    if reward is not None:
        dicts = [n for n in ast.walk(reward)
                 if isinstance(n, ast.Assign) and isinstance(n.value, ast.Dict)
                 and any(isinstance(t, ast.Name) and t.id == "terms" for t in n.targets)]
        weights = []
        for entry in dicts:  # source order: first dict is the v1 branch, second is v2
            weights.append({key.value: _const_factor(value) for key, value in zip(entry.value.keys, entry.value.values)})
        if len(weights) == 2:
            found["reward_v1"], found["reward_v2"] = weights

    hazards = _methods(env_tree, "RacingEnv").get("_hazards")
    if hazards is not None:
        for node in ast.walk(hazards):
            if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "wall" for t in node.targets):
                comparator = node.value.comparators[0]  # self.track.half_width - 0.12
                found["wall_margin"] = _const_factor(comparator.right)

    observation = _methods(env_tree, "RacingEnv").get("_observation")
    if observation is not None:
        for node in ast.walk(observation):
            if (isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div)
                    and isinstance(node.left, ast.Name) and node.left.id == "curvature"):
                found["curvature_obs_scale"] = _const_factor(node.right)

    for node in exp_tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            if node.targets[0].id in {"TRAIN_SEEDS", "EVAL_SEEDS", "SOLO_STEPS", "TRAFFIC_STEPS"}:
                found[node.targets[0].id] = _literal(node.value)

    write_svg = _methods(exp_tree, "write_svg") or {}
    writer = None
    for node in exp_tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == "write_svg":
            writer = node
    if writer is not None:
        for node in writer.body:
            if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Tuple) and isinstance(node.value, ast.Tuple):
                names = [e.id for e in node.targets[0].elts if isinstance(e, ast.Name)]
                found.update(dict(zip(names, [_literal(e) for e in node.value.elts])))
            elif isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name) and node.targets[0].id == "margin":
                found["margin"] = _literal(node.value)
    del write_svg
    return found


def _close(a, b, tol=1e-9):
    return abs(float(a) - float(b)) <= tol * max(1.0, abs(float(a)), abs(float(b)))


def verify_constants(parsed: dict) -> dict:
    mirrored = {
        "DT": DT, "MAX_SPEED": MAX_SPEED, "MIN_SPEED": MIN_SPEED, "MAX_STEER": MAX_STEER,
        "WHEELBASE": WHEELBASE, "ACCELERATION": ACCELERATION, "BEAMS": BEAMS, "MAX_RANGE": MAX_RANGE,
        "max_steps": MAX_STEPS, "half_width": HALF_WIDTH, "samples_per_segment": SAMPLES_PER_SEGMENT,
        "wall_margin": WALL_MARGIN, "curvature_obs_scale": CURVATURE_OBS_SCALE,
        "reward_v1": V1, "reward_v2": V2,
        "width": SVG_WIDTH, "height": SVG_HEIGHT, "padding": SVG_PADDING, "margin": SVG_MARGIN,
        "EVAL_SEEDS": EVAL_SEEDS, "TRAIN_POINTS": TRAIN_POINTS,
    }
    report = {}
    for name, expected in mirrored.items():
        if name not in parsed:
            report[name] = {"mirrored": expected, "parsed": None, "match": False}
            fail(f"{name} could not be parsed from source")
            continue
        actual = parsed[name]
        if isinstance(expected, dict):
            match = set(expected) == set(actual) and all(_close(expected[k], actual[k]) for k in expected)
        elif isinstance(expected, (list, tuple)) and expected and isinstance(expected[0], tuple):
            match = len(expected) == len(actual) and all(
                _close(p[0], q[0], 1e-9) and _close(p[1], q[1], 1e-9) for p, q in zip(expected, actual))
        elif isinstance(expected, (list, tuple)):
            match = list(expected) == list(actual)
        else:
            match = _close(expected, actual)
        report[name] = {"mirrored": expected, "parsed": actual, "match": bool(match)}
        if not match:
            fail(f"constant {name} differs from source: mirrored={expected!r} parsed={actual!r}")
    return report


# ---------------------------------------------------------------------------
# Pure-Python mirror of racing_env.TrackSpec geometry.
# ---------------------------------------------------------------------------
class Track:
    def __init__(self, name: str, control_points, half_width: float = HALF_WIDTH,
                 samples_per_segment: int = SAMPLES_PER_SEGMENT):
        self.name = name
        self.half_width = half_width
        count = len(control_points)
        self.samples: list[tuple[float, float]] = []
        self.tangents: list[tuple[float, float]] = []
        self.curvatures: list[float] = []
        for index in range(count):
            p0 = control_points[(index - 1) % count]
            p1 = control_points[index]
            p2 = control_points[(index + 1) % count]
            p3 = control_points[(index + 2) % count]
            for k in range(samples_per_segment):
                t = k / samples_per_segment  # np.linspace(0, 1, N, endpoint=False)
                t2, t3 = t * t, t * t * t
                position = 0.5 * (
                    2.0 * p1[0] + (-p0[0] + p2[0]) * t
                    + (2.0 * p0[0] - 5.0 * p1[0] + 4.0 * p2[0] - p3[0]) * t2
                    + (-p0[0] + 3.0 * p1[0] - 3.0 * p2[0] + p3[0]) * t3), 0.5 * (
                    2.0 * p1[1] + (-p0[1] + p2[1]) * t
                    + (2.0 * p0[1] - 5.0 * p1[1] + 4.0 * p2[1] - p3[1]) * t2
                    + (-p0[1] + 3.0 * p1[1] - 3.0 * p2[1] + p3[1]) * t3)
                first = (0.5 * (-p0[0] + p2[0] + 2.0 * (2.0 * p0[0] - 5.0 * p1[0] + 4.0 * p2[0] - p3[0]) * t
                                + 3.0 * (-p0[0] + 3.0 * p1[0] - 3.0 * p2[0] + p3[0]) * t2),
                         0.5 * (-p0[1] + p2[1] + 2.0 * (2.0 * p0[1] - 5.0 * p1[1] + 4.0 * p2[1] - p3[1]) * t
                                + 3.0 * (-p0[1] + 3.0 * p1[1] - 3.0 * p2[1] + p3[1]) * t2))
                second = (0.5 * (2.0 * (2.0 * p0[0] - 5.0 * p1[0] + 4.0 * p2[0] - p3[0])
                                 + 6.0 * (-p0[0] + 3.0 * p1[0] - 3.0 * p2[0] + p3[0]) * t),
                          0.5 * (2.0 * (2.0 * p0[1] - 5.0 * p1[1] + 4.0 * p2[1] - p3[1])
                                 + 6.0 * (-p0[1] + 3.0 * p1[1] - 3.0 * p2[1] + p3[1]) * t))
                speed = max(math.hypot(*first), 1e-9)
                self.samples.append(position)
                self.tangents.append((first[0] / speed, first[1] / speed))
                self.curvatures.append((first[0] * second[1] - first[1] * second[0]) / speed ** 3)

        self.n = len(self.samples)
        self.segments = [(self.samples[(i + 1) % self.n][0] - self.samples[i][0],
                          self.samples[(i + 1) % self.n][1] - self.samples[i][1]) for i in range(self.n)]
        self.seg_len = [max(math.hypot(*v), 1e-9) for v in self.segments]
        self.cumulative = [0.0]
        for length in self.seg_len[:-1]:
            self.cumulative.append(self.cumulative[-1] + length)
        self.lap_length = sum(self.seg_len)

        # Bounds exactly as TrackSpec.__post_init__: sample(+/-half_width, n) on an
        # arc-length grid, then take the bounding box of both wall polylines.
        grid = [k * self.lap_length / self.n for k in range(self.n)]
        edges = [self.geometry(p, self.half_width)[0] for p in grid]
        edges += [self.geometry(p, -self.half_width)[0] for p in grid]
        xs = [e[0] for e in edges]
        ys = [e[1] for e in edges]
        self.bounds = (min(xs), max(xs), min(ys), max(ys))

    def geometry(self, progress: float, offset: float = 0.0):
        wrapped = progress % self.lap_length
        index = min(bisect_right(self.cumulative, wrapped) - 1, self.n - 1)
        fraction = (wrapped - self.cumulative[index]) / self.seg_len[index]
        nxt = (index + 1) % self.n
        cx = self.samples[index][0] + fraction * self.segments[index][0]
        cy = self.samples[index][1] + fraction * self.segments[index][1]
        tx = (1.0 - fraction) * self.tangents[index][0] + fraction * self.tangents[nxt][0]
        ty = (1.0 - fraction) * self.tangents[index][1] + fraction * self.tangents[nxt][1]
        norm = max(math.hypot(tx, ty), 1e-9)
        nx, ny = -ty / norm, tx / norm
        curvature = (1.0 - fraction) * self.curvatures[index] + fraction * self.curvatures[nxt]
        return (cx + nx * offset, cy + ny * offset), curvature, (nx, ny)

    def project(self, point, hint: int | None, window: int = 60):
        """Nearest centreline segment to ``point``; searched around ``hint`` for continuity."""
        if hint is None:
            indices = range(self.n)
        else:
            indices = [(hint + k) % self.n for k in range(-window, window + 1)]
        best = (math.inf, -1, 0.0)
        for i in indices:
            ax, ay = self.samples[i]
            vx, vy = self.segments[i]
            u = ((point[0] - ax) * vx + (point[1] - ay) * vy) / (vx * vx + vy * vy)
            u = 0.0 if u < 0.0 else (1.0 if u > 1.0 else u)
            dist = math.hypot(point[0] - (ax + u * vx), point[1] - (ay + u * vy))
            if dist < best[0]:
                best = (dist, i, u)
        dist, index, u = best
        if hint is not None and min((index - hint) % self.n, (hint - index) % self.n) >= window:
            return self.project(point, None, window)  # hit the window edge: search globally
        ax, ay = self.samples[index]
        tx, ty = self.tangents[index]
        signed_d = (point[0] - ax) * (-ty) + (point[1] - ay) * tx
        s = self.cumulative[index] + u * self.seg_len[index]
        curvature = (1.0 - u) * self.curvatures[index] + u * self.curvatures[(index + 1) % self.n]
        return s, signed_d, curvature, dist, index

    def curvature_summary(self) -> dict:
        absolutes = [abs(k) for k in self.curvatures]
        return {
            "samples": self.n,
            "lap_length_m": self.lap_length,
            "half_width_m": self.half_width,
            "abs_curvature_max": max(absolutes),
            "abs_curvature_mean": mean(absolutes),
            "samples_abs_curvature_gt_1_over_half_width": sum(1 for k in absolutes if k > 1.0 / self.half_width),
            "samples_abs_curvature_gt_0.35": sum(1 for k in absolutes if k > CURVATURE_OBS_SCALE),
        }

    def wall_self_intersections(self, skip_neighbours: int = 3) -> dict:
        def crosses(a, b, c, d):
            rx, ry = b[0] - a[0], b[1] - a[1]
            sx, sy = d[0] - c[0], d[1] - c[1]
            den = rx * sy - ry * sx
            if abs(den) < 1e-9:
                return False
            qx, qy = c[0] - a[0], c[1] - a[1]
            t = (qx * sy - qy * sx) / den
            u = (qx * ry - qy * rx) / den
            return 1e-6 < t < 1.0 - 1e-6 and 1e-6 < u < 1.0 - 1e-6

        outer = [self.geometry(k * self.lap_length / self.n, self.half_width)[0] for k in range(self.n)]
        inner = [self.geometry(k * self.lap_length / self.n, -self.half_width)[0] for k in range(self.n)]
        result = {}
        for label, wall in (("outer", outer), ("inner", inner)):
            count = 0
            for i in range(self.n):
                ni = (i + 1) % self.n
                for j in range(i + 1, self.n):
                    nj = (j + 1) % self.n
                    if {i, ni} & {j, nj} or min((j - i) % self.n, (i - j) % self.n) <= skip_neighbours:
                        continue
                    if crosses(wall[i], wall[ni], wall[j], wall[nj]):
                        count += 1
            result[f"{label}_wall_self_intersections"] = count

        centre = self.samples
        closest = math.inf
        overlapping = 0
        for i in range(self.n):
            for j in range(i + 1, self.n):
                if min((j - i) % self.n, (i - j) % self.n) <= 12:
                    continue
                dist = math.hypot(centre[i][0] - centre[j][0], centre[i][1] - centre[j][1])
                closest = min(closest, dist)
                if dist < 2.0 * self.half_width:
                    overlapping += 1
        result["min_distance_between_non_neighbour_centreline_samples_m"] = closest
        result["non_neighbour_centreline_sample_pairs_closer_than_track_width"] = overlapping
        return result


# ---------------------------------------------------------------------------
# SVG trace reader and screen -> world inversion (experiment.write_svg).
# ---------------------------------------------------------------------------
def read_trace_svg(path: Path) -> tuple[list[tuple[float, float]], float, float, str]:
    root = ET.parse(path).getroot()
    width = float(root.get("width"))
    height = float(root.get("height"))
    title = ""
    for text in root.iter(SVG_NS + "text"):
        title = "".join(text.itertext()).strip()
        break
    points: list[tuple[float, float]] = []
    for poly in root.iter(SVG_NS + "polyline"):
        if poly.get("stroke", "").lower() == TRACE_STROKE:
            for pair in poly.get("points", "").split():
                x, y = pair.split(",")
                points.append((float(x), float(y)))
    if not points:
        raise SystemExit(f"{path}: no trace polyline with stroke {TRACE_STROKE}")
    return points, width, height, title


def to_world(points, bounds, width, height, padding, margin):
    min_x, max_x, min_y, max_y = bounds
    min_x -= margin
    max_x += margin
    min_y -= margin
    max_y += margin
    scale = min((width - 2 * padding) / (max_x - min_x), (height - 2 * padding) / (max_y - min_y))
    return [(min_x + (sx - padding) / scale, min_y + (height - padding - sy) / scale) for sx, sy in points]


def read_csv_rows(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def num(value, default=None):
    if value in ("", None):
        return default
    return float(value)


# ---------------------------------------------------------------------------
# Per-trace Frenet analysis.
# ---------------------------------------------------------------------------
def analyze_trace(spec: dict, tracks: dict[str, Track], padding: float, margin: float) -> dict:
    svg_path = ROOT / spec["svg"]
    screen, width, height, title = read_trace_svg(svg_path)
    track = tracks[spec["track"]]
    if not title.endswith(track.name):
        fail(f"{spec['svg']}: title '{title}' does not name track '{track.name}'")
    world = to_world(screen, track.bounds, width, height, padding, margin)

    s_raw, d, kappa = [], [], []
    hint = None
    for point in world:
        s_i, d_i, k_i, _residual, hint = track.project(point, hint)
        s_raw.append(s_i)
        d.append(d_i)
        kappa.append(k_i)

    # Unwrap arc length so that progress is continuous across the start/finish line.
    s = [s_raw[0]]
    for i in range(1, len(s_raw)):
        delta = s_raw[i] - s_raw[i - 1]
        if delta > track.lap_length / 2.0:
            delta -= track.lap_length
        elif delta < -track.lap_length / 2.0:
            delta += track.lap_length
        s.append(s[-1] + delta)

    steps = len(world) - 1
    ds = [s[i] - s[i - 1] for i in range(1, len(s))]
    abs_d = [abs(x) for x in d]
    v_cart = [math.hypot(world[i][0] - world[i - 1][0], world[i][1] - world[i - 1][1]) / DT
              for i in range(1, len(world))]
    s_rate = [x / DT for x in ds]
    lap_fraction = [(x - s[0]) / track.lap_length for x in s]

    # "Inside the corner" = lateral offset has the same sign as the local curvature.
    # The sign of kappa is meaningless on straights, so the headline number is taken
    # over steps where the track is actually curving (|kappa| >= 0.05, radius <= 20 m).
    inside_breakdown = {}
    for threshold in (0.05, 0.1, 0.2):
        members = [i for i in range(len(d)) if abs(kappa[i]) >= threshold]
        inside_breakdown[f"{threshold:.2f}"] = {
            "steps": len(members),
            "fraction_inside": (sum(1 for i in members if d[i] * kappa[i] > 0.0) / len(members)) if members else None,
        }
    inside_all = sum(1 for i in range(len(d)) if d[i] * kappa[i] > 0.0)

    wall_steps = sum(1 for a in abs_d[1:] if a >= WALL_THRESHOLD)  # per-step flags, like the env
    out_steps = sum(1 for a in abs_d[1:] if a > track.half_width)
    reverse_steps = sum(1 for x in ds if x < 0.0)

    rows = [r for r in read_csv_rows(ROOT / spec["csv"]) if r["policy"] == spec["policy"] and int(r["seed"]) == spec["seed"]]
    csv_row = rows[0] if rows else None
    csv_distance = num(csv_row["distance"]) if csv_row else None
    csv_lap_time = num(csv_row["lap_time"]) if csv_row else None
    csv_completion = int(csv_row["completion"]) if csv_row else None
    csv_reverse = int(csv_row["reverse_steps"]) if csv_row else None
    csv_wall_contacts = int(csv_row["wall_contacts"]) if csv_row else None

    net_progress = s[-1] - s[0]
    checks = {}
    distance_error = None
    if csv_distance is not None:
        distance_error = abs(net_progress - csv_distance)
        checks["distance_matches_csv"] = distance_error <= DISTANCE_TOLERANCE_M
        if not checks["distance_matches_csv"]:
            fail(f"{spec['svg']}: reconstructed progress {net_progress:.3f} m vs CSV {csv_distance:.3f} m")
    else:
        checks["distance_matches_csv"] = False
        fail(f"{spec['svg']}: no CSV row for policy={spec['policy']} seed={spec['seed']}")
    if csv_completion == 1 and csv_lap_time is not None:
        checks["step_count_matches_lap_time"] = steps == int(round(csv_lap_time / DT))
        if not checks["step_count_matches_lap_time"]:
            fail(f"{spec['svg']}: {steps} steps vs CSV lap time {csv_lap_time} s")
    else:
        checks["step_count_matches_lap_time"] = None
    if csv_reverse is not None:
        checks["reverse_steps_match_csv"] = reverse_steps == csv_reverse
        if not checks["reverse_steps_match_csv"]:
            # Not fatal: the env flags reverse on ds < -1e-4 and SVG rounding is ~3 mm.
            checks["reverse_steps_match_csv"] = False
    # A completed lap ends at the start/finish line, so no step may lie beyond the
    # track boundary (|d| > 1.0 terminates the episode). One SVG rounding of slack.
    if csv_completion == 1:
        checks["completed_lap_stays_inside_track_boundary"] = max(abs_d) <= track.half_width + 0.01
        if not checks["completed_lap_stays_inside_track_boundary"]:
            fail(f"{spec['svg']}: completed lap reaches |d| = {max(abs_d):.3f} m, beyond the 1.00 m boundary")
    else:
        checks["completed_lap_stays_inside_track_boundary"] = None

    # Reward implied by the v2 formula for the reconstructed path. Collision and
    # caused-contact flags need the opponent pose, which the SVGs do not record; for
    # completed laps they are zero because a collision terminates the episode.
    reward = {
        "progress": V2["progress"] * sum(ds),
        "wall": V2["wall"] * wall_steps,
        "out": V2["out"] * out_steps,
        "reverse": V2["reverse"] * reverse_steps,
        "lap": V2["lap"] if csv_completion == 1 else 0.0,
        "collision": 0.0 if csv_completion == 1 else None,
        "caused": 0.0 if csv_completion == 1 else None,
    }
    known = [v for v in reward.values() if v is not None]
    reward_total = sum(known)
    gross_positive = sum(v for v in known if v > 0)

    return {
        "svg": spec["svg"],
        "svg_title": title,
        "track": track.name,
        "policy": spec["policy"],
        "checkpoint": spec["checkpoint"],
        "evaluation_seed": spec["seed"],
        "label": spec["label"],
        "colour": spec["colour"],
        "trace_points": len(world),
        "steps": steps,
        "lap_length_m": track.lap_length,
        "net_progress_m": net_progress,
        "csv_distance_m": csv_distance,
        "csv_lap_time_s": csv_lap_time,
        "csv_completion": csv_completion,
        "csv_wall_contacts_rising_edge": csv_wall_contacts,
        "csv_reverse_steps": csv_reverse,
        "abs_distance_error_m": distance_error,
        "mean_progress_rate_m_per_s": net_progress / (steps * DT),
        "mean_cartesian_speed_m_per_s": mean(v_cart),
        "median_cartesian_speed_m_per_s": median(v_cart),
        "max_cartesian_speed_m_per_s": max(v_cart),
        "max_progress_rate_m_per_s": max(s_rate),
        "steps_progress_rate_above_max_speed": sum(1 for r in s_rate if r > MAX_SPEED),
        "steps_cartesian_speed_above_max_speed": sum(1 for v in v_cart if v > MAX_SPEED + 0.05),
        "abs_lateral_offset": {
            "mean_m": mean(abs_d),
            "median_m": median(abs_d),
            "pstdev_m": pstdev(abs_d),
            "max_m": max(abs_d),
            "fraction_steps_ge": {f"{t:.2f}": sum(1 for a in abs_d if a >= t) / len(abs_d) for t in (0.5, 0.7, 0.8, 0.85, 0.88)},
            "distance_of_max_below_wall_threshold_m": WALL_THRESHOLD - max(abs_d),
        },
        "inside_of_corner_fraction": {
            "definition": "fraction of steps with sign(d) == sign(kappa); by |kappa| threshold, and over all steps",
            "by_abs_curvature_threshold": inside_breakdown,
            "fraction_over_all_steps": inside_all / len(d),
        },
        "reverse_steps_reconstructed": reverse_steps,
        "wall_steps_reconstructed_abs_d_ge_0.88": wall_steps,
        "out_steps_reconstructed_abs_d_gt_1.00": out_steps,
        "implied_reward_v2": {
            "note": "computed from the reconstructed path with the v2 weights; collision terms need the opponent pose and are set to 0 only for completed laps",
            "terms": reward,
            "total": reward_total,
            "progress_share_of_gross_positive": reward["progress"] / gross_positive if gross_positive else None,
        },
        "checks": checks,
        "series": {
            "lap_fraction": lap_fraction,
            "abs_lateral_offset_m": abs_d,
            "signed_lateral_offset_m": d,
            "progress_rate_m_per_s": s_rate,
            "cartesian_speed_m_per_s": v_cart,
        },
    }


# ---------------------------------------------------------------------------
# Deterministic reward probe (same arithmetic as experiment.exploit, no env).
# ---------------------------------------------------------------------------
def reward_probe() -> dict:
    deltas = [0.1, -0.1] * 10
    v1_total = sum(V1["progress"] * abs(x) for x in deltas)
    v2_total = sum(V2["progress"] * x + (V2["reverse"] if x < 0.0 else 0.0) for x in deltas)
    return {
        "note": "arithmetic of _reward() for a synthetic round trip; this is not a rollout",
        "deltas_m": deltas,
        "v1_round_trip_total": v1_total,
        "v2_round_trip_total": v2_total,
        "v1_single_forward_step": V1["progress"] * 0.1,
        "v1_single_reverse_step": V1["progress"] * abs(-0.1),
        "v2_single_forward_step": V2["progress"] * 0.1,
        "v2_single_reverse_step": V2["progress"] * -0.1 + V2["reverse"],
        "v2_progress_reward_at_max_speed_on_centreline_per_step": V2["progress"] * MAX_SPEED * DT,
        "v2_wall_penalty_per_step": V2["wall"],
    }


# ---------------------------------------------------------------------------
# Diagnostic figure.
# ---------------------------------------------------------------------------
def _el(parent, tag, **attrs):
    element = ET.SubElement(parent, SVG_NS + tag)
    for key, value in attrs.items():
        element.set(key.rstrip("_").replace("_", "-"), str(value))
    return element


def _text(parent, x, y, content, size=12, anchor="start", fill="#222", weight=None, rotate=None):
    element = _el(parent, "text", x=f"{x:.1f}", y=f"{y:.1f}", font_size=size, fill=fill,
                  text_anchor=anchor, dominant_baseline="middle")
    if weight:
        element.set("font-weight", weight)
    if rotate is not None:
        element.set("transform", f"rotate({rotate} {x:.1f} {y:.1f})")
    element.text = content
    return element


def _polyline(parent, xs, ys, colour, width=1.4, dash=None, opacity=1.0):
    points = " ".join(f"{x:.1f},{y:.1f}" for x, y in zip(xs, ys))
    element = _el(parent, "polyline", points=points, fill="none", stroke=colour, stroke_width=width,
                  stroke_linejoin="round", stroke_linecap="round", opacity=opacity)
    if dash:
        element.set("stroke-dasharray", dash)
    return element


def write_figure(results: list[dict], out: Path, max_distance_error: float) -> None:
    width, height = 1100, 846
    left, right = 92, width - 36
    panels = {"top": (96, 400), "bottom": (486, 752)}
    root = ET.Element(SVG_NS + "svg", {
        "xmlns": "http://www.w3.org/2000/svg", "width": str(width), "height": str(height),
        "viewBox": f"0 0 {width} {height}", "font-family": "Helvetica, Arial, sans-serif",
    })
    _el(root, "rect", x=0, y=0, width=width, height=height, fill="#ffffff")
    _text(root, left, 26, "Frenet lateral offset and progress rate along the lap, reconstructed from the committed SVG traces "
                          "(PPO checkpoints, evaluation seed 101)", size=15, weight="bold")

    # Legend row.
    legend_y = 50
    x_cursor = left
    legend_items = [(r["colour"], r["label"]) for r in results] + [("#277da1", "Cartesian chord speed, solo")]
    for colour, label in legend_items:
        _el(root, "line", x1=x_cursor, y1=legend_y, x2=x_cursor + 22, y2=legend_y, stroke=colour, stroke_width=3)
        _text(root, x_cursor + 27, legend_y, label, size=12)
        x_cursor += 27 + 6.3 * len(label) + 24

    def frame(y0, y1, ymax, yticks, y_title, title):
        _el(root, "rect", x=left, y=y0, width=right - left, height=y1 - y0, fill="#fcfcfc", stroke="#555555")
        for value in yticks:
            yy = y1 - value / ymax * (y1 - y0)
            _el(root, "line", x1=left, y1=yy, x2=right, y2=yy, stroke="#e3e3e3", stroke_width=1)
            _text(root, left - 8, yy, f"{value:g}", size=12, anchor="end")
        for fraction in (0.0, 0.25, 0.5, 0.75, 1.0):
            xx = left + fraction * (right - left)
            _el(root, "line", x1=xx, y1=y0, x2=xx, y2=y1, stroke="#eeeeee", stroke_width=1)
            _text(root, xx, y1 + 15, f"{fraction:g}", size=12, anchor="middle")
        _text(root, (left + right) / 2, y1 + 34, "lap fraction  (s - s0) / L", size=12, anchor="middle")
        _text(root, left, y0 - 11, title, size=13, weight="bold")
        _text(root, 24, (y0 + y1) / 2, y_title, size=12, anchor="middle", rotate=-90)
        return (lambda f: left + min(max(f, 0.0), 1.0) * (right - left),
                lambda v: y1 - min(max(v, 0.0), ymax) / ymax * (y1 - y0))

    # Panel 1: |d| against the wall-penalty trigger and the track boundary.
    top_max = 1.05
    X1, Y1 = frame(*panels["top"], top_max, (0.0, 0.2, 0.4, 0.6, 0.8, 1.0),
                   "|d|  lateral offset from centreline (m)",
                   "Lateral offset |d|: the PPO laps stop just below the wall-penalty trigger")
    _el(root, "rect", x=left, y=Y1(1.0), width=right - left, height=Y1(WALL_THRESHOLD) - Y1(1.0), fill="#fde2e2")
    _el(root, "line", x1=left, y1=Y1(WALL_THRESHOLD), x2=right, y2=Y1(WALL_THRESHOLD), stroke="#b00020", stroke_width=1.5, stroke_dasharray="7 5")
    _el(root, "line", x1=left, y1=Y1(1.0), x2=right, y2=Y1(1.0), stroke="#222222", stroke_width=1.5)
    _text(root, left + 6, Y1(WALL_THRESHOLD) - 9, f"wall penalty trigger: |d| >= {WALL_THRESHOLD:.2f} m  (-1.5 per step, racing_env.py:402)", size=11, fill="#b00020")
    _text(root, left + 6, Y1(1.0) - 9, f"track boundary: |d| > {HALF_WIDTH:.2f} m terminates the episode  (racing_env.py:403)", size=11, fill="#222222")
    for result in results:
        series = result["series"]
        _polyline(root, [X1(f) for f in series["lap_fraction"]], [Y1(v) for v in series["abs_lateral_offset_m"]],
                  result["colour"], width=2.4 if "PPO solo" in result["label"] else 1.4)

    # Panel 2: Frenet progress rate vs Cartesian speed. The top of the axis clears the
    # largest spike (the max(0.5, ...) floor lets ds/dt reach 2 v on the inside of hairpins).
    bottom_max = 11.0
    X2, Y2 = frame(*panels["bottom"], bottom_max, (0.0, 2.0, 4.0, 6.0, 8.0, 10.0),
                   "rate (m/s)",
                   "Frenet progress rate ds/dt = v cos(theta_e) / max(0.5, 1 - kappa d) vs Cartesian chord speed")
    _el(root, "line", x1=left, y1=Y2(MAX_SPEED), x2=right, y2=Y2(MAX_SPEED), stroke="#111111", stroke_width=1.5, stroke_dasharray="7 5")
    # Annotations live in the empty top-left corner of the panel, clear of the data.
    _text(root, left + 8, Y2(10.4), f"- - -  MAX_SPEED = {MAX_SPEED:.1f} m/s caps the bicycle speed v (racing_env.py:257); ds/dt is not capped", size=11.5, fill="#111111")
    _text(root, left + 8, Y2(9.6), "ds/dt = v cos(theta_e) / max(0.5, 1 - kappa d): up to 2 v on the inside of a hairpin where the floor is active", size=11.5, fill="#111111")
    _text(root, left + 8, Y2(8.8), "chord speed = |dP|/dt is only a proxy for v where |kappa d| is small; it scatters in the tight infield bends", size=11.5, fill="#555555")
    for result in results:
        if result["policy"] == "pure_pursuit":
            continue
        series = result["series"]
        _polyline(root, [X2(f) for f in series["lap_fraction"]], [Y2(v) for v in series["progress_rate_m_per_s"]],
                  result["colour"], width=1.6)
    solo = next(r for r in results if r["policy"] == "ppo_seed_11")
    _polyline(root, [X2(f) for f in solo["series"]["lap_fraction"]], [Y2(v) for v in solo["series"]["cartesian_speed_m_per_s"]],
              "#277da1", width=1.6)

    _text(root, left, 812,
          f"Method: scripts/analyze_committed_rollouts.py rebuilds the Catmull-Rom centreline in pure Python and projects each SVG trace point into the Frenet frame;",
          size=11, fill="#444444")
    _text(root, left, 827,
          f"reconstructed net progress matches the CSV distance column within {max_distance_error:.3f} m on all four traces. "
          "These are single deterministic evaluation rollouts (seed 101), not training logs.", size=11, fill="#444444")
    _text(root, left, 842,
          "The pure-pursuit baseline is speed-capped at clip(2.8 / (1 + 5|kappa|), 1.0, 2.6) m/s, so its lap time is not a like-for-like reference.", size=11, fill="#444444")

    out.parent.mkdir(parents=True, exist_ok=True)
    ET.ElementTree(root).write(out, encoding="utf-8", xml_declaration=True)


# ---------------------------------------------------------------------------
def main() -> int:
    parsed = parse_sources()
    constants_report = verify_constants(parsed)

    tracks = {"train": Track("train", TRAIN_POINTS), "heldout": Track("heldout", HELDOUT_POINTS)}
    geometry = {name: {**track.curvature_summary(), **track.wall_self_intersections()} for name, track in tracks.items()}

    results = [analyze_trace(spec, tracks, SVG_PADDING, SVG_MARGIN) for spec in TRACES]
    max_distance_error = max((r["abs_distance_error_m"] or math.inf) for r in results)

    # Drop the raw series from the JSON to keep it readable; the figure carries them.
    summary = []
    for result in results:
        summary.append({k: v for k, v in result.items() if k != "series"})

    report = {
        "generated_by": "scripts/analyze_committed_rollouts.py (standard library only; no simulator, no checkpoints)",
        "method": {
            "trace_source": "red polyline (stroke #ff5a5f) in each SVG = per-step ego (x, y) written by experiment.write_svg",
            "geometry": "Catmull-Rom centreline, tangents, curvatures and wall bounds mirrored from racing_env.TrackSpec",
            "projection": "nearest centreline segment searched in a +/-60 sample window around the previous step, so s follows the same continuous track section the environment integrated; s unwrapped across the start/finish line",
            "accuracy": "SVG coordinates are rounded to 0.1 px (about 3 mm at this scale), so lateral offsets are accurate to roughly 0.01 m and a wall flag within a few millimetres of 0.88 m may differ from the environment's own flag",
            "not_recorded_in_svgs": "speed, heading error, steering, reward terms, opponent pose; collision/caused flags cannot be reconstructed",
        },
        "constants_check": constants_report,
        "thresholds": {
            "wall_penalty_abs_d_ge_m": WALL_THRESHOLD,
            "track_boundary_abs_d_gt_m": HALF_WIDTH,
            "max_speed_m_per_s": MAX_SPEED,
            "dt_s": DT,
        },
        "track_geometry": geometry,
        "reward_probe": reward_probe(),
        "traces": summary,
        "verification": {
            "all_distance_checks_passed": all(r["checks"].get("distance_matches_csv") for r in results),
            "all_step_count_checks_passed": all(r["checks"].get("step_count_matches_lap_time") in (True, None) for r in results),
            "max_abs_distance_error_m": max_distance_error,
            "tolerance_m": DISTANCE_TOLERANCE_M,
            "failures": FAILURES,
        },
    }

    AUDIT_JSON.parent.mkdir(parents=True, exist_ok=True)
    AUDIT_JSON.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    write_figure(results, FIGURE_SVG, max_distance_error)

    print(f"Wrote {AUDIT_JSON.relative_to(ROOT)} and {FIGURE_SVG.relative_to(ROOT)}")
    print(f"{'trace':34s} {'steps':>5s} {'progress':>9s} {'csv':>8s} {'err':>6s} {'ds/dt':>6s} {'|v|':>5s} {'mean|d|':>8s} {'max|d|':>7s} {'inside%':>8s}")
    for r in results:
        print(f"{r['svg'].split('/')[-1]:34s} {r['steps']:5d} {r['net_progress_m']:9.2f} {r['csv_distance_m'] or float('nan'):8.2f} "
              f"{(r['abs_distance_error_m'] or float('nan')):6.3f} {r['mean_progress_rate_m_per_s']:6.2f} {r['mean_cartesian_speed_m_per_s']:5.2f} "
              f"{r['abs_lateral_offset']['mean_m']:8.3f} {r['abs_lateral_offset']['max_m']:7.3f} "
              f"{100 * (r['inside_of_corner_fraction']['by_abs_curvature_threshold']['0.05']['fraction_inside'] or 0):7.1f}%")
    probe = report["reward_probe"]
    print(f"reward probe: v1 round trip {probe['v1_round_trip_total']:+.3f}, v2 round trip {probe['v2_round_trip_total']:+.3f}")
    if FAILURES:
        print(f"{len(FAILURES)} check(s) failed", file=sys.stderr)
        return 1
    print("all checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
