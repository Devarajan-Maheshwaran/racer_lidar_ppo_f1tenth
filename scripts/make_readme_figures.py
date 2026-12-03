#!/usr/bin/env python3
"""Generate the README's data-derived figures with the standard library only.

    python3 scripts/make_readme_figures.py

Outputs (deterministic; no simulator, no checkpoints, nothing from the network):
    docs/assets/circuit_map.svg   labelled map of the training circuit: asphalt band, both walls,
                                  red/white curbs where |kappa| >= CURB_KAPPA, the 41 spline control
                                  points, start/finish, the decorative pit lane and the named sections
                                  with their measured lengths and minimum radii
    docs/assets/lap_replay.svg    animated overlay of the two committed seed-101 traces (solo PPO and
                                  the scripted baseline). Each dot follows its own trace with one
                                  SMIL keyframe per 0.1 s step, so it slows in the corners exactly as
                                  the car did; playback is REPLAY_SPEED times faster than real time.

Geometry, colours and the SVG transform are taken from analyze_committed_rollouts.py, which mirrors
racing_env.TrackSpec, so these figures cannot drift from the audit; the traces are read from the
committed SVGs with the same parser. The hand-drawn architecture and Frenet diagrams in docs/assets
are static illustrations and are not produced here.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path
from xml.sax.saxutils import escape

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import analyze_committed_rollouts as audit  # noqa: E402

OUT = ROOT / "docs" / "assets"
WIDTH, HEIGHT, PADDING, MARGIN = audit.SVG_WIDTH, audit.SVG_HEIGHT, audit.SVG_PADDING, audit.SVG_MARGIN
BG, ASPHALT, WALL, CURB_A, CURB_B = "#0b3d25", "#3f464d", "#d8dee9", "#d62828", "#f7f7f2"
PPO_RED, BASE_YELLOW, INK, INK_DIM, ACCENT = "#ff5a5f", "#f4d35e", "#f7f7f2", "#b8c4c9", "#8ecae6"
CURB_KAPPA = 0.07      # preview.svg draws its curbs roughly from this curvature upwards
REPLAY_SPEED = 4       # the animation plays four times faster than the real laps
DT = 0.1               # racing_env.DT, seconds per step
MAIN_STRAIGHT = ((-7.5, -6.0), (7.5, -6.0))  # mirrors racing_env.TRACKS["train"].main_straight (15.0 m)
FONT = "Segoe UI, Helvetica, Arial, sans-serif"


def fmt(v: float, nd: int = 1) -> str:
    return f"{v:.{nd}f}"


class Canvas:
    """Screen-space drawing with the exact inverse of audit.to_world."""

    def __init__(self, track: audit.Track):
        min_x, max_x, min_y, max_y = track.bounds
        self.min_x, self.min_y = min_x - MARGIN, min_y - MARGIN
        self.scale = min((WIDTH - 2 * PADDING) / (max_x - min_x + 2 * MARGIN), (HEIGHT - 2 * PADDING) / (max_y - min_y + 2 * MARGIN))
        self.parts: list[str] = []

    def sx(self, wx: float) -> float:
        return PADDING + (wx - self.min_x) * self.scale

    def sy(self, wy: float) -> float:
        return HEIGHT - PADDING - (wy - self.min_y) * self.scale

    def pt(self, p) -> str:
        return f"{self.sx(p[0]):.1f},{self.sy(p[1]):.1f}"

    def add(self, s: str) -> None:
        self.parts.append(s)

    def polyline(self, pts, stroke, width, dash=None, opacity=None) -> None:
        extra = f' stroke-dasharray="{dash}"' if dash else ""
        extra += f' opacity="{opacity}"' if opacity else ""
        self.add(f'<polyline points="{" ".join(self.pt(p) for p in pts)}" fill="none" stroke="{stroke}" stroke-width="{width}"{extra}/>')

    def polyline_screen(self, pts, stroke, width, opacity=None) -> None:
        """pts are already pixel coordinates of this canvas (e.g. read from a committed SVG)."""
        extra = f' opacity="{opacity}"' if opacity else ""
        self.add(f'<polyline points="{" ".join(f"{x:.1f},{y:.1f}" for x, y in pts)}" fill="none" stroke="{stroke}" stroke-width="{width}"{extra}/>')

    def line(self, a, b, stroke, width, dash=None) -> None:
        extra = f' stroke-dasharray="{dash}"' if dash else ""
        self.add(f'<line x1="{a[0]:.1f}" y1="{a[1]:.1f}" x2="{b[0]:.1f}" y2="{b[1]:.1f}" stroke="{stroke}" stroke-width="{width}"{extra}/>')

    def circle(self, c, r, fill, stroke=None, width=None) -> None:
        extra = f' stroke="{stroke}" stroke-width="{width}"' if stroke else ""
        self.add(f'<circle cx="{c[0]:.1f}" cy="{c[1]:.1f}" r="{r}" fill="{fill}"{extra}/>')

    def text(self, c, content, size=13, anchor="start", fill=INK, weight=None, italic=False) -> None:
        style = f' font-family="{FONT}" font-size="{size}" fill="{fill}"'
        if weight:
            style += f' font-weight="{weight}"'
        if italic:
            style += ' font-style="italic"'
        self.add(f'<text x="{c[0]:.1f}" y="{c[1]:.1f}" text-anchor="{anchor}"{style}>{escape(content)}</text>')

    def svg(self, title: str, defs: str = "", extra_ns: str = "") -> str:
        return (
            f'<svg xmlns="http://www.w3.org/2000/svg"{extra_ns} width="{WIDTH}" height="{HEIGHT}" viewBox="0 0 {WIDTH} {HEIGHT}">\n'
            f"<title>{escape(title)}</title>\n" + (f"<defs>{defs}</defs>\n" if defs else "") +
            f'<rect width="100%" height="100%" fill="{BG}"/>\n' + "\n".join(self.parts) + "\n</svg>\n"
        )


def left_normals(track: audit.Track):
    """racing_env.TrackSpec.geometry: normal = (-tangent_y, tangent_x), i.e. the left-hand normal."""
    out = []
    for tx, ty in track.tangents:
        n = math.hypot(tx, ty) or 1.0
        out.append((-ty / n, tx / n))
    return out


def offset_points(track: audit.Track, offset: float, normals):
    return [(p[0] + n[0] * offset, p[1] + n[1] * offset) for p, n in zip(track.samples, normals)]


def draw_track(cv: Canvas, track: audit.Track, *, curbs=True, control_points=False, pit_lane=False) -> None:
    n = track.n
    normals = left_normals(track)
    cv.polyline(track.samples + [track.samples[0]], ASPHALT, 2.0 * track.half_width * cv.scale)
    for off in (track.half_width, -track.half_width):
        pts = offset_points(track, off, normals)
        cv.polyline(pts + [pts[0]], WALL, 2.0)
        if curbs:
            for i in range(n):
                if abs(track.curvatures[i]) >= CURB_KAPPA:
                    a, b = pts[i], pts[(i + 1) % n]
                    cv.line((cv.sx(a[0]), cv.sy(a[1])), (cv.sx(b[0]), cv.sy(b[1])), CURB_A if i % 2 == 0 else CURB_B, 6)
    if control_points:
        for p in audit.TRAIN_POINTS:
            cv.circle((cv.sx(p[0]), cv.sy(p[1])), 4.5, BG, ACCENT, 2.0)
    # start/finish across the track at s = 0 (white dashed, as in the committed trajectory SVGs)
    p0, n0 = track.samples[0], normals[0]
    a = (p0[0] + n0[0] * track.half_width, p0[1] + n0[1] * track.half_width)
    b = (p0[0] - n0[0] * track.half_width, p0[1] - n0[1] * track.half_width)
    cv.line((cv.sx(a[0]), cv.sy(a[1])), (cv.sx(b[0]), cv.sy(b[1])), INK, 5, "6 5")
    if pit_lane:  # decoration only (as in preview.svg): a U 0.45 m outside the outer wall along the main straight
        (x0, y0), (x1, _) = MAIN_STRAIGHT
        y_out = y0 - track.half_width - 0.45
        cv.polyline([(x0 + 2.4, y0), (x0 + 2.4, y_out), (x1 - 2.4, y_out), (x1 - 2.4, y0)], BASE_YELLOW, 3, "10 7")


def segments(track: audit.Track, kappa_min: float = 0.05, merge_samples: int = 12):
    """Group samples into straights and turns by signed curvature, merging runs shorter than ~1.9 m."""
    n = track.n
    lab = [0 if abs(k) < kappa_min else (1 if k > 0 else -1) for k in track.curvatures]
    runs, i = [], 0
    while i < n:
        j = i
        while j + 1 < n and lab[j + 1] == lab[i]:
            j += 1
        runs.append([lab[i], i, j])
        i = j + 1
    if len(runs) > 1 and runs[0][0] == runs[-1][0]:
        runs[0][1] = runs[-1][1] - n
        runs.pop()
    changed = True
    while changed and len(runs) > 3:
        changed = False
        for a in range(len(runs)):
            b = (a + 1) % len(runs)
            if (runs[b][2] - runs[b][1]) % n + 1 <= merge_samples:
                runs[a][2] = runs[b][2]
                runs.pop(b)
                changed = True
                break
    out = []
    for l, i0, i1 in runs:
        idx = [k % n for k in range(i0, i1 + 1)]
        length = sum(track.seg_len[k % n] for k in range(i0, i1))
        kmax = max((track.curvatures[k] for k in idx), key=abs)
        s0 = track.cumulative[i0 % n] + (0 if i0 >= 0 else -track.lap_length)
        out.append(dict(label=l, s0=s0, s1=s0 + length, length=length, kappa=kmax, radius=(1 / abs(kmax) if abs(kmax) > 1e-9 else math.inf)))
    return out


def visual_side(kappa: float) -> str:
    """'left'/'right' as the reader sees it in the figures. The lap runs counter-clockwise in the
    rendered picture and, with normal = (-t_y, t_x) and curvature = cross(v, a)/|v|^3, kappa > 0 is
    a left-hand turn there (verified against the committed traces)."""
    return "left" if kappa > 0 else "right"


def geometry_text(segs, s0, s1, lap) -> str:
    turns = [sg for sg in segs if sg["label"] != 0 and sg["s0"] >= s0 - 0.3 and sg["s1"] <= s1 + 0.3]
    merged: list[dict] = []
    for sg in turns:
        if merged and (sg["kappa"] > 0) == (merged[-1]["kappa"] > 0):
            merged[-1]["length"] += sg["length"]
            merged[-1]["radii"].append(sg["radius"])
        else:
            merged.append(dict(kappa=sg["kappa"], length=sg["length"], radii=[sg["radius"]]))
    if not merged:
        return f"{fmt(s1 - s0, 0)} m straight"
    bits = []
    for mg in merged:
        r_lo, r_hi = min(mg["radii"]), max(mg["radii"])
        r_txt = f"R {fmt(r_lo, 1)}" if abs(r_hi - r_lo) < 0.05 else f"R {fmt(r_lo, 1)}-{fmt(r_hi, 1)}"
        bits.append(f"{visual_side(mg['kappa'])} {fmt(mg['length'], 0)} m ({r_txt} m)")
    return ", then ".join(bits)


def make_circuit_map(track: audit.Track) -> None:
    cv = Canvas(track)
    draw_track(cv, track, curbs=True, control_points=True, pit_lane=True)
    n = track.n
    segs = segments(track)
    # Named sections by driving character (names borrowed from the real circuit); s-ranges from the
    # segmentation and checked against the audit JSON. label_at: optional fixed text position (px).
    sections = [
        ("Main straight", 0.0, 16.2, None),
        ("Turns 1-2 'Elf'", 16.4, 52.0, None),
        ("'Campsa' (infield)", 52.2, 68.8, None),
        ("Stadium complex", 69.1, 90.4, None),
        ("'Curva Renault' sweep", 90.5, 114.1, (PADDING + 8, PADDING + 70)),
    ]
    cx = sum(p[0] for p in track.samples) / n
    cy = sum(p[1] for p in track.samples) / n
    cv.text((PADDING + 6, PADDING + 4), f"Montmeló Mini (training circuit '{track.name}'): 41 control points, {fmt(track.lap_length, 2)} m lap, half-width {fmt(track.half_width, 1)} m, driven counter-clockwise", 15, "start", INK, "bold")
    cv.text((PADDING + 6, PADDING + 24), "sections named after the real Circuit de Barcelona-Catalunya by driving character (mirrored: the real circuit runs clockwise)", 12, "start", INK_DIM, None, True)
    legend = [(ASPHALT, "asphalt, 2.0 m wide"), (WALL, "walls at d = +/-1.0 m"), (CURB_A, f"red/white curbs where |kappa| >= {CURB_KAPPA}"), (ACCENT, "41 spline control points"), (BASE_YELLOW, "pit lane (decoration; the simulator has none)")]
    lx = WIDTH - PADDING - 340
    for k, (col, txt) in enumerate(legend):
        y = 594 + 18 * k  # below the bottom-right bend of the track (clearance checked below)
        cv.line((lx, y - 4), (lx + 22, y - 4), col, 5 if col != ACCENT else 0)
        if col == ACCENT:
            cv.circle((lx + 11, y - 4), 4.5, BG, ACCENT, 2.0)
        cv.text((lx + 30, y), txt, 12, "start", INK_DIM)
    # direction arrow on the straight
    i_arrow = min(range(n), key=lambda i: abs(track.cumulative[i] - 7.0))
    p, t = track.samples[i_arrow], track.tangents[i_arrow]
    a = (cv.sx(p[0] - t[0] * 1.2), cv.sy(p[1] - t[1] * 1.2))
    b = (cv.sx(p[0] + t[0] * 1.2), cv.sy(p[1] + t[1] * 1.2))
    ang = math.atan2(b[1] - a[1], b[0] - a[0])
    cv.line(a, b, BASE_YELLOW, 3)
    cv.add(f'<polygon points="{b[0]:.1f},{b[1]:.1f} {b[0] - 12 * math.cos(ang - 0.45):.1f},{b[1] - 12 * math.sin(ang - 0.45):.1f} {b[0] - 12 * math.cos(ang + 0.45):.1f},{b[1] - 12 * math.sin(ang + 0.45):.1f}" fill="{BASE_YELLOW}"/>')
    cv.text(((a[0] + b[0]) / 2, a[1] - 10), "direction of travel", 11, "middle", BASE_YELLOW, None, True)
    for name, s0, s1, label_at in sections:
        idx = [i for i in range(n) if s0 <= track.cumulative[i] < s1]
        if not idx:
            continue
        i_mid = min(idx, key=lambda i: abs(track.cumulative[i] - (s0 + s1) / 2))
        p = track.samples[i_mid]
        title = f"{name}: s = {fmt(max(s0, 0), 0)}-{fmt(min(s1, track.lap_length), 0)} m"
        geo = geometry_text(segs, s0, s1, track.lap_length)
        text_len = max(len(title), len(geo)) * 6.4
        sp = (cv.sx(p[0]), cv.sy(p[1]))
        if label_at:
            tx, ty, anchor = label_at[0], label_at[1], "start"
            cv.line(sp, (tx, ty + 5), INK_DIM, 1.0, "3 3")
        else:
            vx, vy = p[0] - cx, p[1] - cy
            vn = math.hypot(vx, vy) or 1.0
            ox, oy = vx / vn, vy / vn
            q = (p[0] + ox * 1.9, p[1] + oy * 1.9)
            sq = (cv.sx(q[0]), cv.sy(q[1]))
            cv.line(sp, sq, INK_DIM, 1.0, "3 3")
            anchor = "start" if ox > 0.3 else ("end" if ox < -0.3 else "middle")
            tx = sq[0] + (6 if anchor == "start" else -6 if anchor == "end" else 0)
            if anchor == "start" and tx + text_len > WIDTH - PADDING:
                tx, anchor = sq[0] - 6, "end"
            if anchor == "end" and tx - text_len < PADDING:
                tx, anchor = sq[0] + 6, "start"
            if anchor == "middle":
                tx = min(max(tx, PADDING + text_len / 2), WIDTH - PADDING - text_len / 2)
            ty = sq[1] - 4 if oy > 0.3 else (sq[1] + 14 if oy < -0.3 else sq[1] + 4)
            ty = max(PADDING + 44, min(ty, HEIGHT - PADDING - 22))
        cv.text((tx, ty), title, 12.5, anchor, INK, "bold")
        cv.text((tx, ty + 15), geo, 11.5, anchor, INK_DIM)
    (OUT / "circuit_map.svg").write_text(cv.svg("Montmeló Mini: labelled training circuit"), encoding="utf-8")


def make_lap_replay(track: audit.Track) -> None:
    cv = Canvas(track)
    draw_track(cv, track, curbs=True)
    specs = [("artifacts/solo_trajectory.svg", PPO_RED, "solo PPO, seed 11"), ("artifacts/preview.svg", BASE_YELLOW, "scripted baseline")]
    paths = []
    for rel, col, label in specs:
        pts, w, h, _title = audit.read_trace_svg(ROOT / rel)
        if (w, h) != (WIDTH, HEIGHT):
            raise SystemExit(f"{rel}: unexpected canvas {w}x{h}")
        cv.polyline_screen(pts, col, 2.0, 0.55)
        steps = len(pts) - 1                       # one point at reset plus one per 0.1 s step
        cum = [0.0]
        for a, b in zip(pts, pts[1:]):
            cum.append(cum[-1] + math.hypot(b[0] - a[0], b[1] - a[1]))
        key_points = ";".join(f"{c / cum[-1]:.5f}" for c in cum)
        key_times = ";".join(f"{i / steps:.5f}" for i in range(steps + 1))
        # motion path relative to the start position: the circle carries transform=translate(start), and
        # because the supplemental motion transform and the transform attribute are both translations
        # they commute, so animated viewers see the dot on the trace and static renderers see it at the start line
        sx, sy = pts[0]
        d = "M 0 0 " + " ".join(f"L {x - sx:.1f} {y - sy:.1f}" for x, y in pts[1:])
        paths.append((label, col, d, steps, key_points, key_times, sx, sy))
    defs = ""
    cv.text((PADDING + 6, PADDING + 4), f"Lap replay, evaluation seed 101, {REPLAY_SPEED}x speed: one keyframe per 0.1 s step, so each dot slows in the corners as its car did", 15, "start", INK, "bold")
    for k, (label, col, _, steps, _, _, _, _) in enumerate(paths):
        y = PADDING + 28 + 19 * k
        cv.circle((PADDING + 14, y - 4), 6, col)
        cv.text((PADDING + 28, y), f"{label}: {steps} steps = {fmt(steps * DT, 1)} s lap ({fmt(steps * DT / REPLAY_SPEED, 1)} s per loop here)", 12.5, "start", INK)
    for label, col, d, steps, kp, kt, sx, sy in paths:
        cv.add(
            f'<circle r="7" fill="{col}" stroke="{BG}" stroke-width="2" transform="translate({sx:.1f} {sy:.1f})">'
            f'<animateMotion dur="{steps * DT / REPLAY_SPEED:.3f}s" repeatCount="indefinite" calcMode="linear" keyPoints="{kp}" keyTimes="{kt}" path="{d}"/></circle>'
        )
    svg = cv.svg("Montmeló Mini: animated lap replay", defs)
    (OUT / "lap_replay.svg").write_text(svg, encoding="utf-8")


def make_frenet_figure() -> None:
    """To-scale illustration of the Frenet frame for one corner, plus the progress-multiplier chart."""
    W, H = 1180, 548
    S, CX, CY, A1, A2 = 75.0, 330.0, 470.0, 30.0, 150.0      # 75 px per metre; centre of curvature; arc span
    KAPPA, R_C, D_CAR, HALF = 1.0 / 3.0, 3.0, 0.87, 1.0      # centreline radius 3.0 m -> kappa = 0.33 m^-1
    parts: list[str] = []

    def add(x: str) -> None:
        parts.append(x)

    def text(x, y, t, size=11.5, anchor="start", fill=INK, weight=None, italic=False) -> None:
        st = f' font-family="{FONT}" font-size="{size}" fill="{fill}"'
        if weight:
            st += f' font-weight="{weight}"'
        if italic:
            st += ' font-style="italic"'
        add(f'<text x="{x:.1f}" y="{y:.1f}" text-anchor="{anchor}"{st}>{escape(t)}</text>')

    def line(a, b, stroke, width, dash=None) -> None:
        d = f' stroke-dasharray="{dash}"' if dash else ""
        add(f'<line x1="{a[0]:.1f}" y1="{a[1]:.1f}" x2="{b[0]:.1f}" y2="{b[1]:.1f}" stroke="{stroke}" stroke-width="{width}"{d}/>')

    def polarto(r_m: float, deg: float):
        r = r_m * S
        return (CX + r * math.cos(math.radians(deg)), CY - r * math.sin(math.radians(deg)))

    def arc(r_m, stroke, width, dash=None) -> None:
        # screen y = CY - r sin(theta): the picture is the y-up plot; increasing theta runs counter-clockwise,
        # which is SVG sweep-flag 0 (the lap is driven counter-clockwise and kappa > 0 is a left turn)
        r = r_m * S
        p1, p2 = polarto(r_m, A1), polarto(r_m, A2)
        d = f' stroke-dasharray="{dash}"' if dash else ""
        add(f'<path d="M {p1[0]:.1f} {p1[1]:.1f} A {r:.1f} {r:.1f} 0 0 0 {p2[0]:.1f} {p2[1]:.1f}" fill="none" stroke="{stroke}" stroke-width="{width}"{d}/>')

    add('<defs><marker id="arr" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="8" markerHeight="8" orient="auto-start-reverse"><path d="M 0 0 L 10 5 L 0 10 z" fill="#8ecae6"/></marker>'
        '<marker id="arr-y" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="8" markerHeight="8" orient="auto-start-reverse"><path d="M 0 0 L 10 5 L 0 10 z" fill="#f4d35e"/></marker>'
        '<marker id="arr-w" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M 0 0 L 10 5 L 0 10 z" fill="#f7f7f2"/></marker></defs>')
    add(f'<rect width="100%" height="100%" fill="{BG}"/>')
    text(40, 32, "The Frenet frame: why the inside line earns more centreline progress per metre driven", 15, "start", INK, "bold")
    text(40, 52, f"left: one corner drawn to scale (centreline radius {R_C:.1f} m, kappa = {KAPPA:.2f} m^-1, half-width {HALF:.1f} m, car at d = {D_CAR:.2f} m) - right: the progress multiplier 1 / max(0.5, 1 - kappa d) against kappa * d", 11, "start", ACCENT, None, True)
    # asphalt band and the arcs: outer wall, inner wall, centreline, 0.88 m trigger
    arc(R_C, ASPHALT, 2.0 * HALF * S)
    arc(R_C + HALF, WALL, 3)
    arc(R_C - HALF, WALL, 3)
    arc(R_C, INK, 1.6, "8 6")
    arc(R_C - 0.88, PPO_RED, 1.6, "5 5")
    # ego car at the top of the arc, heading error 12 deg toward the inside (rotate 168 deg on screen)
    car = polarto(R_C - D_CAR, 90.0)
    add(f'<rect x="{car[0] - 12.4:.1f}" y="{car[1] - 7.5:.1f}" width="24.75" height="15" rx="3" fill="{BASE_YELLOW}" stroke="{BG}" stroke-width="1.5" transform="rotate(168 {car[0]:.1f} {car[1]:.1f})"/>')
    text(car[0] + 14, car[1] - 8, "ego car, 0.33 m long", 10.5, "start", BASE_YELLOW)
    add(f'<line x1="{car[0] + 30:.1f}" y1="{car[1]:.1f}" x2="{car[0] - 52:.1f}" y2="{car[1]:.1f}" stroke="{INK}" stroke-width="1.6" marker-end="url(#arr-w)"/>')
    text(car[0] - 76, car[1] - 8, "T (travel)", 10.5, "start", INK)
    add(f'<line x1="{car[0]:.1f}" y1="{car[1] + 12:.1f}" x2="{car[0]:.1f}" y2="{car[1] + 60:.1f}" stroke="{ACCENT}" stroke-width="1.6" marker-end="url(#arr)"/>')
    text(car[0] + 8, car[1] + 56, "N (left normal, +d toward the inside)", 10.5, "start", ACCENT)
    hx, hy = car[0] - 62 * math.cos(math.radians(12)), car[1] + 62 * math.sin(math.radians(12))
    add(f'<line x1="{car[0]:.1f}" y1="{car[1]:.1f}" x2="{hx:.1f}" y2="{hy:.1f}" stroke="{BASE_YELLOW}" stroke-width="1.6" marker-end="url(#arr-y)"/>')
    a0 = (car[0] - 40, car[1])
    a1 = (car[0] - 40 * math.cos(math.radians(12)), car[1] + 40 * math.sin(math.radians(12)))
    add(f'<path d="M {a0[0]:.1f} {a0[1]:.1f} A 40 40 0 0 0 {a1[0]:.1f} {a1[1]:.1f}" fill="none" stroke="{BASE_YELLOW}" stroke-width="1.3"/>')
    text(car[0] - 92, car[1] + 36, "theta_e", 11, "start", BASE_YELLOW, None, True)
    cl = polarto(R_C, 90.0)
    add(f'<line x1="{cl[0]:.1f}" y1="{cl[1] + 4:.1f}" x2="{car[0]:.1f}" y2="{car[1] - 10:.1f}" stroke="{INK}" stroke-width="1.3" marker-start="url(#arr-w)" marker-end="url(#arr-w)"/>')
    text(cl[0] + 8, cl[1] + 36, f"d = {D_CAR:.2f} m", 11.5, "start", INK, "bold")
    # arc labels
    text(CX, 150, "outer wall, d = -1.0 m (the outside line is longer)", 11, "middle", WALL)
    text(430, 440, "inside of the corner", 11, "middle", INK_DIM, None, True)
    e_out, e_in, e_tr, e_cl = polarto(R_C + HALF, A1), polarto(R_C - HALF, A1), polarto(R_C - 0.88, A1), polarto(R_C, A2)
    text(e_out[0] + 6, e_out[1] + 4, "outer wall", 10.5, "start", WALL)
    text(e_in[0] + 6, e_in[1] + 4, "inner wall, d = 1.0 m", 10.5, "start", WALL)
    text(e_tr[0] + 6, e_tr[1] - 14, "penalty trigger d = 0.88", 10.5, "start", PPO_RED)
    text(e_cl[0] - 6, e_cl[1] - 6, f"centreline, R = {R_C:.1f} m", 10.5, "end", INK)
    # direction of travel on the centreline at 45 deg (counter-clockwise = up-left on screen there)
    t45 = polarto(R_C, 45.0)
    s45 = math.sin(math.radians(45))
    add(f'<line x1="{t45[0] + 8 * s45:.1f}" y1="{t45[1] + 8 * s45:.1f}" x2="{t45[0] - 8 * s45:.1f}" y2="{t45[1] - 8 * s45:.1f}" stroke="{BASE_YELLOW}" stroke-width="2.2" marker-end="url(#arr-y)"/>')
    text(t45[0] + 10, t45[1] + 22, "travel", 10.5, "start", BASE_YELLOW, None, True)
    add(f'<circle cx="{CX:.1f}" cy="{CY:.1f}" r="3" fill="{INK}"/>')
    text(CX + 8, CY + 4, "centre of curvature", 10.5, "start", INK_DIM)
    # worked numbers for the drawn corner
    rot = math.radians(A2 - A1)
    m = 1.0 / (1.0 - KAPPA * D_CAR)
    lines = ["Over the same rotation angle:",
             f"centreline {R_C:.1f} m x {rot:.2f} rad = {R_C * rot:.2f} m",
             f"car at d = {D_CAR:.2f} m: {R_C - D_CAR:.2f} x {rot:.2f} = {(R_C - D_CAR) * rot:.2f} m ({100 * ((R_C - D_CAR) / R_C - 1):.0f}%)",
             f"so 1 m driven earns {m:.2f} m of centreline:",
             "ds/dt = v cos(theta_e) / (1 - kappa d)",
             f"     = v cos(theta_e) / (1 - {KAPPA:.2f} x {D_CAR:.2f}) = {m:.2f} v cos(theta_e)"]
    for k, ln in enumerate(lines):
        text(40, 418 + 15 * k, ln, 11, "start", INK if k < 4 else ACCENT, "bold" if k == 3 else None)
    # ---------------- right: the progress multiplier against kappa * d ----------------
    X0, X1, Y0, Y1, KMAX, MMIN, MMAX = 690.0, 1130.0, 110.0, 440.0, 1.6, 0.8, 2.2

    def px(k: float) -> float:
        return X0 + k / KMAX * (X1 - X0)

    def py(v: float) -> float:
        return Y1 - (v - MMIN) / (MMAX - MMIN) * (Y1 - Y0)

    add(f'<rect x="{px(0.5):.1f}" y="{Y0:.1f}" width="{X1 - px(0.5):.1f}" height="{Y1 - Y0:.1f}" fill="{BASE_YELLOW}" opacity="0.07"/>')
    line((X0, Y1), (X1, Y1), "#2f6b52", 1.2)
    line((X0, Y0), (X0, Y1), "#2f6b52", 1.2)
    for k in (0.0, 0.5, 1.0, 1.5):
        line((px(k), Y1), (px(k), Y1 + 5), "#2f6b52", 1.2)
        text(px(k), Y1 + 18, f"{k:.1f}", 10.5, "middle", INK_DIM)
    for v in (1.0, 1.5, 2.0):
        line((X0 - 5, py(v)), (X0, py(v)), "#2f6b52", 1.2)
        text(X0 - 8, py(v) + 4, f"{v:.1f}", 10.5, "end", INK_DIM)
    text((X0 + X1) / 2, Y1 + 36, "kappa * d  (curvature x signed lateral offset; > 0 on the inside of the corner)", 10.5, "middle", INK_DIM)
    add(f'<text x="{X0 - 42:.1f}" y="{(Y0 + Y1) / 2:.1f}" text-anchor="middle" font-family="{FONT}" font-size="10.5" fill="{INK_DIM}" transform="rotate(-90 {X0 - 42:.1f} {(Y0 + Y1) / 2:.1f})">progress multiplier m = 1 / max(0.5, 1 - kappa d)</text>')
    text(X0, 95, "the 0.5 floor caps m at 2 (dashed: 1 / (1 - kappa d) without it)", 11, "start", INK, "bold")
    pts, k = [], 0.0
    while k <= KMAX + 1e-9:
        pts.append(f"{px(k):.1f},{py(1.0 / max(0.5, 1.0 - k)):.1f}")
        k += 0.02
    add(f'<polyline points="{" ".join(pts)}" fill="none" stroke="{PPO_RED}" stroke-width="2.6"/>')
    pts, k = [], 0.0
    while k <= 0.545 + 1e-9:                      # the unfloored 1 / (1 - kappa d), until it leaves the chart
        pts.append(f"{px(k):.1f},{py(1.0 / (1.0 - k)):.1f}")
        k += 0.01
    add(f'<polyline points="{" ".join(pts)}" fill="none" stroke="{WALL}" stroke-width="1.3" stroke-dasharray="4 4" opacity="0.7"/>')
    line((px(1.0), Y0), (px(1.0), Y1), WALL, 1.0, "4 4")
    text(px(1.0) + 6, Y0 + 14, "kappa d = 1: inner wall folds", 10.5, "start", WALL)
    kd_car = KAPPA * D_CAR
    add(f'<circle cx="{px(kd_car):.1f}" cy="{py(m):.1f}" r="5" fill="{BASE_YELLOW}" stroke="{BG}" stroke-width="1.5"/>')
    text(px(kd_car) + 10, py(m) + 22, f"this corner: kappa d = {kd_car:.2f}, m = {m:.2f}", 10.5, "start", BASE_YELLOW)
    add(f'<circle cx="{px(0.5):.1f}" cy="{py(2.0):.1f}" r="5" fill="{PPO_RED}" stroke="{BG}" stroke-width="1.5"/>')
    text(px(0.5) + 10, py(2.0) + 22, "floor engages at kappa d = 0.5: m = 2", 10.5, "start", PPO_RED)
    for k_, ln in enumerate(["real circuit: |kappa| reaches 3.05 and 38.8% of samples exceed 0.35,",
                             "so at d = 0.87 m the car sits at kappa d >= 0.30 in most corners;",
                             "30 samples have |kappa| > 1.0 (R < 1.0 m), where the inner wall folds"]):
        text(X0, 498 + 15 * k_, ln, 10.5, "start", INK_DIM, None, True)
    (OUT / "frenet_frame.svg").write_text(
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">\n'
        f"<title>Frenet frame illustration: centreline, lateral offset, heading error, boundaries, and the progress multiplier with its 0.5 floor</title>\n"
        + "\n".join(parts) + "\n</svg>\n", encoding="utf-8")


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    train = audit.Track("train", audit.TRAIN_POINTS)
    make_circuit_map(train)
    make_lap_replay(train)
    make_frenet_figure()
    segs = segments(train)
    print(f"circuit_map.svg, lap_replay.svg and frenet_frame.svg written to {OUT.relative_to(ROOT)}")
    print("segmentation (s0 -> s1, length, signed curvature class, min radius):")
    for sg in segs:
        kind = "straight" if sg["label"] == 0 else visual_side(sg["kappa"])
        print(f"  {sg['s0']:7.2f} -> {sg['s1']:7.2f}  {sg['length']:6.2f} m  {kind:8s} |kappa|max {abs(sg['kappa']):.2f}  R min {sg['radius']:.2f} m")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
