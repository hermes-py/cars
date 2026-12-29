"""Track model.

The old version was a single closed loop. In this version the track consists of
several "strokes":

  - The first closed stroke is the MAIN circuit (the start / finish line sits on it).
  - Later strokes are attached to the main circuit or to each other with JUNCTIONS
    (forking / merging roads), or attached to nothing (DEAD END).
  - If two roads cross and there is no junction there, the road that comes LATER
    passes OVER (bridge crossing). The walls of the upper and lower road are on
    different layers; a car only sees the walls on its own layer, so while it passes
    underneath, the road above does not confuse it.

The AI's progress is no longer measured by "which checkpoint" but by the "distance
remaining to the finish" on the ROUTE GRAPH. This way:
  - a car that enters a dead end earns no reward (its remaining distance grows),
  - on forking roads the shorter road pays off faster.
"""

import heapq
import math
import random

import numpy as np
import pygame

SAMPLE_SPACING = 24.0      # centre-line sampling interval (px)
SNAP_RADIUS = 48.0         # end points within this distance become junctions
LOOKAHEAD_SAMPLES = 4      # "look ahead" distance given to the NN (~100 px)


# ----------------------------------------------------------------------
# Basic geometry
# ----------------------------------------------------------------------
def _cross_params(p1, p2, p3, p4):
    """Intersection parameters (ua, ub) of two line segments, or None."""
    x1, y1 = p1[0], p1[1]
    x2, y2 = p2[0], p2[1]
    x3, y3 = p3[0], p3[1]
    x4, y4 = p4[0], p4[1]
    dx, dy = x2 - x1, y2 - y1
    den = (y4 - y3) * dx - (x4 - x3) * dy
    if den == 0:
        return None
    ua = ((x4 - x3) * (y1 - y3) - (y4 - y3) * (x1 - x3)) / den
    ub = (dx * (y1 - y3) - dy * (x1 - x3)) / den
    return ua, ub


def line_intersection(p1, p2, p3, p4):
    """Distance from p1 to the intersection point if they intersect, otherwise None."""
    r = _cross_params(p1, p2, p3, p4)
    if r is None:
        return None
    ua, ub = r
    if 0 <= ua <= 1 and 0 <= ub <= 1:
        return ua * math.hypot(p2[0] - p1[0], p2[1] - p1[1])
    return None


def segments_intersect(p1, p2, p3, p4):
    """Only whether they intersect (no distance computation, faster)."""
    r = _cross_params(p1, p2, p3, p4)
    if r is None:
        return False
    ua, ub = r
    return 0 <= ua <= 1 and 0 <= ub <= 1


def _seg_cross_strict(p1, p2, p3, p4):
    """Intersection excluding the end points (so adjacent segments do not give false positives)."""
    r = _cross_params(p1, p2, p3, p4)
    if r is None:
        return False
    ua, ub = r
    return 0.0 < ua < 1.0 and 0.0 < ub < 1.0


def _seg_cross_half_open(p1, p2, p3, p4):
    """Intersection for bridge detection: half-open range [0, 1).
    If the intersection falls exactly on a SAMPLE POINT (ua=1 and ua=0 on the next
    segment) a strict range misses both; the half-open range catches it EXACTLY once."""
    r = _cross_params(p1, p2, p3, p4)
    if r is None:
        return False
    ua, ub = r
    return 0.0 <= ua < 1.0 and 0.0 <= ub < 1.0


def _point_seg_dist(px, py, a, b):
    dx, dy = b[0] - a[0], b[1] - a[1]
    l2 = dx * dx + dy * dy
    if l2 < 1e-12:
        return math.hypot(px - a[0], py - a[1])
    f = max(0.0, min(1.0, ((px - a[0]) * dx + (py - a[1]) * dy) / l2))
    return math.hypot(px - (a[0] + f * dx), py - (a[1] + f * dy))


def closed_or_next(st, i, n):
    """Is there a segment after this sample (always on a closed road, except for the last sample on an open road)?"""
    return st["closed"] or i < n - 1


# ----------------------------------------------------------------------
# Spatial grid
# ----------------------------------------------------------------------
class WallGrid:
    """Splits wall segments into cells; a query only looks at the relevant cells.
    Walls are (p1, p2, layer) triples."""

    def __init__(self, walls, cell=50):
        self.cell = cell
        self.grid = {}
        for w in walls:
            for c in self._cells(w[0], w[1]):
                self.grid.setdefault(c, []).append(w)

    def _cells(self, p1, p2):
        c = self.cell
        x0, y0 = p1[0], p1[1]
        x1, y1 = p2[0], p2[1]
        cx, cy = int(x0 // c), int(y0 // c)
        ex, ey = int(x1 // c), int(y1 // c)
        cells = [(cx, cy)]
        if (cx, cy) == (ex, ey):
            return cells

        dx, dy = x1 - x0, y1 - y0
        step_x = 1 if dx > 0 else -1
        step_y = 1 if dy > 0 else -1
        if dx != 0:
            t_max_x = ((cx + (1 if dx > 0 else 0)) * c - x0) / dx
            t_delta_x = c / abs(dx)
        else:
            t_max_x = t_delta_x = float("inf")
        if dy != 0:
            t_max_y = ((cy + (1 if dy > 0 else 0)) * c - y0) / dy
            t_delta_y = c / abs(dy)
        else:
            t_max_y = t_delta_y = float("inf")

        for _ in range(abs(ex - cx) + abs(ey - cy) + 2):
            if t_max_x < t_max_y:
                cx += step_x
                t_max_x += t_delta_x
            else:
                cy += step_y
                t_max_y += t_delta_y
            cells.append((cx, cy))
            if (cx, cy) == (ex, ey):
                break
        return cells

    def near(self, x, y, r):
        """Walls found in the cells around point (x, y) within radius r."""
        c = self.cell
        seen = {}
        for gx in range(int((x - r) // c), int((x + r) // c) + 1):
            for gy in range(int((y - r) // c), int((y + r) // c) + 1):
                for w in self.grid.get((gx, gy), ()):
                    seen[id(w)] = w
        return seen.values()

    def query(self, p1, p2):
        cells = self._cells(p1, p2)
        if len(cells) == 1:
            return self.grid.get(cells[0], ())
        seen = {}
        for c in cells:
            for w in self.grid.get(c, ()):
                seen[id(w)] = w
        return seen.values()


# ----------------------------------------------------------------------
# Route field: "distance remaining to the finish" and road-direction query from a position
# ----------------------------------------------------------------------
class RouteField:
    """Puts the centre-line samples into a grid; finds the nearest sample for a position.
    Samples: (x, y, tangent_x, tangent_y, dist_to_goal,
    layer, stroke_id, idx)."""

    JUMP_PENALTY = 200.0  # cost of jumping to another road / point (px^2, ~14 px)
    STICK_GAP = 10        # index difference that counts as 'near'
    # Cost of switching to a sample on another LAYER (above / below a bridge) (px^2 = 100 px).
    # No position inside the road (half width <= ~46 px) can exceed this threshold, so a car
    # can only change layer along ITS OWN road (on the ramp); while on the lower road it
    # cannot be 'teleported' onto the centre line of the upper road at the crossing. If it
    # leaves the road by more than 100 px (accidentally jumped to another road) it can still
    # be found.
    LAYER_PENALTY = 10000.0

    def __init__(self, samples, stroke_info=None, cell=70):
        self.samples = samples
        self.cell = cell
        self.info = stroke_info or {}      # sid -> (length, is_closed)
        self.grid = {}
        self.by_key = {}                   # (road id, idx) -> sample (for the layer query)
        for s in samples:
            key = (int(s[0] // cell), int(s[1] // cell))
            self.grid.setdefault(key, []).append(s)
            self.by_key[(s[6], s[7])] = s

    def nearest(self, x, y, heading_rad=None, prev=None, radius=2):
        """Nearest sample.

        prev=(stroke_id, idx): STICKS to the nearby samples of the road and point the car
        was on in the previous step. This way a car driving on the lower road at a
        bridge crossing cannot jump to the upper road and get confused.
        heading: if there is no prev (first step), the road matching the car's direction
        is preferred."""
        c = self.cell
        cx, cy = int(x // c), int(y // c)
        best = None
        best_score = 1e18
        hx = hy = None
        if heading_rad is not None:
            hx, hy = math.cos(heading_rad), math.sin(heading_rad)
        prev_layer = None
        if prev is not None:
            ps = self.by_key.get((prev[0], prev[1]))
            if ps is not None:
                prev_layer = ps[5]
        for gx in range(cx - radius, cx + radius + 1):
            for gy in range(cy - radius, cy + radius + 1):
                for s in self.grid.get((gx, gy), ()):
                    score = (s[0] - x) ** 2 + (s[1] - y) ** 2
                    if prev is not None:
                        sticky = False
                        if s[6] == prev[0]:
                            gap = abs(s[7] - prev[1])
                            n, closed = self.info.get(s[6], (0, False))
                            if closed and n:
                                gap = min(gap, n - gap)
                            sticky = gap <= self.STICK_GAP
                        if not sticky:
                            score += self.JUMP_PENALTY
                            if prev_layer is not None and s[5] != prev_layer:
                                score += self.LAYER_PENALTY
                    elif hx is not None:
                        align = abs(s[2] * hx + s[3] * hy)
                        score *= (1.0 + 2.5 * (1.0 - align))
                    if score < best_score:
                        best_score = score
                        best = s
        return best


# ----------------------------------------------------------------------
class Track:
    MAX_WIDTH_STEP = 8.0        # max half-width difference between consecutive samples
    # Threshold for a wall at a junction to count as 'inside another road': half width * MUL + ADD.
    # If it is too generous, a narrow gap remains between the median walls of the two roads.
    CORRIDOR_MUL = 1.15
    CORRIDOR_ADD = 3.0
    # Sealing: pieces farther than this ratio (outside the drivable area) are closed back up.
    # Slightly smaller than the audit's 0.98 threshold: so no rounding holes remain at the border.
    SEAL_MUL = 0.9
    CROSS_RAMP = 4              # length of the bridge ramp in samples

    def __init__(self, width, height):
        self.width = width
        self.height = height
        self.skidmarks = []
        self.walls = []
        self.wall_grid = WallGrid([])
        self.strokes = []           # each one a dict: pts, half, layer, closed
        self.edges = []             # for drawing: (inner, outer, layer)
        self.junctions = []         # (x, y) junction points
        self.crossings = []         # (x, y) bridge points
        self.route = RouteField([])
        self.lap_length = 1.0
        self.finish_line = None
        self.start_pos = (width // 2, height // 2)
        self.start_angle = 0.0
        self.level = 0
        self.max_layer = 0
        self.folds = 0
        self.min_half = 0.0
        self.dropped_strokes = 0
        self.junction_mismatch = 0
        self.drive_issues = 0
        self.sealed_pieces = 0
        self.layer_method = "crossing"
        self.look_target = {}
        self._deck_polys = []
        self._wall_lines = []
        self._layer_cache = None
        self._wall_arrays = {}       # layer -> numpy wall arrays for the sensors
        self.generate_track(level=0)

    # ------------------------------------------------------------------
    # Centre-line helpers
    # ------------------------------------------------------------------
    @staticmethod
    def smooth_points(points, iterations=2, closed=True):
        """Chaikin corner cutting. Points can be (x, y) or (x, y, width);
        all components are smoothed together, so the width travels with the point."""
        if len(points) < 3:
            return list(points)
        pts = list(points)
        for _ in range(iterations):
            new_pts = []
            n = len(pts)
            last = n if closed else n - 1
            if not closed:
                new_pts.append(pts[0])
            for i in range(last):
                p0 = pts[i]
                p1 = pts[(i + 1) % n]
                new_pts.append(tuple(0.75 * a + 0.25 * b for a, b in zip(p0, p1)))
                new_pts.append(tuple(0.25 * a + 0.75 * b for a, b in zip(p0, p1)))
            if not closed:
                new_pts.append(pts[-1])
            pts = new_pts
        return pts

    @staticmethod
    def resample(points, spacing=SAMPLE_SPACING, closed=True):
        """Resamples the curve into (approximately) equally spaced points."""
        n = len(points)
        if n < 2:
            return list(points)
        last = n if closed else n - 1
        seg = [math.hypot(points[(i + 1) % n][0] - points[i][0],
                          points[(i + 1) % n][1] - points[i][1]) for i in range(last)]
        total = sum(seg)
        if total < 1e-6:
            return list(points)
        count = max(4 if not closed else 8, int(round(total / spacing)))
        step = total / (count if closed else max(1, count - 1))
        out = []
        idx, acc, target = 0, 0.0, 0.0
        for _ in range(count):
            while idx < last - 1 and acc + seg[idx] < target:
                acc += seg[idx]
                idx += 1
            t = 0.0 if seg[idx] < 1e-9 else min(1.0, (target - acc) / seg[idx])
            a, b = points[idx], points[(idx + 1) % n]
            out.append(tuple(ai + (bi - ai) * t for ai, bi in zip(a, b)))
            target += step
        return out

    @staticmethod
    def curvature_radius(pts, closed=True):
        """Local radius of curvature for every point (a very large value when straight)."""
        n = len(pts)
        radii = []
        for i in range(n):
            if not closed and (i == 0 or i == n - 1):
                radii.append(1e9)
                continue
            a, b, c = pts[i - 1], pts[i], pts[(i + 1) % n]
            ab = math.hypot(b[0] - a[0], b[1] - a[1])
            bc = math.hypot(c[0] - b[0], c[1] - b[1])
            ca = math.hypot(a[0] - c[0], a[1] - c[1])
            area2 = abs((b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1]))
            radii.append((ab * bc * ca) / (2 * area2) if area2 > 1e-9 else 1e9)
        return radii

    @staticmethod
    def relax_tight_curves(pts, floor=28.0, factor=1.15, max_iter=60, closed=True):
        """Smooths the points whose radius is below the required value together with their
        neighbours. Straight parts stay as they are."""
        pts = list(pts)
        n = len(pts)
        for _ in range(max_iter):
            radii = Track.curvature_radius(pts, closed)
            req = [max(floor, p[2] * factor) if len(p) > 2 else floor for p in pts]
            bad = [i for i in range(n) if radii[i] < req[i]]
            if not bad:
                break
            new_pts = list(pts)
            marked = set()
            for i in bad:
                for k in (-2, -1, 0, 1, 2):
                    j = i + k
                    if closed:
                        marked.add(j % n)
                    elif 0 < j < n - 1:
                        marked.add(j)
            for i in marked:
                a, b, c = pts[i - 1], pts[i], pts[(i + 1) % n]
                new_pts[i] = tuple(0.25 * x + 0.5 * y + 0.25 * z
                                   for x, y, z in zip(a, b, c))
            pts = new_pts
        return pts

    @staticmethod
    def find_crossings(inner, outer, closed=True, layers=None):
        """Returns the indices of the segments that intersect on the inner / outer edges.
        An empty set = no folding. Accelerated with a grid."""
        n = len(inner)
        last = n if closed else n - 1
        segs = []
        for ring, loop in ((0, inner), (1, outer)):
            for i in range(last):
                segs.append((loop[i], loop[(i + 1) % n], ring, i))

        helper = WallGrid([], cell=80)
        buckets = {}
        for k, (a, b, _, _) in enumerate(segs):
            for c in helper._cells(a, b):
                buckets.setdefault(c, []).append(k)

        bad = set()
        checked = set()
        for members in buckets.values():
            m = len(members)
            for x in range(m):
                k1 = members[x]
                a1, b1, r1, i1 = segs[k1]
                for y in range(x + 1, m):
                    k2 = members[y]
                    if (k1, k2) in checked:
                        continue
                    checked.add((k1, k2))
                    a2, b2, r2, i2 = segs[k2]
                    if r1 == r2:
                        d = abs(i1 - i2)
                        if closed:
                            d = min(d, n - d)
                        if d <= 1:
                            continue
                    if layers is not None and layers[i1] != layers[i2]:
                        continue          # different layer = overpass, crossing is normal
                    if _seg_cross_strict(a1, b1, a2, b2):
                        bad.add(i1)
                        bad.add(i2)
        return bad

    # ------------------------------------------------------------------
    # Track construction
    # ------------------------------------------------------------------
    def build_from_points(self, center_points, track_width=40, widths=None):
        """Backward compatibility: builds a track from a single closed stroke."""
        stroke = {"points": list(center_points), "widths": widths,
                  "width": track_width, "closed": True}
        return self.build_from_strokes([stroke])

    def _build_impl(self, raw_strokes, curve_floor=28.0, layer_mode=None):
        """Builds the track from strokes. Each stroke is a dict: points, widths|width, closed.
        The first CLOSED stroke is the main circuit."""
        prepared = []
        for st in raw_strokes:
            pts = st.get("points", [])
            closed = bool(st.get("closed", False))
            if len(pts) < (3 if closed else 2):
                continue
            w = st.get("widths")
            default_w = float(st.get("width", 40))
            if w is not None and len(w) == len(pts):
                raw = [(p[0], p[1], float(ww)) for p, ww in zip(pts, w)]
            else:
                raw = [(p[0], p[1], default_w) for p in pts]

            raw = self.smooth_points(raw, 2, closed)
            raw = self.resample(raw, SAMPLE_SPACING, closed)
            raw = self.relax_tight_curves(raw, floor=curve_floor, closed=closed)
            raw = self.resample(raw, SAMPLE_SPACING, closed)
            if len(raw) < (6 if closed else 3):
                continue
            prepared.append({
                "pts": [(p[0], p[1]) for p in raw],
                "want": [p[2] for p in raw],
                "closed": closed,
                "layer": [0] * len(raw),
            })

        if not prepared:
            return False
        main_id = next((i for i, s in enumerate(prepared) if s["closed"]), None)
        if main_id is None:
            return False
        if main_id != 0:
            prepared.insert(0, prepared.pop(main_id))

        self.strokes = prepared
        junctions = self._link_junctions(prepared)
        prepared, junctions, dropped = self._drop_unreachable(prepared, junctions)
        self.strokes = prepared
        self.dropped_strokes = dropped
        self._assign_layers(prepared, junctions)
        if layer_mode == "overlap":
            self._resolve_overlaps(prepared, junctions)
        # Both ends of a junction must be on the same layer (one road cannot be on a bridge and the other on the ground)
        self.junction_mismatch = sum(
            1 for j in junctions
            if prepared[j["a"][0]]["layer"][j["a"][1]] != prepared[j["b"][0]]["layer"][j["b"][1]])
        self._build_walls(prepared, junctions)
        ok = self._build_route(prepared, junctions)
        self.junctions = [j["pos"] for j in junctions]
        self.folds = self.count_folds()
        self.drive_issues = self.count_drive_issues() if ok else 0
        self.min_half = min((min(s["half"]) for s in prepared if s.get("half")), default=0.0)
        self.skidmarks.clear()
        self._build_road_mask()
        self._build_wall_visuals()
        self._layer_cache = None          # the draw cache will be regenerated
        return ok

    def export_strokes(self):
        """Converts the built track back into a STROKE list that can be re-edited in the editor.
        Points come from the built (smoothed, junction-snapped) centre line, widths from the
        WANTED half width (want): road narrowings should not be permanent, they are
        recomputed when the track is rebuilt."""
        out = []
        for st in self.strokes:
            out.append({
                "points": [(float(p[0]), float(p[1])) for p in st["pts"]],
                "widths": [float(w) for w in st["want"]],
                "closed": bool(st["closed"]),
            })
        return out

    def _quality(self):
        """Defect score of the built track: (folds + driving issues + junction mismatches, narrowed samples).
        (0, 0) = clean. Smaller = better."""
        thin = 0
        for st in self.strokes:
            for h, w in zip(st.get("half", ()), st["want"]):
                if h < 0.7 * w:
                    thin += 1
        return (self.folds + self.drive_issues + self.junction_mismatch, thin)

    # Track-state fields that are reassigned (not modified in place) during construction.
    _STATE_FIELDS = ("strokes", "edges", "walls", "wall_grid", "junctions", "crossings",
                     "route", "lap_length", "finish_line", "start_pos", "start_angle",
                     "max_layer", "folds", "min_half", "dropped_strokes",
                     "junction_mismatch", "drive_issues", "sealed_pieces", "layer_method",
                     "look_target", "_deck_polys", "_wall_lines", "_layer_cache",
                     "_wall_arrays")

    def _snapshot(self):
        """Saves the current state of the track (a copy of the references). _build_impl does not modify
        these fields in place, it reassigns them; so references are enough."""
        return {k: getattr(self, k) for k in self._STATE_FIELDS}

    def _restore(self, snap):
        for k, v in snap.items():
            setattr(self, k, v)

    def build_from_strokes(self, raw_strokes, curve_floor=28.0, overlap_layers=False):
        """Builds the track from strokes. overlap_layers=True (editor): builds with the current method
        first; if the result is BAD (folds / driving too close to walls / narrowed road) it tries the
        method that reassigns layers per sample and keeps the BETTER one. A clean track never changes.

        TRANSACTIONAL: if construction fails, the previous working track is restored exactly
        (previously half-built walls + the old route could stay together and corrupt the track)."""
        before = self._snapshot()
        ok = self._build_impl(raw_strokes, curve_floor, None)
        self.layer_method = "crossing"
        if not ok:
            self._restore(before)
            return False
        if not overlap_layers:
            return True
        q0 = self._quality()
        if q0 == (0, 0):
            return True
        first = self._snapshot()
        ok2 = self._build_impl(raw_strokes, curve_floor, "overlap")
        if ok2 and self._quality() < q0:
            self.layer_method = "overlap"
            return True
        self._restore(first)         # not better: the first build comes back exactly (no 3rd build needed)
        return True

    def count_drive_issues(self, step=6.0, clearance=8.0):
        """Fast driving audit: along the centre line of every road (on its own layer), the number
        of points where a virtual car comes closer than `clearance` px to a wall.
        Must be zero. The free end of a dead end (the cap wall) is excluded.
        This catches rare defects such as wall remnants at junction mouths."""
        tips = []
        for st in self.strokes:
            if st["closed"]:
                continue
            for e in (0, len(st["pts"]) - 1):
                p = st["pts"][e]
                if not any(math.hypot(p[0] - q[0], p[1] - q[1]) < 1e-6 for q in self.junctions):
                    tips.append(p)
        issues = 0
        for sid, st in enumerate(self.strokes):
            pts = st["pts"]
            n = len(pts)
            last = n if st["closed"] else n - 1
            prev = None
            for i in range(last):
                a, b = pts[i], pts[(i + 1) % n]
                L = math.hypot(b[0] - a[0], b[1] - a[1])
                k = max(1, int(L / step))
                heading = math.atan2(b[1] - a[1], b[0] - a[0])
                for q in range(k):
                    f = q / k
                    x = a[0] + (b[0] - a[0]) * f
                    y = a[1] + (b[1] - a[1]) * f
                    if any(math.hypot(x - tp[0], y - tp[1]) < 12.0 for tp in tips):
                        prev = None
                        continue
                    smp = self.route.nearest(x, y, heading, prev)
                    prev = (smp[6], smp[7])
                    layer = smp[5]
                    for w in self.wall_grid.near(x, y, clearance + 2.0):
                        if w[2] == layer and _point_seg_dist(x, y, w[0], w[1]) < clearance:
                            issues += 1
                            break
        return issues

    def count_folds(self):
        """Number of walls on the same layer that cross each other. Must be 0.
        (Different layers mean a bridge, their crossing is normal.)"""
        grid = WallGrid(self.walls, cell=60)
        seen = set()
        bad = 0
        for ws in grid.grid.values():
            for i in range(len(ws)):
                for j in range(i + 1, len(ws)):
                    a, b = ws[i], ws[j]
                    if a[2] != b[2]:
                        continue
                    key = (id(a), id(b))
                    if key in seen:
                        continue
                    seen.add(key)
                    r = _cross_params(a[0], a[1], b[0], b[1])
                    if r is None:
                        continue
                    ua, ub = r
                    if not (0.0 < ua < 1.0 and 0.0 < ub < 1.0):
                        continue
                    if self._is_tiny_poke(a, b, ua, ub):
                        continue
                    bad += 1
        return bad

    @staticmethod
    def _is_tiny_poke(a, b, ua, ub, short=14.0, depth=3.5):
        """If a small sealed wall piece overlaps the neighbouring wall by <= 3.5 px it is not
        a real fold (junction-mouth corner)."""
        for seg, u in ((a, ua), (b, ub)):
            L = math.hypot(seg[1][0] - seg[0][0], seg[1][1] - seg[0][1])
            if L < short and min(u, 1.0 - u) * L < depth:
                return True
        return False

    # -- junctions ------------------------------------------------------
    @staticmethod
    def _remove_hook(strokes, sid, end):
        """A road started / finished a bit PAST the target road's centre line would,
        after snapping, go back on itself. Deletes the samples that cause this turn."""
        st = strokes[sid]
        pts = st["pts"]
        p = pts[end]
        own_end = 0 if end == 0 else len(pts) - 1
        near = [q for tid, o in enumerate(strokes) for i, q in enumerate(o["pts"])
                if not (tid == sid and abs(i - own_end) < 4)]
        if not near:
            return
        q = min(near, key=lambda c: math.hypot(p[0] - c[0], p[1] - c[1]))
        if math.hypot(p[0] - q[0], p[1] - q[1]) >= SNAP_RADIUS:
            return                              # this end will not become a junction
        a, b = (1, 2) if end == 0 else (-2, -3)
        while len(pts) > 3:
            ux, uy = pts[a][0] - q[0], pts[a][1] - q[1]
            vx, vy = pts[b][0] - pts[a][0], pts[b][1] - pts[a][1]
            lu, lv = math.hypot(ux, uy), math.hypot(vx, vy)
            if lu >= 8.0 and ux * vx + uy * vy >= 0.3 * lu * lv:
                break                           # smooth enough (turn below ~72 degrees)
            for key in ("pts", "want", "layer"):
                del st[key][a]

    def _link_junctions(self, strokes):
        """Attaches the ends of open strokes to a nearby road (junction)."""
        junctions = []
        # 1) Remove hooks first (before any junction stores a sample index).
        for sid, st in enumerate(strokes):
            if not st["closed"]:
                for end in (0, -1):
                    self._remove_hook(strokes, sid, end)
        # 2) Then snap the ends and record the junctions.
        for sid, st in enumerate(strokes):
            if st["closed"]:
                continue
            for end in (0, -1):
                p = st["pts"][end]
                best = None
                best_d = SNAP_RADIUS
                for tid, other in enumerate(strokes):
                    for idx, q in enumerate(other["pts"]):
                        if tid == sid and abs(idx - (0 if end == 0 else len(st["pts"]) - 1)) < 4:
                            continue
                        d = math.hypot(p[0] - q[0], p[1] - q[1])
                        if d < best_d:
                            best_d = d
                            best = (tid, idx, q)
                if best is None:
                    continue                        # dead-end tip
                tid, idx, q = best
                st["pts"][end] = q                  # snap the end point onto the road
                junctions.append({"pos": q, "a": (sid, 0 if end == 0 else len(st["pts"]) - 1),
                                  "b": (tid, idx)})
        return junctions

    @staticmethod
    def _drop_unreachable(strokes, junctions):
        """Drops the roads that are not connected to the main circuit (through junctions):
        it is not possible to reach them, they only cause confusion."""
        parent = list(range(len(strokes)))

        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        for j in junctions:
            ra, rb = find(j["a"][0]), find(j["b"][0])
            if ra != rb:
                parent[ra] = rb
        root = find(0)
        keep = [i for i in range(len(strokes)) if find(i) == root]
        if len(keep) == len(strokes):
            return strokes, junctions, 0
        remap = {old: new for new, old in enumerate(keep)}
        new_strokes = [strokes[i] for i in keep]
        new_j = []
        for j in junctions:
            if j["a"][0] in remap and j["b"][0] in remap:
                new_j.append({"pos": j["pos"],
                              "a": (remap[j["a"][0]], j["a"][1]),
                              "b": (remap[j["b"][0]], j["b"][1])})
        return new_strokes, new_j, len(strokes) - len(keep)

    # -- layers (bridges) ---------------------------------------------
    def _assign_layers(self, strokes, junctions):
        """Makes the LATER road pass over at every crossing that is not a junction."""
        jpts = [j["pos"] for j in junctions]
        self.crossings = []
        for _ in range(6):                          # repeat for multi-level crossings
            changed = False
            for i, a in enumerate(strokes):
                for j, b in enumerate(strokes):
                    if j < i:
                        continue
                    na, nb = len(a["pts"]), len(b["pts"])
                    la = na if a["closed"] else na - 1
                    lb = nb if b["closed"] else nb - 1
                    for ia in range(la):
                        p1, p2 = a["pts"][ia], a["pts"][(ia + 1) % na]
                        start_jb = ia + 2 if i == j else 0
                        for ib in range(start_jb, lb):
                            if i == j and (abs(ia - ib) <= 1 or
                                           (a["closed"] and abs(ia - ib) >= la - 1)):
                                continue
                            p3, p4 = b["pts"][ib], b["pts"][(ib + 1) % nb]
                            if not _seg_cross_half_open(p1, p2, p3, p4):
                                continue
                            r = _cross_params(p1, p2, p3, p4)
                            cx = p1[0] + r[0] * (p2[0] - p1[0])
                            cy = p1[1] + r[0] * (p2[1] - p1[1])
                            if any(math.hypot(cx - q[0], cy - q[1]) < SNAP_RADIUS * 1.4
                                   for q in jpts):
                                continue            # junction, not a bridge
                            # the later one passes over: larger index on the same stroke
                            if i == j:
                                upper, u_idx, lower, l_idx = a, max(ia, ib), a, min(ia, ib)
                            else:
                                upper, u_idx, lower, l_idx = b, ib, a, ia
                            need = lower["layer"][l_idx] + 1
                            if upper["layer"][u_idx] >= need:
                                continue
                            # The overpass region must cover the entire area where the two roads stay CLOSE TO EACH
                            # OTHER. Otherwise, at the end of the ramp the two roads stack on the same layer
                            # and the road gets narrower.
                            for k in self._overlap_run(upper, u_idx, lower, l_idx):
                                upper["layer"][k] = max(upper["layer"][k], need)
                            changed = True
                            self.crossings.append((cx, cy))
            if not changed:
                break
        # Layer values can have GAPS (0, 16, 17, 18). Make them consecutive (0, 1, 2, 3) while
        # keeping the order: same behaviour, cheaper drawing / querying.
        used = sorted({l for s in strokes for l in s["layer"]})
        remap = {old_l: new_l for new_l, old_l in enumerate(used)}
        for s in strokes:
            s["layer"] = [remap[l] for l in s["layer"]]
        self.max_layer = max((max(s["layer"]) for s in strokes), default=0)

    OVERLAP_PAD = 4.0            # extra gap (px) before roads count as 'overlapping'
    OVERLAP_MUL = 1.12           # threshold multiplier: so a road is not narrowed on the same layer (consistent with the arm*0.45 rule)
    OVERLAP_MAX_LAYER = 8        # if more layers than this are needed the method is abandoned

    def _resolve_overlaps(self, strokes, junctions):
        """Assigns layers FROM SCRATCH, PER SAMPLE (for editor tracks).

        Rule: if the distance between two samples is < (half_a + half_b) * MUL + PAD the roads
        actually overlap; the later one (in (stroke, index) order) must be on TOP.
        Single-pass constraint solving: for every overlapping pair on the same layer the layer of
        the later sample is raised by one; repeated until equilibrium is found. Crossing (bridge)
        and parallel overlapping (spiral) roads are handled by the SAME rule. Samples near
        junctions and the road's own neighbouring samples do not count.

        The old method only looked at centre-line CROSSINGS and widened the crossing region
        with a 'region walk' and raised it iteratively; with 3+ loops this produced mixed
        layers such as 4-3-0 on neighbouring samples.
        Returns: True = applied; False = layer limit exceeded (existing layers are kept)."""
        PAD, MUL = self.OVERLAP_PAD, self.OVERLAP_MUL
        jpts = [j["pos"] for j in junctions]
        before = [list(st["layer"]) for st in strokes]
        max_want = max((max(st["want"]) for st in strokes), default=40.0)
        reach = 2.0 * max_want * MUL + PAD
        cell = max(120.0, reach + 10.0)
        grid = {}
        for sid, st in enumerate(strokes):
            for i, p in enumerate(st["pts"]):
                grid.setdefault((int(p[0] // cell), int(p[1] // cell)), []).append((sid, i))

        def near_junction(p, w):
            r = w * 1.6 + 24.0
            return any(math.hypot(p[0] - q[0], p[1] - q[1]) < r for q in jpts)

        skip = int(reach / SAMPLE_SPACING) + 3
        pairs = []
        for sid, st in enumerate(strokes):
            pts, n = st["pts"], len(st["pts"])
            for i, p in enumerate(pts):
                w = st["want"][i]
                if near_junction(p, w):
                    continue
                cx, cy = int(p[0] // cell), int(p[1] // cell)
                for gx in (cx - 1, cx, cx + 1):
                    for gy in (cy - 1, cy, cy + 1):
                        for (tid, k) in grid.get((gx, gy), ()):
                            if (tid, k) <= (sid, i):
                                continue                    # each pair once
                            other = strokes[tid]
                            q = other["pts"][k]
                            if math.hypot(p[0] - q[0], p[1] - q[1]) >= (w + other["want"][k]) * MUL + PAD:
                                continue
                            if tid == sid:
                                g = abs(k - i)
                                if st["closed"]:
                                    g = min(g, n - g)
                                if g < skip:
                                    continue
                            if near_junction(q, other["want"][k]):
                                continue
                            pairs.append(((sid, i), (tid, k)))

        for st in strokes:
            st["layer"] = [0] * len(st["pts"])
        ok = True
        for _ in range(40):
            changed = False
            for (a, b) in pairs:
                la = strokes[a[0]]["layer"][a[1]]
                if strokes[b[0]]["layer"][b[1]] == la:
                    strokes[b[0]]["layer"][b[1]] = la + 1
                    changed = True
            top = max((max(st["layer"]) for st in strokes), default=0)
            if top > self.OVERLAP_MAX_LAYER:
                ok = False
                break
            if not changed:
                break
        else:
            ok = False                                       # equilibrium could not be reached

        if not ok:
            for sid, st in enumerate(strokes):
                st["layer"] = list(before[sid])
            return False

        used = sorted({l for st in strokes for l in st["layer"]})
        remap = {o: k for k, o in enumerate(used)}
        for st in strokes:
            st["layer"] = [remap[l] for l in st["layer"]]
        self.max_layer = max((max(st["layer"]) for st in strokes), default=0)
        # for the HUD: count the continuous raised regions as 'bridges'
        self.crossings = []
        for st in strokes:
            n = len(st["pts"])
            run = []
            for i in range(n + 1):
                if i < n and st["layer"][i] > 0:
                    run.append(st["pts"][i])
                elif run:
                    self.crossings.append((sum(p[0] for p in run) / len(run),
                                           sum(p[1] for p in run) / len(run)))
                    run = []
        return True

    @staticmethod
    def _overlap_run(upper, u_idx, lower, l_idx):
        """The continuous index range in which the upper road stays close to the lower road
        (+ a safety margin). The bridge ramp lies within this range."""
        nu = len(upper["pts"])
        nl = len(lower["pts"])
        same = upper is lower
        margin = Track.CROSS_RAMP

        def too_close(k):
            px, py = upper["pts"][k]
            need = upper["want"][k]
            for j in range(nl):
                if same:
                    d = abs(j - k)
                    if upper["closed"]:
                        d = min(d, nu - d)
                    # Its own neighbourhood does not count as 'another road': samples a road-width ahead /
                    # behind are naturally close.
                    own = int((need + lower["want"][j] + 26) / SAMPLE_SPACING) + 3
                    if d < own:
                        continue
                clearance = need + lower["want"][j] + 26
                if (px - lower["pts"][j][0]) ** 2 + (py - lower["pts"][j][1]) ** 2 < clearance ** 2:
                    return True
            return False

        # Upper limit of the walk: at most twice the distance needed for the two roads to separate
        # from each other, in samples, from the crossing. So that in squeezed (spiral) roads every
        # sample does not come out 'close' and turn the whole road into an overpass.
        max_walk = int(2.0 * (upper["want"][u_idx] + lower["want"][l_idx] + 26)
                       / SAMPLE_SPACING) + 2 * margin
        run = {u_idx}
        for direction in (1, -1):
            k = u_idx
            for _ in range(min(nu, max_walk)):
                k += direction
                if upper["closed"]:
                    k %= nu
                elif not (0 <= k < nu):
                    break
                if not too_close(k):
                    break
                run.add(k)
        # a few more samples so the ramp ends smoothly
        out = set(run)
        for k in run:
            for d in range(-margin, margin + 1):
                j = k + d
                if upper["closed"]:
                    out.add(j % nu)
                elif 0 <= j < nu:
                    out.add(j)
        return out

    # -- walls -------------------------------------------------------
    def _offsets(self, st, strokes, junctions):
        """Generates the inner / outer edge points for a stroke (without folding)."""
        pts, want, closed = st["pts"], st["want"], st["closed"]
        n = len(pts)
        radii = self.curvature_radius(pts, closed)

        normals = []
        for i in range(n):
            if closed:
                a, c = pts[i - 1], pts[(i + 1) % n]
            else:
                a, c = pts[max(0, i - 1)], pts[min(n - 1, i + 1)]
            tx, ty = c[0] - a[0], c[1] - a[1]
            tl = max(0.001, math.hypot(tx, ty))
            normals.append((-ty / tl, tx / tl))

        jpts = [j["pos"] for j in junctions]
        sid = next(k for k, s in enumerate(strokes) if s is st)

        # Junctions connecting this stroke to other strokes: (own idx, other stroke, other idx)
        links = []
        for j in junctions:
            if j["a"][0] == sid:
                links.append((j["a"][1], j["b"][0], j["b"][1]))
            if j["b"][0] == sid:
                links.append((j["b"][1], j["a"][0], j["a"][1]))
        LINK_ZONE = 8            # up to ~190 px from a junction the two roads count as intertwined

        def idx_gap(stroke, x, y):
            d = abs(x - y)
            if stroke["closed"]:
                d = min(d, len(stroke["pts"]) - d)
            return d

        def linked(i, osid, oidx):
            for (ia, tid, ib) in links:
                if tid == osid and idx_gap(st, i, ia) <= LINK_ZONE \
                        and idx_gap(strokes[osid], oidx, ib) <= LINK_ZONE:
                    return True
            return False

        def near_junction(p, i):
            r = want[i] * 1.6 + 24
            return any(math.hypot(p[0] - q[0], p[1] - q[1]) < r for q in jpts)

        # Distance to other road pieces on the same layer (so the arms do not collide).
        # Different layers (bridge) and the vicinity of junctions are excluded.
        others = []
        for osid, other in enumerate(strokes):
            for idx, q in enumerate(other["pts"]):
                others.append((q[0], q[1], other["layer"][idx], other is st, idx, osid))

        skip = max(6, int(max(want) * 2.5 / SAMPLE_SPACING) + 3)
        cap = []
        for i in range(n):
            local_r = min(radii[(i + d) % n] for d in (-2, -1, 0, 1, 2)
                          if closed or 0 <= i + d < n)
            limit = local_r * 0.92
            arm = 1e9
            if not near_junction(pts[i], i):
                for (qx, qy, qlayer, same, idx, osid) in others:
                    if qlayer != st["layer"][i]:
                        continue                   # bridge: lower / upper may freely be close
                    if same:
                        d = abs(idx - i)
                        if closed:
                            d = min(d, n - d)
                        if d < skip:
                            continue
                    elif links and linked(i, osid, idx):
                        continue                   # roads connected to each other: junction region
                    dd = math.hypot(pts[i][0] - qx, pts[i][1] - qy)
                    if dd < arm:
                        arm = dd
            cap.append(max(10.0, min(want[i], limit, arm * 0.45)))

        half = list(cap)
        for _ in range(2):
            for i in range(n):
                half[i] = min(half[i], half[i - 1] + self.MAX_WIDTH_STEP)
            for i in range(n - 1, -1, -1):
                half[i] = min(half[i], half[(i + 1) % n] + self.MAX_WIDTH_STEP)
        for _ in range(3):
            half = [(half[i - 1] + 2 * half[i] + half[(i + 1) % n]) / 4 for i in range(n)]
            half = [min(half[i], cap[i]) for i in range(n)]

        def build_edges(hw):
            inner = [(pts[i][0] + normals[i][0] * hw[i],
                      pts[i][1] + normals[i][1] * hw[i]) for i in range(n)]
            outer = [(pts[i][0] - normals[i][0] * hw[i],
                      pts[i][1] - normals[i][1] * hw[i]) for i in range(n)]
            return inner, outer

        inner, outer = build_edges(half)
        for _ in range(80):
            bad = self.find_crossings(inner, outer, closed, st["layer"])
            if not bad:
                break
            affected = set()
            for i in bad:
                for d in range(-4, 5):
                    k = i + d
                    affected.add(k % n if closed else max(0, min(n - 1, k)))
            for j in affected:
                half[j] = max(3.0, half[j] * 0.85)
            half = [(half[i - 1] + 2 * half[i] + half[(i + 1) % n]) / 4
                    if i in affected else half[i] for i in range(n)]
            inner, outer = build_edges(half)

        st["normals"] = normals
        st["cap"] = cap
        st["half"] = half
        return inner, outer

    @staticmethod
    def _edges_from_half(st, half):
        pts, normals = st["pts"], st["normals"]
        n = len(pts)
        inner = [(pts[i][0] + normals[i][0] * half[i],
                  pts[i][1] + normals[i][1] * half[i]) for i in range(n)]
        outer = [(pts[i][0] - normals[i][0] * half[i],
                  pts[i][1] - normals[i][1] * half[i]) for i in range(n)]
        return inner, outer

    def _build_corridor_grid(self, strokes):
        """Puts the centre samples of every stroke into a grid (position, half width,
        layer, stroke id). Used to find out whether a wall lies inside ANOTHER road."""
        cell = 100         # >= widest half width*1.15+3 (95) -> +-1 neighbouring cell is enough
        grid = {}
        for sid, st in enumerate(strokes):
            pts = st["pts"]
            n = len(pts)
            for i, p in enumerate(pts):
                inward = None
                if not st["closed"] and (i == 0 or i == n - 1):
                    # End of an open road: the corridor only extends towards the INSIDE of the road.
                    # Otherwise the circle at the end also erases the opposite wall of the road it connects to.
                    q = pts[1] if i == 0 else pts[n - 2]
                    dx, dy = q[0] - p[0], q[1] - p[1]
                    dl = max(1e-6, math.hypot(dx, dy))
                    inward = (dx / dl, dy / dl)
                key = (int(p[0] // cell), int(p[1] // cell))
                grid.setdefault(key, []).append((p[0], p[1], st["half"][i],
                                                 st["layer"][i], sid, inward))

                # Insert virtual points between long segments (sample spacing > 1.4x, e.g. the first segment
                # snapped onto a junction ~37 px): otherwise the space between two samples counts as
                # 'outside the road' and the wall pieces there are left undeleted.
                if closed_or_next(st, i, n):
                    q = pts[(i + 1) % n]
                    L = math.hypot(q[0] - p[0], q[1] - p[1])
                    if L > 1.4 * SAMPLE_SPACING:
                        k = max(2, int(L / 8.0))
                        h0, h1 = st["half"][i], st["half"][(i + 1) % n]
                        for s in range(1, k):
                            f = s / k
                            x = p[0] + (q[0] - p[0]) * f
                            y = p[1] + (q[1] - p[1]) * f
                            layer = st["layer"][i] if f < 0.5 else st["layer"][(i + 1) % n]
                            grid.setdefault((int(x // cell), int(y // cell)), []).append(
                                (x, y, h0 + (h1 - h0) * f, layer, sid, None))
        return cell, grid

    @staticmethod
    def _inside_other_road(corridor, x, y, layer, own_sid, mul=None, add=None):
        """Is the point inside the drivable area of ANOTHER road on the same layer?
        If so, the wall there is removed: the junction mouth opens, merging roads do not
        build walls inside each other."""
        cell, grid = corridor
        if mul is None:
            mul = Track.CORRIDOR_MUL
        if add is None:
            add = Track.CORRIDOR_ADD
        cx, cy = int(x // cell), int(y // cell)
        for gx in range(cx - 1, cx + 2):
            for gy in range(cy - 1, cy + 2):
                for (qx, qy, qhalf, qlayer, qsid, inward) in grid.get((gx, gy), ()):
                    if qsid == own_sid or qlayer != layer:
                        continue
                    if inward is not None and \
                            (x - qx) * inward[0] + (y - qy) * inward[1] < 0.0:
                        continue                # BEHIND the end of the road is not a corridor
                    if (x - qx) ** 2 + (y - qy) ** 2 < (qhalf * mul + add) ** 2:
                        return True
        return False

    def _wall_pieces(self, corridor, st, sid, i, a, b, jpts, dropped_log=None, fine=False):
        """Splits a wall segment into pieces and evaluates each separately;
        pieces that lie inside another road are dropped, the rest are merged.
        fine=True: fine 2 px splitting at decision boundaries (for leak sealing);
        otherwise ~6 px (fast, for fold safety)."""
        length = math.hypot(b[0] - a[0], b[1] - a[1])
        k = max(1, int(length / 6.0))

        def lerp(f):
            return (a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f)

        # coarse pieces: (start_f, end_f, to_be_deleted)
        cells = []
        for s_ in range(k):
            f0, f1 = s_ / k, (s_ + 1) / k
            cells.append((f0, f1, self._wall_dropped(corridor, st, sid, i, jpts,
                                                     (lerp(f0), lerp(f1)))))

        if fine:
            refined = []
            for idx, (f0, f1, drop) in enumerate(cells):
                # if the decision differs from its neighbours it is on a boundary -> split into 3
                prev_d = cells[idx - 1][2] if idx > 0 else drop
                next_d = cells[idx + 1][2] if idx + 1 < len(cells) else drop
                if drop == prev_d == next_d:
                    refined.append((f0, f1, drop))
                    continue
                for q in range(3):
                    g0 = f0 + (f1 - f0) * q / 3.0
                    g1 = f0 + (f1 - f0) * (q + 1) / 3.0
                    refined.append((g0, g1, self._wall_dropped(
                        corridor, st, sid, i, jpts, (lerp(g0), lerp(g1)))))
            cells = refined

        pieces = []
        start = None
        for f0, f1, drop in cells:
            if drop:
                if dropped_log is not None:
                    dropped_log.append((lerp(f0), lerp(f1)))
                if start is not None:
                    pieces.append((lerp(start), lerp(f0)))
                    start = None
            elif start is None:
                start = f0
        if start is not None:
            pieces.append((lerp(start), b))
        return pieces

    def _wall_dropped(self, corridor, st, sid, i, jpts, wall=None):
        """Should this WALL be deleted (junction mouth / lying inside another road)?

        Important: the test is made at the wall's own position, not the centre line.
        Otherwise walls whose centre is outside but whose body goes into another road
        would remain standing and cut that road's walls."""
        if wall is None:
            px, py = st["pts"][i]
        else:
            px = (wall[0][0] + wall[1][0]) / 2.0
            py = (wall[0][1] + wall[1][1]) / 2.0
        # Note: there used to be a rule 'every wall near a junction is deleted'. It also deleted the
        # main road's wall on the OPPOSITE side of the junction and let cars leak outside. Now only
        # the pieces that lie inside another road are deleted.
        return self._inside_other_road(corridor, px, py, st["layer"][i], sid)

    def _global_safety(self, strokes, junctions):
        """Removes folding BETWEEN strokes: if two walls on the same layer intersect, the roads are
        narrowed gradually in that region. Walls at junction mouths are not taken into account
        because they will be deleted anyway."""
        jpts = [j["pos"] for j in junctions]
        for _ in range(40):
            corridor = self._build_corridor_grid(strokes)
            tagged = []
            for sid, st in enumerate(strokes):
                n = len(st["pts"])
                last = n if st["closed"] else n - 1
                for i in range(last):
                    j = (i + 1) % n
                    for loop in (st["inner"], st["outer"]):
                        for (pa, pb) in self._wall_pieces(corridor, st, sid, i,
                                                          loop[i], loop[j], jpts):
                            tagged.append((pa, pb, st["layer"][i], sid, i))
                if not st["closed"]:
                    for end in (0, n - 1):
                        p_ = st["pts"][end]
                        if any(math.hypot(p_[0] - q[0], p_[1] - q[1]) < 1e-6 for q in jpts):
                            continue
                        tagged.append((st["inner"][end], st["outer"][end],
                                       st["layer"][end], sid, end))

            grid = WallGrid([], cell=60)
            buckets = {}
            for k, w in enumerate(tagged):
                for c in grid._cells(w[0], w[1]):
                    buckets.setdefault(c, []).append(k)

            bad = {}
            checked = set()
            for members in buckets.values():
                m = len(members)
                for a in range(m):
                    k1 = members[a]
                    w1 = tagged[k1]
                    for b in range(a + 1, m):
                        k2 = members[b]
                        if (k1, k2) in checked:
                            continue
                        checked.add((k1, k2))
                        w2 = tagged[k2]
                        if w1[2] != w2[2]:
                            continue                  # different layer: bridge, no problem
                        if w1[3] == w2[3]:
                            n = len(strokes[w1[3]]["pts"])
                            d = abs(w1[4] - w2[4])
                            if strokes[w1[3]]["closed"]:
                                d = min(d, n - d)
                            if d <= 1:
                                continue
                        if _seg_cross_strict(w1[0], w1[1], w2[0], w2[1]):
                            bad.setdefault(w1[3], set()).add(w1[4])
                            bad.setdefault(w2[3], set()).add(w2[4])

            if not bad:
                return True

            for sid, idxs in bad.items():
                st = strokes[sid]
                n = len(st["pts"])
                half = st["half"]
                affected = set()
                for i in idxs:
                    for d in range(-3, 4):
                        k = i + d
                        affected.add(k % n if st["closed"] else max(0, min(n - 1, k)))
                for k in affected:
                    half[k] = max(3.0, half[k] * 0.82)
                st["half"] = [(half[i - 1] + 2 * half[i] + half[(i + 1) % n]) / 4
                              if i in affected else half[i] for i in range(n)]
                st["inner"], st["outer"] = self._edges_from_half(st, st["half"])
        return False

    def _build_walls(self, strokes, junctions):
        self.walls = []
        self.edges = []
        self.sealed_pieces = 0
        jpts = [j["pos"] for j in junctions]

        for st in strokes:
            inner, outer = self._offsets(st, strokes, junctions)
            st["inner"], st["outer"] = inner, outer

        # remove the folding between strokes
        self._global_safety(strokes, junctions)

        corridor = self._build_corridor_grid(strokes)
        for sid, st in enumerate(strokes):
            inner, outer = st["inner"], st["outer"]
            n = len(st["pts"])
            closed = st["closed"]
            last = n if closed else n - 1
            self.edges.append((inner, outer, st["layer"], closed))

            for i in range(last):
                j = (i + 1) % n
                # On a segment where the layer changes (ramp) the wall exists on both layers:
                # a car changing layer right on the ramp cannot leak through the wall.
                layers_here = {st["layer"][i], st["layer"][j]}
                for loop in (inner, outer):
                    dropped = []
                    for (pa, pb) in self._wall_pieces(corridor, st, sid, i,
                                                      loop[i], loop[j], jpts, dropped,
                                                      fine=True):
                        for layer in layers_here:
                            self.walls.append((pa, pb, layer))   # junction mouth / inside another road was trimmed
                    # Pieces deleted by the generous threshold are closed up again if they are not actually inside
                    # another road's DRIVABLE area (a car could exit there): leak prevention.
                    for (pa, pb) in dropped:
                        mx, my = (pa[0] + pb[0]) / 2.0, (pa[1] + pb[1]) / 2.0
                        for layer in layers_here:
                            if not self._inside_other_road(corridor, mx, my, layer, sid,
                                                           mul=self.SEAL_MUL, add=0.0):
                                self.walls.append((pa, pb, layer))
                                self.sealed_pieces += 1

            if not closed:
                # an end not attached to a junction = dead end, close it with a wall
                for end in (0, n - 1):
                    p = st["pts"][end]
                    if any(math.hypot(p[0] - q[0], p[1] - q[1]) < 1e-6 for q in jpts):
                        continue
                    self.walls.append((inner[end], outer[end], st["layer"][end]))

        self.wall_grid = WallGrid(self.walls)
        self._build_wall_arrays()

    # -- route graph --------------------------------------------------
    def _build_route(self, strokes, junctions):
        """Builds a directed graph over the sample points and computes the
        'distance remaining to the finish' for every sample."""
        index = {}
        nodes = []
        for sid, st in enumerate(strokes):
            for i, p in enumerate(st["pts"]):
                index[(sid, i)] = len(nodes)
                nodes.append((sid, i, p))

        goal = len(nodes)                      # virtual finish node
        adj_rev = [[] for _ in range(goal + 1)]   # reverse edges (Dijkstra from goal)

        def add(u, v, w):
            adj_rev[v].append((u, w))

        main = strokes[0]
        nmain = len(main["pts"])
        for i in range(nmain):
            a = index[(0, i)]
            if i == nmain - 1:
                w = math.hypot(main["pts"][0][0] - main["pts"][i][0],
                               main["pts"][0][1] - main["pts"][i][1])
                add(a, goal, w)                 # cut the loop at the finish line
            else:
                b = index[(0, i + 1)]
                w = math.hypot(main["pts"][i + 1][0] - main["pts"][i][0],
                               main["pts"][i + 1][1] - main["pts"][i][1])
                add(a, b, w)                    # main circuit is ONE-WAY (forward)

        for sid, st in enumerate(strokes):
            if sid == 0:
                continue
            n = len(st["pts"])
            last = n if st["closed"] else n - 1
            for i in range(last):
                a, b = index[(sid, i)], index[(sid, (i + 1) % n)]
                w = math.hypot(st["pts"][(i + 1) % n][0] - st["pts"][i][0],
                               st["pts"][(i + 1) % n][1] - st["pts"][i][1])
                add(a, b, w)
                add(b, a, w)                    # side roads are two-way

        for j in junctions:                     # zero-cost link at a junction
            a, b = index[j["a"]], index[j["b"]]
            add(a, b, 0.0)
            add(b, a, 0.0)

        INF = float("inf")
        dist = [INF] * (goal + 1)
        next_hop = [None] * (goal + 1)     # NEXT node on the route: (node, edge weight)
        dist[goal] = 0.0
        pq = [(0.0, goal)]
        while pq:
            d, u = heapq.heappop(pq)
            if d > dist[u]:
                continue
            for v, w in adj_rev[u]:
                nd = d + w
                if nd < dist[v]:
                    dist[v] = nd
                    next_hop[v] = (u, w)
                    heapq.heappush(pq, (nd, v))

        self.lap_length = dist[index[(0, 0)]]
        if not (self.lap_length < INF and self.lap_length > 1.0):
            return False

        samples = []
        for sid, st in enumerate(strokes):
            n = len(st["pts"])
            for i, p in enumerate(st["pts"]):
                nxt = st["pts"][(i + 1) % n] if (st["closed"] or i < n - 1) else st["pts"][i]
                prv = st["pts"][i - 1] if (st["closed"] or i > 0) else st["pts"][i]
                tx, ty = nxt[0] - prv[0], nxt[1] - prv[1]
                tl = max(0.001, math.hypot(tx, ty))
                d = dist[index[(sid, i)]]
                if d == INF:
                    d = self.lap_length * 3      # unreachable region
                samples.append((p[0], p[1], tx / tl, ty / tl, d, st["layer"][i], sid, i))
        self.route = RouteField(samples, {sid: (len(st["pts"]), st["closed"])
                                          for sid, st in enumerate(strokes)})

        # Look-ahead target: the point LOOKAHEAD_SAMPLES steps ahead ALONG THE ROUTE.
        # At the end of a road the target does not lock onto the end; it moves on to the road that
        # continues from the junction, points off the road if in a dead end, and wraps to the start
        # at the finish line.
        self.look_target = {}
        for sid, st in enumerate(strokes):
            for i, p in enumerate(st["pts"]):
                node = index[(sid, i)]
                hops = 0
                guard = 0
                while hops < LOOKAHEAD_SAMPLES and guard < 4 * LOOKAHEAD_SAMPLES + 8:
                    guard += 1
                    step = next_hop[node]
                    if step is None:
                        break
                    nn, w = step
                    if nn == goal:
                        nn = index[(0, 0)]          # lap finished: wrap to the start
                    node = nn
                    if w > 1e-9:
                        hops += 1                   # a zero-cost junction crossing does not count as a step
                s2, i2, q = nodes[node]
                self.look_target[(sid, i)] = q

        self.start_pos = main["pts"][0]
        dx = main["pts"][1][0] - main["pts"][0][0]
        dy = main["pts"][1][1] - main["pts"][0][1]
        self.start_angle = math.degrees(math.atan2(dy, dx))
        self.finish_line = (main["inner"][0], main["outer"][0])
        return True

    # -- sensor rays (numpy) ----------------------------------------
    def _build_wall_arrays(self):
        """Puts the walls into numpy arrays per layer (for the sensor rays).
        Columns: start (x, y), direction vector (ex, ey) and bounding box."""
        by_layer = {}
        for (a, b, layer) in self.walls:
            by_layer.setdefault(layer, []).append((a[0], a[1], b[0] - a[0], b[1] - a[1]))
        self._wall_arrays = {}
        for layer, rows in by_layer.items():
            arr = np.array(rows, dtype=float)
            x0, y0, ex, ey = arr[:, 0], arr[:, 1], arr[:, 2], arr[:, 3]
            x1, y1 = x0 + ex, y0 + ey
            self._wall_arrays[layer] = (x0, y0, ex, ey,
                                        np.minimum(x0, x1), np.maximum(x0, x1),
                                        np.minimum(y0, y1), np.maximum(y0, y1))

    def cast_rays(self, ox, oy, angles_rad, layer, max_range):
        """Casts rays from (ox, oy) at the given angles (radians); for every ray returns the distance
        to the nearest wall ON THE SAME LAYER (max_range if none). The intersection formula is the
        same as line_intersection; all ray x wall pairs are computed in one go."""
        n_rays = len(angles_rad)
        arrs = self._wall_arrays.get(layer)
        if arrs is None:
            return [max_range] * n_rays
        x0, y0, ex, ey, xmin, xmax, ymin, ymax = arrs
        near = ((xmax >= ox - max_range) & (xmin <= ox + max_range) &
                (ymax >= oy - max_range) & (ymin <= oy + max_range))
        if not near.any():
            return [max_range] * n_rays
        if not near.all():
            x0, y0, ex, ey = x0[near], y0[near], ex[near], ey[near]
        dx = np.cos(angles_rad) * max_range
        dy = np.sin(angles_rad) * max_range
        tx = ox - x0                                    # (M,)
        ty = oy - y0
        with np.errstate(divide="ignore", invalid="ignore"):
            den = ey[None, :] * dx[:, None] - ex[None, :] * dy[:, None]          # (S, M)
            ua = (ex * ty - ey * tx)[None, :] / den
            ub = (dx[:, None] * ty[None, :] - dy[:, None] * tx[None, :]) / den
            hit = (ua >= 0.0) & (ua <= 1.0) & (ub >= 0.0) & (ub <= 1.0)         # nan -> False
        dist = np.where(hit, ua * max_range, max_range)
        return dist.min(axis=1).tolist()

    def lookahead_point(self, sid, idx, forward=True):
        """Target point ahead on the route (towards the finish). `forward` is kept for the old
        signature; the target is always determined relative to the ROUTE."""
        q = self.look_target.get((sid, idx))
        if q is not None:
            return q
        return self.strokes[sid]["pts"][idx]

    # ------------------------------------------------------------------
    # Track generation
    # ------------------------------------------------------------------
    @staticmethod
    def level_params(level):
        """Difficulty keeps increasing with the level (it used to saturate at level 11):
        the road narrows, the number / severity of curves grows, sharp turns (hairpins)
        appear, then bridges, forking roads and dead ends are added / multiplied."""
        level = max(0, int(level))
        if level <= 11:
            half = 46.0 - 2.0 * level                       # 46 -> 24
        else:
            half = 24.0 - 0.25 * (level - 11)               # 24 -> 20 (at level 27)
        return {
            "half_width": max(20.0, half),
            "harmonics": min(7, 2 + level // 2),
            "amplitude": min(0.46, 0.08 + 0.022 * level),
            "width_var": min(0.38, 0.035 * level),
            # narrowest corner radius (px) allowed after this level
            "curve_floor": max(23.0, 28.0 - 0.4 * max(0, level - 12)),
            "kinks": 0 if level < 12 else min(4, 1 + (level - 12) // 5),
            "crossings": 1 if level >= 5 else 0,
            # a figure-8 (bridge) and a branching oval are not combined on the same track; they alternate.
            "figure8_prob": 1.0 if level in (5, 6) else (0.4 if level >= 7 else 0.0),
            "branches": min(4, (level - 6) // 2 + 1) if level >= 7 else 0,
            "dead_ends": min(3, (level - 8) // 2 + 1) if level >= 8 else 0,
        }

    def generate_track(self, level=0):
        """Generates an OVAL track suited to a 16:9 screen; it gets harder as the level rises."""
        p = self.level_params(level)
        min_ok = 18.0            # car radius 7 + sensor margin: a road narrower than this cannot be driven
        best = None

        def score():
            return (self.folds + self.junction_mismatch + self.drive_issues,
                    max(0.0, min_ok - self.min_half))

        def acceptable():
            return (self.folds == 0 and self.junction_mismatch == 0
                    and self.drive_issues == 0 and self.min_half >= min_ok)

        variants = [p,
                    dict(p, dead_ends=max(0, p["dead_ends"] - 1)),
                    dict(p, branches=max(0, p["branches"] - 1), dead_ends=0),
                    dict(p, branches=0, dead_ends=0)]
        for vi, variant in enumerate(variants):
            for attempt in range(6 if vi == 0 else 3):
                fig8 = random.random() < variant.get("figure8_prob", 0.0)
                strokes = self._generate_strokes(variant, figure8=fig8)
                if not self.build_from_strokes(strokes, curve_floor=p.get("curve_floor", 28.0)):
                    continue
                if acceptable():
                    self.level = level
                    return True
                s = score()
                if best is None or s < best[0]:
                    best = (s, strokes)
        if best is not None:
            self.build_from_strokes(best[1], curve_floor=p.get("curve_floor", 28.0))
        self.level = level
        return True

    def _generate_strokes(self, p, figure8=False):
        cx, cy = self.width / 2, self.height / 2
        rx, ry = cx - 170, cy - 140
        if p.get("branches") or p.get("dead_ends"):
            rx, ry = rx * 0.9, ry * 0.88      # make room for side roads in the inner region
        n = 76
        ts = [2 * math.pi * i / n for i in range(n)]

        if figure8:
            # in a figure-8: it crosses itself -> the overpass forms automatically
            twist = random.uniform(0.75, 1.0)
            # As the level rises the arms of the 8 wobble (sharper and more irregular curves).
            wob = min(0.16, max(0.0, 0.012 * (p["harmonics"] - 3) + 0.006 * max(0, p["kinks"] * 2)
                                + 0.05 * min(1.0, p["amplitude"] / 0.46)))
            if p["amplitude"] < 0.2:
                wob = 0.0
            kx, ky = random.choice([3, 4, 5]), random.choice([3, 4, 5])
            fx, fy = random.uniform(0, 2 * math.pi), random.uniform(0, 2 * math.pi)
            pts = [(cx + rx * math.sin(t) * 1.0 + rx * wob * math.sin(kx * t + fx),
                    cy + ry * math.sin(t) * math.cos(t) * 2 * twist
                    + ry * wob * 1.3 * math.sin(ky * t + fy)) for t in ts]
            pts = [(min(self.width - 90, max(90, x)), min(self.height - 90, max(90, y)))
                   for x, y in pts]
            if random.random() < 0.5:
                pts = [(x, cy + (cy - y)) for x, y in pts]
        else:
            # Random harmonics: a different shape every time (not 4 fixed variants)
            ks = random.sample(range(2, 9), p["harmonics"])
            weights = [random.uniform(0.55, 1.0) / math.sqrt(k) for k in ks]
            tot = sum(weights)
            comps = [(k, p["amplitude"] * w / tot, random.uniform(0, 2 * math.pi))
                     for k, w in zip(ks, weights)]
            # Sharp turns: a radial dip / bump over a narrow angular width (hairpin-like)
            kinks = []
            for _ in range(p.get("kinks", 0)):
                kinks.append((random.uniform(0, 2 * math.pi), random.uniform(0.10, 0.17),
                              random.choice([-1.0, 1.0]) * random.uniform(0.14, 0.24)))

            def kink_sum(t):
                tot = 0.0
                for c, w, a in kinks:
                    d = (t - c + math.pi) % (2 * math.pi) - math.pi
                    tot += a * math.exp(-(d / w) ** 2)
                return tot

            rs = [max(0.45, 1.0 + sum(a * math.sin(k * t + ph) for k, a, ph in comps)
                      + kink_sum(t)) for t in ts]
            rmax = max(rs)
            pts = [(cx + rx * (r / rmax) * math.cos(t), cy + ry * (r / rmax) * math.sin(t))
                   for r, t in zip(rs, ts)]

        ph1, ph2 = random.uniform(0, 2 * math.pi), random.uniform(0, 2 * math.pi)
        widths = [max(20.0, p["half_width"] * (1.0 + p["width_var"] *
                  (0.6 * math.sin(2 * t + ph1) + 0.4 * math.sin(3 * t + ph2))))
                  for t in ts]

        radii = self.curvature_radius(pts)
        cands = range(n)
        if figure8:
            # the crossing (bridge) is in the centre: the start / finish line must not be on the bridge
            far = [i for i in range(n)
                   if math.hypot(pts[i][0] - cx, pts[i][1] - cy) > 0.45 * rx]
            cands = far or range(n)
        start = max(cands, key=lambda i: min(radii[(i + d) % n] for d in range(-4, 5)))
        pts = pts[start:] + pts[:start]
        widths = widths[start:] + widths[:start]

        strokes = [{"points": pts, "widths": widths, "closed": True}]
        if figure8:
            p = dict(p, branches=0)        # figure-8: the crossing is already a bridge, only dead ends are added

        def normal_at(i):
            a, b = pts[(i - 1) % n], pts[(i + 1) % n]
            tx, ty = b[0] - a[0], b[1] - a[1]
            tl = max(1e-6, math.hypot(tx, ty))
            return (-ty / tl, tx / tl)

        def inward_sign(i):
            """Sign of the normal facing the inside of the track."""
            nx, ny = normal_at(i)
            return 1.0 if (cx - pts[i][0]) * nx + (cy - pts[i][1]) * ny > 0 else -1.0

        used = []           # index ranges already used (so they do not overlap)

        def clear_of_all(new_pts, clearance, skip_head=1):
            """Is the new arm far enough from the existing roads (except its connected end)?"""
            for si, s in enumerate(strokes):
                for q in s["points"]:
                    for k, pnt in enumerate(new_pts):
                        if k < skip_head and si == 0:
                            continue      # the end point touching the main road is normal
                        if math.hypot(pnt[0] - q[0], pnt[1] - q[1]) < clearance:
                            # the immediate surroundings of the connection end are free
                            if k < skip_head + 2 and si == 0:
                                continue
                            return False
            return True

        def free_range(span):
            """Choose a free range for the branch / dead end. The surroundings of the start-finish line
            (index 0) are FORBIDDEN: if a branch is placed there a car could finish the lap with a
            small U-turn across the line (almost the whole lap would be skipped)."""
            margin = 8
            hi = n - span - margin
            if hi <= margin:
                return None
            for _ in range(60):
                i = random.randrange(margin, hi)
                if figure8:
                    # bridge in the centre: a junction must not coincide with the bridge ramp
                    if any(math.hypot(pts[(i + k) % n][0] - cx, pts[(i + k) % n][1] - cy) < 0.6 * rx
                           for k in range(0, span + 1)):
                        continue
                if all(not (i - 4 <= u < i + span + 4 or
                            u - 4 <= i < u + span + 4) for u in used):
                    used.extend(range(i, i + span))
                    return i
            return None

        # Forking / merging road: create a second route by offsetting a section of the main
        # road inwards. Since the ends touch the main road they become junctions.
        for _ in range(p["branches"]):
            span = random.randint(max(6, n // 10), max(8, n // 6))
            i = free_range(span)
            if i is None:
                break
            bw = max(20.0, p["half_width"] * random.uniform(0.7, 0.95))
            push = (widths[i % n] + bw) * random.uniform(1.7, 2.3)
            # Fork profile: at the ends it diverges at a FIXED ANGLE (short ramp), in the middle it
            # runs fully offset. No long shallow-angle parallel region forms.
            ramp = max(2, int(110.0 / SAMPLE_SPACING))

            def make_side(flip):
                out = []
                for k in range(span):
                    idx = (i + k) % n
                    edge = min(k, span - 1 - k)
                    s_ = min(1.0, edge / ramp)
                    nx, ny = normal_at(idx)
                    sg = inward_sign(idx) * flip
                    off = push * s_
                    out.append((pts[idx][0] + nx * sg * off, pts[idx][1] + ny * sg * off))
                return out

            placed = False
            for flip in (1.0, -1.0):        # if the inner side fails, try the outer side
                sub = make_side(flip)
                if not all(60 < q[0] < self.width - 60 and 60 < q[1] < self.height - 60
                           for q in sub):
                    continue                # must not spill off the screen
                # Only the MIDDLE section running parallel to the main road is checked;
                # it is natural for the fork ramp to be close to the main road.
                body = sub[ramp + 1:len(sub) - ramp - 1]
                if body and not clear_of_all(body, clearance=bw + p["half_width"] + 14,
                                             skip_head=0):
                    continue
                strokes.append({"points": sub, "width": bw, "closed": False})
                placed = True
                break
            if not placed:
                continue

        # Dead end: a short arm leaving the main road inwards that goes nowhere
        for _ in range(p["dead_ends"]):
            span = 5
            i = free_range(span)
            if i is None:
                break
            dw = max(20.0, p["half_width"] * random.uniform(0.6, 0.85))
            nx, ny = normal_at(i)
            sg = inward_sign(i)
            L = random.uniform(130, 210)
            placed = False
            for attempt in range(8):
                LL = L * (1.0 - 0.1 * attempt)
                bend_dir = random.choice([-1, 1])
                sgn = sg * (1.0 if attempt % 2 == 0 else -1.0)   # try both sides
                spur = [pts[i]]
                for k in (0.35, 0.7, 1.0):
                    bend = math.sin(k * 2.2) * 40 * bend_dir
                    tx, ty = -ny * sgn, nx * sgn
                    spur.append((pts[i][0] + nx * sgn * LL * k + tx * bend,
                                 pts[i][1] + ny * sgn * LL * k + ty * bend))
                if not all(60 < q[0] < self.width - 60 and 60 < q[1] < self.height - 60
                           for q in spur):
                    continue
                # the body of the arm must not enter another road
                if clear_of_all(spur, clearance=dw + p["half_width"] + 22, skip_head=1):
                    strokes.append({"points": spur, "width": dw, "closed": False})
                    placed = True
                    break
            if not placed:
                continue

        return strokes

    # ------------------------------------------------------------------
    def add_skidmark(self, p1, p2, layer=0):
        """The skid-mark effect was removed; left empty so old calls do not break."""
        return

    def _build_wall_visuals(self):
        """Chains the walls end to end and smooths them with Chaikin. FOR DRAWING ONLY:
        collision / sensors / route keep using the same (coarse) walls, so physics and
        leak checks do not change. Sharp teeth and corner chips at junction mouths are
        visually rounded."""
        key = lambda p: (round(p[0], 1), round(p[1], 1))
        by_layer = {}
        for w in self.walls:
            by_layer.setdefault(w[2], []).append(w)
        self._wall_lines = []          # (layer, points, is_closed)
        for layer, ws in by_layer.items():
            adj = {}
            for i, (a, b, _) in enumerate(ws):
                adj.setdefault(key(a), []).append(i)
                adj.setdefault(key(b), []).append(i)
            used = set()
            for i0 in range(len(ws)):
                if i0 in used:
                    continue
                used.add(i0)
                a0, b0, _ = ws[i0]
                chain = [a0, b0]
                # extend forward
                for direction in (1, 0):
                    while True:
                        end = chain[-1] if direction == 1 else chain[0]
                        cand = [j for j in adj.get(key(end), []) if j not in used]
                        # only advance at points where exactly 2 walls meet (no branching)
                        if len(adj.get(key(end), [])) != 2 or not cand:
                            break
                        j = cand[0]
                        used.add(j)
                        pa, pb, _ = ws[j]
                        nxt = pb if key(pa) == key(end) else pa
                        if direction == 1:
                            chain.append(nxt)
                        else:
                            chain.insert(0, nxt)
                closed = len(chain) > 3 and key(chain[0]) == key(chain[-1])
                if closed:
                    chain = chain[:-1]
                if not closed:
                    clen = sum(math.hypot(chain[k + 1][0] - chain[k][0],
                                          chain[k + 1][1] - chain[k][1])
                               for k in range(len(chain) - 1))
                    if clen < 26.0:
                        continue          # small wall remnant at a junction mouth: only removed from the DRAWING
                self._wall_lines.append([layer, chain, closed])

        # At a junction mouth, merge free chain ends that lie close together into a single point:
        # the walls of two roads used to cross each other and leave teeth / spikes.
        JOIN = 26.0
        ends = []                       # (chain idx, start(0)/end(-1), point)
        for ci, (lay, chain, closed) in enumerate(self._wall_lines):
            if closed or len(chain) < 2:
                continue
            ends.append((ci, 0, chain[0]))
            ends.append((ci, -1, chain[-1]))
        taken = set()
        corners = []                    # merged corner: (chain, end, chain, end, point)
        for x in range(len(ends)):
            if x in taken:
                continue
            ci, ei, p = ends[x]
            best, bd = None, JOIN
            for y in range(x + 1, len(ends)):
                if y in taken:
                    continue
                cj, ej, q = ends[y]
                if cj == ci or self._wall_lines[cj][0] != self._wall_lines[ci][0]:
                    continue
                d = math.hypot(p[0] - q[0], p[1] - q[1])
                if 0.5 < d < bd:            # means the same point is already connected
                    bd, best = d, y
            if best is None:
                continue
            taken.add(x)
            taken.add(best)
            cj, ej, q = ends[best]
            mid = ((p[0] + q[0]) / 2.0, (p[1] + q[1]) / 2.0)
            self._wall_lines[ci][1][ei] = mid
            self._wall_lines[cj][1][ej] = mid
            corners.append((ci, ei, cj, ej, mid))

        # CORNER ROUNDING: go back R px from the ends of the two joining chains and connect the
        # two points with a curve (quadratic Bezier) whose control point is the corner. This way the
        # walls of two roads join with a round curve instead of a sharp 'V'.
        ROUND_R = 15.0

        def point_back(chain, end_i, dist):
            """The point `dist` px inside from the chain end, and the index up to it."""
            if end_i == 0:
                seq = list(range(0, len(chain)))
            else:
                seq = list(range(len(chain) - 1, -1, -1))
            acc = 0.0
            for a, b in zip(seq, seq[1:]):
                seg = math.hypot(chain[b][0] - chain[a][0], chain[b][1] - chain[a][1])
                if acc + seg >= dist and seg > 1e-9:
                    f = (dist - acc) / seg
                    pt = (chain[a][0] + (chain[b][0] - chain[a][0]) * f,
                          chain[a][1] + (chain[b][1] - chain[a][1]) * f)
                    return pt, a, b
                acc += seg
            return None, None, None

        for (ci, ei, cj, ej, mid) in corners:
            A, B = self._wall_lines[ci][1], self._wall_lines[cj][1]
            pa, a0, a1 = point_back(A, 0 if ei == 0 else -1, ROUND_R)
            pb, b0, b1 = point_back(B, 0 if ej == 0 else -1, ROUND_R)
            if pa is None or pb is None:
                continue
            # trimming: drop the points at the end, put the rounding start point in their place
            if ei == 0:
                del A[0:a1]
                A.insert(0, pa)
            else:
                del A[a1 + 1:]
                A.append(pa)
            if ej == 0:
                del B[0:b1]
                B.insert(0, pb)
            else:
                del B[b1 + 1:]
                B.append(pb)
            arc = []
            for k in range(1, 6):
                t_ = k / 6.0
                arc.append(((1 - t_) ** 2 * pa[0] + 2 * (1 - t_) * t_ * mid[0] + t_ ** 2 * pb[0],
                            (1 - t_) ** 2 * pa[1] + 2 * (1 - t_) * t_ * mid[1] + t_ ** 2 * pb[1]))
            self._wall_lines.append([self._wall_lines[ci][0], [pa] + arc + [pb], False])

        # Then smooth (end points stay fixed: Chaikin preserves the ends of an open chain)
        for item in self._wall_lines:
            lay, chain, closed = item
            item[1] = self.smooth_points(chain, 2, closed) if len(chain) >= 3 else chain
        self._wall_lines = [tuple(it) for it in self._wall_lines]

    def _build_road_mask(self):
        """Draws the area covered by a bridge (upper layer) once and stores it as a mask.
        Used so that cars on the lower layer are not visible under the bridge."""
        self._deck_polys = []
        for inner, outer, layers, closed in self.edges:
            n = len(inner)
            last = n if closed else n - 1
            for i in range(last):
                if layers[i] < 1:
                    continue
                j = (i + 1) % n
                self._deck_polys.append(([inner[i], outer[i], outer[j], inner[j]], layers[i]))

    def on_deck(self, x, y, layer):
        """Is the point (x, y) under a bridge layer that is HIGHER than the given layer?"""
        for poly, lay in self._deck_polys:
            if lay <= layer:
                continue
            xs = [p[0] for p in poly]
            ys = [p[1] for p in poly]
            if x < min(xs) or x > max(xs) or y < min(ys) or y > max(ys):
                continue
            # point-in-polygon (quadrilateral) test
            inside = False
            k = len(poly) - 1
            for m in range(len(poly)):
                xi, yi = poly[m]
                xj, yj = poly[k]
                if ((yi > y) != (yj > y)) and (x < (xj - xi) * (y - yi) / (yj - yi + 1e-12) + xi):
                    inside = not inside
                k = m
            if inside:
                return True
        return False

    ROAD_COL = (32, 35, 42)
    BG_COL = (20, 22, 28)
    SUPER = 2                  # the cache is drawn 2x larger and scaled down (anti-aliasing)

    def _render_layer_cache(self):
        """Draws every layer ONCE at 2x resolution and shrinks it with smoothscale.
        Layer 0 is opaque (including the background); upper layers are transparent and are
        stored only as the rectangle they cover. This way the walls look smooth
        (anti-aliased) and only ready-made surfaces are blitted every frame."""
        S = self.SUPER
        W, H = self.width, self.height
        self._layer_cache = []
        for layer in range(self.max_layer + 1):
            if layer == 0:
                big = pygame.Surface((W * S, H * S))
                big.fill(self.BG_COL)
            else:
                big = pygame.Surface((W * S, H * S), pygame.SRCALPHA)
                big.fill(self.ROAD_COL + (0,))    # transparent but road-coloured: no black ring forms at the edge
            for inner, outer, layers, closed in self.edges:
                n = len(inner)
                last = n if closed else n - 1
                for i in range(last):
                    if layers[i] != layer:
                        continue
                    j = (i + 1) % n
                    poly = [(inner[i][0] * S, inner[i][1] * S), (outer[i][0] * S, outer[i][1] * S),
                            (outer[j][0] * S, outer[j][1] * S), (inner[j][0] * S, inner[j][1] * S)]
                    pygame.draw.polygon(big, self.ROAD_COL, poly)
                    pygame.draw.line(big, self.ROAD_COL, poly[3], poly[2], 2 * S)
            col = (180, 185, 200) if layer == 0 else (215, 220, 235)
            for lay, pts, closed in self._wall_lines:
                if lay != layer or len(pts) < 2:
                    continue
                sp = [(x * S, y * S) for x, y in pts]
                pygame.draw.lines(big, col, closed, sp, 3 * S)
                for p in sp:                               # round joints
                    pygame.draw.circle(big, col, (int(p[0]), int(p[1])), int(1.5 * S))
            small = pygame.transform.smoothscale(big, (W, H))
            if layer == 0:
                self._layer_cache.append((small, (0, 0)))
            else:
                rect = small.get_bounding_rect()
                if rect.w == 0 or rect.h == 0:
                    self._layer_cache.append((None, (0, 0)))
                else:
                    self._layer_cache.append((small.subsurface(rect).copy(), rect.topleft))
            del big

    def draw(self, surface, cars=None):
        """Layers are drawn from the cache; if `cars` is given, the cars of every layer are drawn
        right after THAT LAYER's surface: an upper bridge naturally covers a car beneath it
        (including partial covering), no point-inside test is needed."""
        if self._layer_cache is None:
            self._render_layer_cache()
        for layer, (img, pos) in enumerate(self._layer_cache):
            if img is not None:
                surface.blit(img, pos)
            if cars:
                for car in cars:
                    if car.alive and min(car.layer, self.max_layer) == layer:
                        car.draw(surface)
        if self.finish_line:
            pygame.draw.line(surface, (255, 255, 255),
                             self.finish_line[0], self.finish_line[1], 4)
