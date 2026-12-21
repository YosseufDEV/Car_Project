from dataclasses import dataclass, field
import heapq
import math
import time

import cv2
import numpy as np

import config
from camera_tracker import (
    compute_homography_local_scale,
    homography_is_valid,
    warp_points_homography,
)
from obstacle_detector import ObstacleResult, ReferenceMaze
from vision import CarInfo, odd_int

DEFAULT_GOAL_BOX_MIN_RATIO = math.sqrt(2.0) * 1.20
DEFAULT_MIN_TURN_ANGLE_DEG = 28.0
DEFAULT_OBSTACLE_CLEARANCE_SCALE = 0.70
DEFAULT_OBSTACLE_KEEPOUT_USE_BBOX = True
DEFAULT_OBSTACLE_KEEPOUT_RECT = True
DEFAULT_BYPASS_ORTHOGONAL = True
DEFAULT_BYPASS_MAX_SKIP_CPS = 2
DEFAULT_BYPASS_TURN_COST_RADII = 1.5
DEFAULT_BYPASS_REV_COST_RADII = 8.0
DEFAULT_REPLAN_BLOCKED_FRAMES = 3
DEFAULT_REPLAN_RETRY_INTERVAL_S = 0.40
DEFAULT_PLAN_REPLAN_DRIFT_RADII = 2.5


@dataclass
class BypassSegment:
    from_cp_idx: int                       # -1 = start_ref, else index into diag_checkpoints_ref
    to_cp_idx: int                         # index into diag_checkpoints_ref
    from_pt_ref: np.ndarray
    to_pt_ref: np.ndarray
    points_ref: list[np.ndarray] = field(default_factory=list)       # [from_pt, D0, ..., to_pt]
    detour_wps_ref: list[np.ndarray] = field(default_factory=list)   # [D0, D1, ...]
    found: bool = False


@dataclass
class PlanResult:
    state: str                          # NO_REF, NO_GOAL_BOX, CAM_LOST, NO_CAR, READY, BLOCKED, GOAL_BLOCKED
    goal_ref: np.ndarray | None
    goal_radius_ref: float
    start_ref: np.ndarray | None
    front_entry_ref: np.ndarray | None
    waypoints_ref: list[np.ndarray] = field(default_factory=list)
    keepout_mask_ref: np.ndarray | None = None
    clearance_px_ref: int = 0
    tape_half_w_ref: float = 0.0
    diag_path_ref: np.ndarray | None = None
    diag_blocked_flags: np.ndarray | None = None
    diag_checkpoints_ref: list[np.ndarray] = field(default_factory=list)
    diag_cp_blocked: list[bool] = field(default_factory=list)
    bypass_segments: list[BypassSegment] = field(default_factory=list)
    effective_waypoints_ref: list[np.ndarray] = field(default_factory=list)
    block_reason: str = ""
    blocked_px_count: int = 0
    obstacles_enabled: bool = True


def _wrap_angle(rad: float) -> float:
    return (rad + math.pi) % (2.0 * math.pi) - math.pi


def _vec_heading(a: np.ndarray, b: np.ndarray) -> float | None:
    dx = float(b[0] - a[0])
    dy = float(b[1] - a[1])
    if math.hypot(dx, dy) < 1e-3:
        return None
    return math.atan2(dy, dx)


def _warp_heading_with_homography(H: np.ndarray, pt_xy: np.ndarray, heading_rad: float) -> float:
    x, y = float(pt_xy[0]), float(pt_xy[1])
    D = float(H[2, 0] * x + H[2, 1] * y + H[2, 2])
    if abs(D) < 1e-8:
        return heading_rad
    u = float(H[0, 0] * x + H[0, 1] * y + H[0, 2]) / D
    v = float(H[1, 0] * x + H[1, 1] * y + H[1, 2]) / D
    j00 = (float(H[0, 0]) - u * float(H[2, 0])) / D
    j01 = (float(H[0, 1]) - u * float(H[2, 1])) / D
    j10 = (float(H[1, 0]) - v * float(H[2, 0])) / D
    j11 = (float(H[1, 1]) - v * float(H[2, 1])) / D
    dx, dy = math.cos(heading_rad), math.sin(heading_rad)
    wx = j00 * dx + j01 * dy
    wy = j10 * dx + j11 * dy
    if math.hypot(wx, wy) < 1e-8:
        return heading_rad
    return math.atan2(wy, wx)


def _extract_skeleton(binary_mask: np.ndarray) -> np.ndarray:
    if hasattr(cv2, "ximgproc") and hasattr(cv2.ximgproc, "thinning"):
        return cv2.ximgproc.thinning(binary_mask, thinningType=cv2.ximgproc.THINNING_ZHANGSUEN)

    img = binary_mask.copy()
    skel = np.zeros(img.shape, dtype=np.uint8)
    element = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
    while True:
        eroded = cv2.erode(img, element)
        temp = cv2.dilate(eroded, element)
        temp = cv2.subtract(img, temp)
        skel = cv2.bitwise_or(skel, temp)
        img = eroded.copy()
        if cv2.countNonZero(img) == 0:
            break
    return skel


def _compute_maze_geometry(maze_mask: np.ndarray) -> tuple[np.ndarray, np.ndarray | None, float]:
    """Extract skeleton pixels, distance map, and true ridge tape_half_w."""
    if maze_mask is None or cv2.countNonZero(maze_mask) == 0:
        return np.empty((0, 2), dtype=np.int32), None, 0.0

    skel = _extract_skeleton(maze_mask)
    ys, xs = np.where(skel > 0)
    centerline_xy = np.column_stack((xs, ys)) if len(xs) > 0 else np.empty((0, 2), dtype=np.int32)
    dist_map = cv2.distanceTransform(maze_mask, cv2.DIST_L2, 5)

    tape_half_w = 0.0
    if len(centerline_xy) > 0:
        skel_vals = dist_map[centerline_xy[:, 1], centerline_xy[:, 0]]
        skel_vals = skel_vals[skel_vals > 0]
        if skel_vals.size > 0:
            tape_half_w = float(np.median(skel_vals))
    if tape_half_w <= 0.0:
        nz = dist_map[dist_map > 0]
        if nz.size > 0:
            tape_half_w = float(np.percentile(nz, 75))

    return centerline_xy, dist_map, tape_half_w


def _point_in_mask(pt: np.ndarray, mask: np.ndarray) -> bool:
    h, w = mask.shape
    px = max(0, min(w - 1, int(round(float(pt[0])))))
    py = max(0, min(h - 1, int(round(float(pt[1])))))
    return bool(mask[py, px] > 0)


def _sample_segment_points(a: np.ndarray, b: np.ndarray, include_end: bool = False) -> np.ndarray:
    a_f = np.asarray(a, dtype=np.float32).reshape(2)
    b_f = np.asarray(b, dtype=np.float32).reshape(2)
    length = float(np.linalg.norm(b_f - a_f))
    if length < 1e-3:
        return a_f.reshape(1, 2) if include_end else np.empty((0, 2), dtype=np.float32)
    steps = max(2, int(math.ceil(length)) + 1)
    ts = np.linspace(0.0, 1.0, steps, dtype=np.float32)
    if not include_end:
        ts = ts[:-1]
    return a_f[None, :] + ts[:, None] * (b_f - a_f)[None, :]


def _segment_clear_fine(a: np.ndarray, b: np.ndarray, mask: np.ndarray) -> bool:
    """Return True if the full segment a->b stays strictly inside nonzero mask (0.5 px step)."""
    a_f = np.asarray(a, dtype=np.float32).reshape(2)
    b_f = np.asarray(b, dtype=np.float32).reshape(2)
    vec = b_f - a_f
    length = float(np.linalg.norm(vec))
    h, w = mask.shape
    if length < 1e-3:
        px, py = int(round(float(a_f[0]))), int(round(float(a_f[1])))
        return 0 <= px < w and 0 <= py < h and mask[py, px] > 0
    steps = max(2, int(math.ceil(2.0 * length)) + 1)
    ts = np.linspace(0.0, 1.0, steps, dtype=np.float32)
    xs = np.rint(a_f[0] + ts * vec[0]).astype(np.int32)
    ys = np.rint(a_f[1] + ts * vec[1]).astype(np.int32)
    if np.any((xs < 0) | (xs >= w) | (ys < 0) | (ys >= h)):
        return False
    return bool(np.all(mask[ys, xs] > 0))


def _all_segments_clear(pts: list[np.ndarray], mask: np.ndarray) -> bool:
    if len(pts) < 2:
        return False
    for i in range(len(pts) - 1):
        if not _segment_clear_fine(pts[i], pts[i + 1], mask):
            return False
    return True


def _score_bypass_polyline(
    pts: list[np.ndarray],
    in_heading: float | None,
    out_heading: float | None,
    car_radius_ref: float,
    free_dist_full: np.ndarray | None = None,
) -> float:
    """Score route by length + turn angle + strong reversal penalty + slight wall-proximity bias."""
    car_r = max(float(car_radius_ref), 6.0)
    turn_w = float(getattr(config, "BYPASS_TURN_COST_RADII", DEFAULT_BYPASS_TURN_COST_RADII)) * car_r
    rev_w = float(getattr(config, "BYPASS_REV_COST_RADII", DEFAULT_BYPASS_REV_COST_RADII)) * car_r
    rev_thresh = math.radians(135.0)

    total_len = 0.0
    seg_headings: list[float] = []
    for i in range(len(pts) - 1):
        dx = float(pts[i + 1][0] - pts[i][0])
        dy = float(pts[i + 1][1] - pts[i][1])
        seg_len = math.hypot(dx, dy)
        total_len += seg_len
        if seg_len >= 1e-3:
            seg_headings.append(math.atan2(dy, dx))

    turn_cost = 0.0
    if seg_headings:
        if in_heading is not None:
            ang = abs(_wrap_angle(seg_headings[0] - in_heading))
            turn_cost += turn_w * ang + (rev_w if ang >= rev_thresh else 0.0)
        for i in range(len(seg_headings) - 1):
            ang = abs(_wrap_angle(seg_headings[i + 1] - seg_headings[i]))
            turn_cost += turn_w * ang + (rev_w if ang >= rev_thresh else 0.0)
        if out_heading is not None:
            ang = abs(_wrap_angle(out_heading - seg_headings[-1]))
            turn_cost += turn_w * ang + (rev_w if ang >= rev_thresh else 0.0)

    prox_pen = 0.0
    if free_dist_full is not None and len(pts) >= 2:
        h, w = free_dist_full.shape
        min_d = float("inf")
        for i in range(len(pts) - 1):
            s_pts = _sample_segment_points(pts[i], pts[i + 1], include_end=(i == len(pts) - 2))
            if len(s_pts) == 0:
                continue
            xs = np.clip(np.rint(s_pts[:, 0]).astype(np.int32), 0, w - 1)
            ys = np.clip(np.rint(s_pts[:, 1]).astype(np.int32), 0, h - 1)
            d_here = float(np.min(free_dist_full[ys, xs]))
            if d_here < min_d:
                min_d = d_here
        if min_d < car_r:
            prox_pen = 0.25 * (car_r - min_d)

    return total_len + turn_cost + prox_pen


def _dedupe_collinear_orthogonal(pts: list[np.ndarray], eps: float = 1.5) -> list[np.ndarray]:
    if not pts:
        return []
    deduped = [pts[0].astype(np.float32)]
    for p in pts[1:]:
        pf = p.astype(np.float32)
        if float(np.linalg.norm(pf - deduped[-1])) > 0.5:
            deduped.append(pf)
    if len(deduped) <= 2:
        return deduped

    out = [deduped[0]]
    for i in range(1, len(deduped) - 1):
        a = out[-1]
        b = deduped[i]
        c = deduped[i + 1]
        same_x = abs(float(a[0] - b[0])) <= eps and abs(float(b[0] - c[0])) <= eps
        same_y = abs(float(a[1] - b[1])) <= eps and abs(float(b[1] - c[1])) <= eps
        if same_x or same_y:
            continue
        out.append(b)
    out.append(deduped[-1])
    return out


def _orthogonal_string_pull(
    pts: list[np.ndarray],
    free_mask: np.ndarray,
    in_heading: float | None = None,
    out_heading: float | None = None,
    car_radius_ref: float = 15.0,
    free_dist_full: np.ndarray | None = None,
) -> list[np.ndarray]:
    """Simplify a 4-connected path into minimal axis-aligned (90-deg square) segments."""
    cleaned = _dedupe_collinear_orthogonal(pts)
    if len(cleaned) <= 2:
        return cleaned

    n = len(cleaned)
    cum_len = [0.0] * n
    for i in range(n - 1):
        cum_len[i + 1] = cum_len[i] + float(np.linalg.norm(cleaned[i + 1] - cleaned[i]))

    out: list[np.ndarray] = [cleaned[0]]
    cur = 0
    while cur < n - 1:
        picked_pts: list[np.ndarray] | None = None
        picked_j = cur + 1
        for j in range(n - 1, cur + 1, -1):
            orig_len = cum_len[j] - cum_len[cur]
            a = cleaned[cur]
            b = cleaned[j]
            dx = abs(float(b[0] - a[0]))
            dy = abs(float(b[1] - a[1]))
            if (dx <= 1.5 or dy <= 1.5) and _segment_clear_fine(a, b, free_mask):
                picked_pts = [b]
                picked_j = j
                break
            cands: list[list[np.ndarray]] = []
            c_hv = np.array([b[0], a[1]], dtype=np.float32)
            c_vh = np.array([a[0], b[1]], dtype=np.float32)
            for c in (c_hv, c_vh):
                sub_len = float(np.linalg.norm(c - a)) + float(np.linalg.norm(b - c))
                if sub_len <= orig_len + 2.0 and _all_segments_clear([a, c, b], free_mask):
                    cands.append([a, c, b])
            if cands:
                seg_in = (
                    in_heading
                    if cur == 0
                    else (_vec_heading(out[-2], out[-1]) if len(out) >= 2 else None)
                )
                seg_out = out_heading if j == n - 1 else _vec_heading(cleaned[j], cleaned[j + 1])
                best_c = min(
                    cands,
                    key=lambda pl: _score_bypass_polyline(
                        pl, seg_in, seg_out, car_radius_ref, free_dist_full
                    ),
                )
                picked_pts = best_c[1:]
                picked_j = j
                break
        if picked_pts is not None:
            out.extend(picked_pts)
            cur = picked_j
        else:
            out.append(cleaned[cur + 1])
            cur += 1

    return _dedupe_collinear_orthogonal(out)


def _string_pull_path(pts: list[np.ndarray], free_mask: np.ndarray) -> list[np.ndarray]:
    if len(pts) <= 2:
        return [p.astype(np.float32) for p in pts]
    out: list[np.ndarray] = [pts[0].astype(np.float32)]
    cur = 0
    n = len(pts)
    while cur < n - 1:
        picked = cur + 1
        for j in range(n - 1, cur, -1):
            if _segment_clear_fine(pts[cur], pts[j], free_mask):
                picked = j
                break
        out.append(pts[picked].astype(np.float32))
        cur = picked
    return out


def _solve_free_space_astar_grid(
    from_pt: np.ndarray,
    to_pt: np.ndarray,
    free_space_full: np.ndarray,
    roi: tuple[int, int, int, int],
    max_dim: int,
    car_radius_ref: float,
    orthogonal: bool = True,
    conservative: bool = True,
    in_heading: float | None = None,
    out_heading: float | None = None,
    free_dist_full: np.ndarray | None = None,
) -> list[np.ndarray] | None:
    x0, y0, x1, y1 = roi
    roi_w = x1 - x0
    roi_h = y1 - y0
    if roi_w < 4 or roi_h < 4:
        return None

    sub = free_space_full[y0:y1, x0:x1]
    scale = min(1.0, float(max_dim) / float(max(roi_w, roi_h)))
    gw = max(8, int(round(roi_w * scale)))
    gh = max(8, int(round(roi_h * scale)))

    if scale < 1.0:
        if conservative:
            resized = cv2.resize(sub, (gw, gh), interpolation=cv2.INTER_AREA)
            free_g = resized == 255
        else:
            resized = cv2.resize(sub, (gw, gh), interpolation=cv2.INTER_NEAREST)
            free_g = resized > 0
    else:
        free_g = sub > 0

    def _full_to_grid(pt: np.ndarray) -> tuple[float, float]:
        gx = (float(pt[0]) - float(x0) + 0.5) * float(gw) / float(roi_w) - 0.5
        gy = (float(pt[1]) - float(y0) + 0.5) * float(gh) / float(roi_h) - 0.5
        return gx, gy

    def _grid_to_full(gx: int, gy: int) -> np.ndarray:
        fx = float(x0) + (float(gx) + 0.5) * float(roi_w) / float(gw) - 0.5
        fy = float(y0) + (float(gy) + 0.5) * float(roi_h) / float(gh) - 0.5
        fx = max(float(x0), min(float(x1 - 1), fx))
        fy = max(float(y0), min(float(y1 - 1), fy))
        return np.array([fx, fy], dtype=np.float32)

    def _l_bridge(a: np.ndarray, b: np.ndarray) -> list[np.ndarray]:
        if not orthogonal or abs(float(a[0] - b[0])) <= 1.0 or abs(float(a[1] - b[1])) <= 1.0:
            return [a, b]
        c_hv = np.array([b[0], a[1]], dtype=np.float32)
        c_vh = np.array([a[0], b[1]], dtype=np.float32)
        if _all_segments_clear([a, c_hv, b], free_space_full):
            return [a, c_hv, b]
        if _all_segments_clear([a, c_vh, b], free_space_full):
            return [a, c_vh, b]
        return [a, b]

    snap_r_g = max(2, int(math.ceil(max(10.0, 0.9 * max(car_radius_ref, 6.0)) * scale)))

    def _snap_cell(pt: np.ndarray) -> tuple[int, int] | None:
        gx_f, gy_f = _full_to_grid(pt)
        gx_i = max(0, min(gw - 1, int(round(gx_f))))
        gy_i = max(0, min(gh - 1, int(round(gy_f))))
        if free_g[gy_i, gx_i] and _segment_clear_fine(pt, _grid_to_full(gx_i, gy_i), free_space_full):
            return gx_i, gy_i
        cands: list[tuple[float, int, int]] = []
        cx0, cx1 = max(0, gx_i - snap_r_g), min(gw, gx_i + snap_r_g + 1)
        cy0, cy1 = max(0, gy_i - snap_r_g), min(gh, gy_i + snap_r_g + 1)
        for cy in range(cy0, cy1):
            for cx in range(cx0, cx1):
                if free_g[cy, cx]:
                    d = math.hypot(float(cx) - gx_f, float(cy) - gy_f)
                    if d <= float(snap_r_g) + 0.5:
                        cands.append((d, cx, cy))
        cands.sort(key=lambda t: t[0])
        for _, cx, cy in cands[:40]:
            if _segment_clear_fine(pt, _grid_to_full(cx, cy), free_space_full):
                return cx, cy
        return None

    start_cell = _snap_cell(from_pt)
    goal_cell = _snap_cell(to_pt)
    if start_cell is None or goal_cell is None:
        return None

    if start_cell == goal_cell:
        mid = _grid_to_full(*start_cell)
        cand = _l_bridge(from_pt.astype(np.float32), mid) + _l_bridge(mid, to_pt.astype(np.float32))[1:]
        if orthogonal:
            pulled = _orthogonal_string_pull(
                cand, free_space_full, in_heading, out_heading, car_radius_ref, free_dist_full
            )
        else:
            pulled = _string_pull_path(cand, free_space_full)
        return pulled if _all_segments_clear(pulled, free_space_full) else None

    free_dist_g = cv2.distanceTransform(free_g.astype(np.uint8) * 255, cv2.DIST_L2, 5)

    g_score = np.full((gh, gw), np.inf, dtype=np.float32)
    parent_x = np.full((gh, gw), -1, dtype=np.int32)
    parent_y = np.full((gh, gw), -1, dtype=np.int32)
    parent_dir = np.full((gh, gw), -1, dtype=np.int8)
    closed = np.zeros((gh, gw), dtype=np.bool_)

    sx, sy = start_cell
    gx, gy = goal_cell
    g_score[sy, sx] = 0.0
    h0 = (abs(float(gx - sx)) + abs(float(gy - sy))) if orthogonal else math.hypot(float(gx - sx), float(gy - sy))
    pq: list[tuple[float, float, int, int]] = [(h0, 0.0, sx, sy)]

    if orthogonal:
        nbrs: tuple[tuple[int, int, float], ...] = (
            (-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0),
        )
    else:
        nbrs = (
            (-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0),
            (-1, -1, 1.41421356), (1, -1, 1.41421356), (-1, 1, 1.41421356), (1, 1, 1.41421356),
        )

    found = False
    while pq:
        _, cur_g, cx, cy = heapq.heappop(pq)
        if closed[cy, cx]:
            continue
        if (cx, cy) == goal_cell:
            found = True
            break
        closed[cy, cx] = True
        prev_d = int(parent_dir[cy, cx])

        for d_idx, (dx, dy, step_len) in enumerate(nbrs):
            nx, ny = cx + dx, cy + dy
            if not (0 <= nx < gw and 0 <= ny < gh) or closed[ny, nx] or not free_g[ny, nx]:
                continue
            if not orthogonal and dx != 0 and dy != 0 and not (free_g[cy, nx] and free_g[ny, cx]):
                continue
            d_c = float(free_dist_g[ny, nx])
            soft_pen = 0.35 * max(0.0, 2.5 - d_c) / 2.5
            turn_pen = (0.35 if (orthogonal and prev_d != -1 and prev_d != d_idx) else 0.0)
            new_g = cur_g + step_len * (1.0 + soft_pen) + turn_pen
            if new_g < float(g_score[ny, nx]):
                g_score[ny, nx] = new_g
                parent_x[ny, nx] = cx
                parent_y[ny, nx] = cy
                parent_dir[ny, nx] = d_idx
                h_est = (
                    (abs(float(gx - nx)) + abs(float(gy - ny)))
                    if orthogonal
                    else math.hypot(float(gx - nx), float(gy - ny))
                )
                heapq.heappush(pq, (new_g + h_est, new_g, nx, ny))

    if not found:
        return None

    cells: list[tuple[int, int]] = []
    cx, cy = goal_cell
    while cx != -1 and cy != -1:
        cells.append((cx, cy))
        if (cx, cy) == start_cell:
            break
        px = int(parent_x[cy, cx])
        py = int(parent_y[cy, cx])
        cx, cy = px, py
    cells.reverse()

    start_f = from_pt.astype(np.float32)
    goal_f = to_pt.astype(np.float32)
    cell_pts = [_grid_to_full(c[0], c[1]) for c in cells]
    raw_pts = _l_bridge(start_f, cell_pts[0]) + cell_pts[1:] + _l_bridge(cell_pts[-1], goal_f)[1:]

    if orthogonal:
        pulled = _orthogonal_string_pull(
            raw_pts, free_space_full, in_heading, out_heading, car_radius_ref, free_dist_full
        )
    else:
        pulled = _string_pull_path(raw_pts, free_space_full)

    if not _all_segments_clear(pulled, free_space_full):
        return None
    return pulled


def compute_free_space_bypass(
    from_pt: np.ndarray,
    to_pt: np.ndarray,
    free_space_full: np.ndarray,
    car_radius_ref: float,
    in_heading: float | None = None,
    out_heading: float | None = None,
    free_dist_full: np.ndarray | None = None,
) -> list[np.ndarray] | None:
    """Find shortest collision-free off-line path between two unblocked checkpoints."""
    a = np.asarray(from_pt, dtype=np.float32).reshape(2)
    b = np.asarray(to_pt, dtype=np.float32).reshape(2)
    if not (_point_in_mask(a, free_space_full) and _point_in_mask(b, free_space_full)):
        return None

    orthogonal = bool(getattr(config, "BYPASS_ORTHOGONAL", DEFAULT_BYPASS_ORTHOGONAL))

    if orthogonal:
        # 1. Straight line only if already axis-aligned
        if (abs(float(a[0] - b[0])) <= 2.0 or abs(float(a[1] - b[1])) <= 2.0) and _segment_clear_fine(
            a, b, free_space_full
        ):
            return [a, b]
        # 2. Pure 1-corner square L-paths (H-then-V and V-then-H)
        c_hv = np.array([b[0], a[1]], dtype=np.float32)
        c_vh = np.array([a[0], b[1]], dtype=np.float32)
        l_cands: list[list[np.ndarray]] = []
        for corner in (c_hv, c_vh):
            if _all_segments_clear([a, corner, b], free_space_full):
                l_cands.append([a, corner, b])
        if l_cands:
            return min(
                l_cands,
                key=lambda pl: _score_bypass_polyline(
                    pl, in_heading, out_heading, car_radius_ref, free_dist_full
                ),
            )
    elif _segment_clear_fine(a, b, free_space_full):
        return [a, b]

    h, w = free_space_full.shape
    pad = max(140, int(round(10.0 * max(car_radius_ref, 10.0))))
    rx0 = max(0, int(math.floor(min(float(a[0]), float(b[0])))) - pad)
    ry0 = max(0, int(math.floor(min(float(a[1]), float(b[1])))) - pad)
    rx1 = min(w, int(math.ceil(max(float(a[0]), float(b[0])))) + pad)
    ry1 = min(h, int(math.ceil(max(float(a[1]), float(b[1])))) + pad)

    # Pass 1: high-res local padded ROI (catches narrow gaps right beside the block)
    res = _solve_free_space_astar_grid(
        a, b, free_space_full, (rx0, ry0, rx1, ry1),
        max_dim=220, car_radius_ref=car_radius_ref, orthogonal=orthogonal, conservative=True,
        in_heading=in_heading, out_heading=out_heading, free_dist_full=free_dist_full,
    )
    if res is not None:
        return res

    # Pass 2: full arena conservative grid (handles wide detours exceeding ROI)
    if (rx0, ry0, rx1, ry1) != (0, 0, w, h):
        res = _solve_free_space_astar_grid(
            a, b, free_space_full, (0, 0, w, h),
            max_dim=240, car_radius_ref=car_radius_ref, orthogonal=orthogonal, conservative=True,
            in_heading=in_heading, out_heading=out_heading, free_dist_full=free_dist_full,
        )
        if res is not None:
            return res

    # Pass 3: full arena nearest-neighbor fallback, strictly validated at full resolution
    return _solve_free_space_astar_grid(
        a, b, free_space_full, (0, 0, w, h),
        max_dim=240, car_radius_ref=car_radius_ref, orthogonal=orthogonal, conservative=False,
        in_heading=in_heading, out_heading=out_heading, free_dist_full=free_dist_full,
    )


def detect_goal_box(
    maze_mask: np.ndarray,
    centerline_xy: np.ndarray,
    tape_half_w: float | None,
    car_info: CarInfo | None = None,
    dist_map: np.ndarray | None = None,
) -> tuple[np.ndarray, float] | None:
    """Port of car_v1 detect_goal_box with compactness guard against elongated blocks."""
    if maze_mask is None or cv2.countNonZero(maze_mask) == 0 or tape_half_w is None or tape_half_w <= 0.0:
        return None

    h, w = maze_mask.shape
    if dist_map is None:
        dist_map = cv2.distanceTransform(maze_mask, cv2.DIST_L2, 5)
    if float(dist_map.max()) <= 0.0:
        return None

    goal_ratio = float(getattr(config, "GOAL_BOX_MIN_RATIO", DEFAULT_GOAL_BOX_MIN_RATIO))
    box_thresh = tape_half_w * goal_ratio
    core_mask = (dist_map >= box_thresh).astype(np.uint8) * 255
    if cv2.countNonZero(core_mask) == 0:
        return None

    _, maze_labels, maze_stats, _ = cv2.connectedComponentsWithStats(maze_mask, connectivity=8)
    car_maze_lbl = -1
    car_ground = None
    car_excl_radius = 0.0
    if car_info is not None:
        car_ground = car_info.ground_center
        car_r = float(car_info.radius_px)
        car_excl_radius = car_r * 2.6
        patch_r = max(1, int(round(car_r * 1.5)))
        cx_i = max(0, min(w - 1, int(round(float(car_ground[0])))))
        cy_i = max(0, min(h - 1, int(round(float(car_ground[1])))))
        patch = maze_labels[
            max(0, cy_i - patch_r):min(h, cy_i + patch_r + 1),
            max(0, cx_i - patch_r):min(w, cx_i + patch_r + 1),
        ]
        nz = patch[patch > 0]
        if nz.size > 0:
            vals, counts = np.unique(nz, return_counts=True)
            car_maze_lbl = int(vals[int(np.argmax(counts))])

    edge_pad = max(2, int(round(0.5 * tape_half_w)))
    skel_f = centerline_xy.astype(np.float32) if len(centerline_xy) > 0 else None

    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(core_mask, connectivity=8)
    best_lbl = -1
    best_score = -1.0
    for lbl in range(1, num_labels):
        bx = int(stats[lbl, cv2.CC_STAT_LEFT])
        by = int(stats[lbl, cv2.CC_STAT_TOP])
        bw = int(stats[lbl, cv2.CC_STAT_WIDTH])
        bh = int(stats[lbl, cv2.CC_STAT_HEIGHT])

        if bw <= 0 or bh <= 0:
            continue
        if bx <= edge_pad or by <= edge_pad or (bx + bw) >= w - edge_pad or (by + bh) >= h - edge_pad:
            continue

        core_area = float(stats[lbl, cv2.CC_STAT_AREA])
        aspect = min(float(bw), float(bh)) / max(float(bw), float(bh))
        extent = core_area / (float(bw) * float(bh))
        if aspect < 0.45 or extent < 0.40:
            continue

        cand_c = np.array([float(centroids[lbl][0]), float(centroids[lbl][1])], dtype=np.float32)
        if car_ground is not None and float(np.linalg.norm(cand_c - car_ground)) < car_excl_radius:
            continue

        comp_mask = labels == lbl
        parent_lbls = maze_labels[comp_mask]
        parent_lbls = parent_lbls[parent_lbls > 0]
        if parent_lbls.size == 0:
            continue
        p_lbl = int(parent_lbls[0])
        parent_area = float(maze_stats[p_lbl, cv2.CC_STAT_AREA])
        if parent_area < core_area * 2.0:
            continue

        peak = float(dist_map[comp_mask].max())

        local_half_w = tape_half_w
        if skel_f is not None:
            d_skel = np.linalg.norm(skel_f - cand_c, axis=1)
            ring = (d_skel >= peak * 1.1) & (d_skel <= peak * 5.0)
            if int(np.sum(ring)) >= 10:
                ring_vals = dist_map[centerline_xy[ring, 1], centerline_xy[ring, 0]]
                ring_vals = ring_vals[ring_vals > 0]
                if ring_vals.size > 0:
                    local_half_w = float(np.median(ring_vals))

        if peak < local_half_w * goal_ratio:
            continue

        conn_mult = 1.25 if (car_maze_lbl > 0 and p_lbl == car_maze_lbl) else 1.0
        score = conn_mult * ((peak / max(local_half_w, 1e-3)) ** 2) * core_area * aspect
        if score > best_score:
            best_score = score
            best_lbl = lbl

    if best_lbl < 0:
        return None

    ys, xs = np.where(labels == best_lbl)
    weights = dist_map[ys, xs] ** 2
    w_sum = float(weights.sum())
    if w_sum > 0.0:
        gx = float(np.sum(xs * weights) / w_sum)
        gy = float(np.sum(ys * weights) / w_sum)
    else:
        gx = float(np.mean(xs))
        gy = float(np.mean(ys))

    goal_radius = float(dist_map[ys, xs].max())
    return np.array([gx, gy], dtype=np.float32), goal_radius


def find_goal_box_center(
    maze_mask: np.ndarray,
    car_info: CarInfo | None = None,
) -> tuple[np.ndarray | None, float]:
    """Convenience wrapper used by alignment UI in main.py."""
    centerline_xy, dist_map, tape_half_w = _compute_maze_geometry(maze_mask)
    if tape_half_w <= 0.0:
        return None, 4.0
    det = detect_goal_box(maze_mask, centerline_xy, tape_half_w, car_info, dist_map=dist_map)
    if det is None:
        return None, tape_half_w
    return det[0], tape_half_w


def snap_to_line_center(pt_xy: np.ndarray, dist_map: np.ndarray, search_radius: int) -> np.ndarray:
    h, w = dist_map.shape
    cx, cy = int(round(float(pt_xy[0]))), int(round(float(pt_xy[1])))
    x0, x1 = max(0, cx - search_radius), min(w, cx + search_radius + 1)
    y0, y1 = max(0, cy - search_radius), min(h, cy + search_radius + 1)
    patch = dist_map[y0:y1, x0:x1]
    if patch.size == 0 or float(patch.max()) <= 0.0:
        return pt_xy.astype(np.float32)

    max_val = float(patch.max())
    ys, xs = np.where(patch >= max_val - 1e-4)
    return np.array([x0 + float(np.mean(xs)), y0 + float(np.mean(ys))], dtype=np.float32)


def segment_stays_on_maze(a: np.ndarray, b: np.ndarray, mask: np.ndarray) -> bool:
    vec = b - a
    length = float(np.linalg.norm(vec))
    if length < 1e-3:
        return True
    h, w = mask.shape
    steps = max(int(math.ceil(length)), 2)
    for t in np.linspace(0.0, 1.0, steps):
        pt = a + float(t) * vec
        px, py = int(round(float(pt[0]))), int(round(float(pt[1])))
        if px < 0 or px >= w or py < 0 or py >= h:
            return False
        if mask[py, px] == 0:
            return False
    return True


def closest_point_on_segment(pt: np.ndarray, a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, float]:
    ab = b - a
    ab_len_sq = float(np.dot(ab, ab))
    if ab_len_sq < 1e-6:
        return a.copy(), float(np.linalg.norm(pt - a))
    t = max(0.0, min(1.0, float(np.dot(pt - a, ab)) / ab_len_sq))
    proj = a + t * ab
    return proj, float(np.linalg.norm(pt - proj))


def intersect_lines_2d(
    p1: np.ndarray,
    p2: np.ndarray,
    p3: np.ndarray,
    p4: np.ndarray,
) -> np.ndarray | None:
    x1, y1 = float(p1[0]), float(p1[1])
    x2, y2 = float(p2[0]), float(p2[1])
    x3, y3 = float(p3[0]), float(p3[1])
    x4, y4 = float(p4[0]), float(p4[1])

    denom = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
    if abs(denom) < 1e-4:
        return None
    t = ((x1 - x3) * (y3 - y4) - (y1 - y3) * (x3 - x4)) / denom
    return np.array([x1 + t * (x2 - x1), y1 + t * (y2 - y1)], dtype=np.float32)


def fit_corridor_centerline(
    a: np.ndarray,
    b: np.ndarray,
    skel_pts: np.ndarray,
    tape_half_w: float,
) -> tuple[np.ndarray, np.ndarray]:
    ab = b - a
    seg_len = float(np.linalg.norm(ab))
    if seg_len < 1e-3:
        return a.copy(), np.array([1.0, 0.0], dtype=np.float32)

    u = ab / seg_len
    min_inliers = max(4, int(round(tape_half_w)))
    if skel_pts is None or len(skel_pts) < min_inliers:
        return 0.5 * (a + b), u

    margin = min(1.5 * tape_half_w, 0.22 * seg_len)
    rel = skel_pts - a
    along = rel @ u
    perp = np.abs(rel[:, 0] * (-u[1]) + rel[:, 1] * u[0])

    inlier_mask = (along >= margin) & (along <= (seg_len - margin)) & (perp <= tape_half_w)
    inliers = skel_pts[inlier_mask]
    if len(inliers) < min_inliers:
        return 0.5 * (a + b), u

    line_params = np.asarray(
        cv2.fitLine(inliers.astype(np.float32), cv2.DIST_L2, 0, 0.01, 0.01)
    ).reshape(-1)
    vx, vy, x0, y0 = (
        float(line_params[0]),
        float(line_params[1]),
        float(line_params[2]),
        float(line_params[3]),
    )
    d_hat = np.array([vx, vy], dtype=np.float32)
    n_d = float(np.linalg.norm(d_hat))
    if n_d < 1e-4:
        return 0.5 * (a + b), u
    d_hat /= n_d
    if float(np.dot(d_hat, u)) < 0.0:
        d_hat = -d_hat

    return np.array([x0, y0], dtype=np.float32), d_hat


def refine_corners_to_skeleton_intersections(
    verts: list[np.ndarray],
    walkable_mask: np.ndarray,
    centerline_xy: np.ndarray | None,
    tape_half_w: float,
) -> list[np.ndarray]:
    if len(verts) < 2 or centerline_xy is None or len(centerline_xy) == 0:
        return verts

    skel_pts = centerline_xy.astype(np.float32)
    h, w = walkable_mask.shape
    max_shift = 2.5 * tape_half_w

    corridor_lines = [
        fit_corridor_centerline(verts[i], verts[i + 1], skel_pts, tape_half_w)
        for i in range(len(verts) - 1)
    ]

    refined = [v.copy() for v in verts]
    for i in range(1, len(refined) - 1):
        p_in, d_in = corridor_lines[i - 1]
        p_out, d_out = corridor_lines[i]
        apex = intersect_lines_2d(p_in, p_in + d_in, p_out, p_out + d_out)
        if apex is None or float(np.linalg.norm(apex - refined[i])) > max_shift:
            continue

        ax, ay = int(round(float(apex[0]))), int(round(float(apex[1])))
        if not (0 <= ax < w and 0 <= ay < h) or walkable_mask[ay, ax] == 0:
            continue

        if segment_stays_on_maze(refined[i - 1], apex, walkable_mask) and segment_stays_on_maze(
            apex, refined[i + 1], walkable_mask
        ):
            refined[i] = apex

    return refined


def simplify_path_on_line(
    pixel_path: list[list[float]],
    walkable_mask: np.ndarray,
    dist_map: np.ndarray,
    tape_half_w: float,
    car_radius_px: float,
    centerline_xy: np.ndarray | None = None,
) -> list[np.ndarray]:
    min_turn_deg = float(getattr(config, "MIN_TURN_ANGLE_DEG", DEFAULT_MIN_TURN_ANGLE_DEG))
    snap_r = max(2, int(round(0.6 * tape_half_w)))
    n = len(pixel_path)
    if n == 0:
        return []
    if n == 1:
        return [snap_to_line_center(np.array(pixel_path[0], dtype=np.float32), dist_map, snap_r)]

    path_arr = np.array(pixel_path, dtype=np.float32)

    smooth_win = odd_int(0.75 * tape_half_w, minimum=3)
    smooth_arr = path_arr.copy()
    if n >= smooth_win:
        kernel = np.ones(smooth_win, dtype=np.float32) / float(smooth_win)
        sx = np.convolve(smooth_arr[:, 0], kernel, mode="same")
        sy = np.convolve(smooth_arr[:, 1], kernel, mode="same")
        sx[0], sy[0] = path_arr[0, 0], path_arr[0, 1]
        sx[-1], sy[-1] = path_arr[-1, 0], path_arr[-1, 1]
        smooth_arr = np.column_stack((sx, sy))

    epsilon_px = 0.85 * tape_half_w
    approx = cv2.approxPolyDP(smooth_arr.reshape(-1, 1, 2), epsilon=epsilon_px, closed=False)

    chosen_indices = [0]
    for pt in approx[1:-1]:
        v = pt[0]
        idx = int(np.argmin(np.linalg.norm(path_arr - v, axis=1)))
        if idx > chosen_indices[-1]:
            chosen_indices.append(idx)
    if chosen_indices[-1] != n - 1:
        chosen_indices.append(n - 1)

    min_span = max(2, int(round(tape_half_w)))

    def enforce_on_line(i0: int, i1: int) -> list[int]:
        if i1 - i0 <= min_span:
            return [i0]
        p0 = snap_to_line_center(path_arr[i0], dist_map, snap_r)
        p1 = snap_to_line_center(path_arr[i1], dist_map, snap_r)
        if segment_stays_on_maze(p0, p1, walkable_mask):
            return [i0]
        mid = (i0 + i1) // 2
        return enforce_on_line(i0, mid) + enforce_on_line(mid, i1)

    valid_indices: list[int] = []
    for k in range(len(chosen_indices) - 1):
        valid_indices.extend(enforce_on_line(chosen_indices[k], chosen_indices[k + 1]))
    valid_indices.append(n - 1)

    verts = [snap_to_line_center(path_arr[i], dist_map, snap_r) for i in valid_indices]

    # Pass A: Merge collinear points along the same straight corridor
    changed = True
    while changed and len(verts) >= 3:
        changed = False
        new_verts = [verts[0]]
        i = 1
        while i < len(verts) - 1:
            p_prev = new_verts[-1]
            p_curr = verts[i]
            p_next = verts[i + 1]
            v_in = p_curr - p_prev
            v_out = p_next - p_curr
            n_in = float(np.linalg.norm(v_in))
            n_out = float(np.linalg.norm(v_out))
            if n_in < 1e-3 or n_out < 1e-3:
                changed = True
                i += 1
                continue
            cos_a = max(-1.0, min(1.0, float(np.dot(v_in / n_in, v_out / n_out))))
            if math.degrees(math.acos(cos_a)) < min_turn_deg and segment_stays_on_maze(p_prev, p_next, walkable_mask):
                changed = True
                i += 1
            else:
                new_verts.append(p_curr)
                i += 1
        new_verts.append(verts[-1])
        verts = new_verts

    # Pass B: Collapse chamfered double-corners into 1 sharp apex
    corner_merge_dist_px = max(4.5 * tape_half_w, 1.6 * car_radius_px)
    min_seg_len_px = 1.5 * tape_half_w
    apex_merge_cap_px = 1.1 * car_radius_px
    h, w = walkable_mask.shape
    changed = True
    while changed and len(verts) >= 4:
        changed = False
        new_verts = [verts[0]]
        i = 1
        while i < len(verts) - 2:
            p0 = new_verts[-1]
            p1 = verts[i]
            p2 = verts[i + 1]
            p3 = verts[i + 2]
            seg_len = float(np.linalg.norm(p2 - p1))
            v_in = p1 - p0
            v_out = p3 - p2
            n_in = float(np.linalg.norm(v_in))
            n_out = float(np.linalg.norm(v_out))
            if seg_len < corner_merge_dist_px and n_in >= min_seg_len_px and n_out >= min_seg_len_px:
                cos_turn = max(-1.0, min(1.0, float(np.dot(v_in / n_in, v_out / n_out))))
                if math.degrees(math.acos(cos_turn)) >= min_turn_deg:
                    apex = intersect_lines_2d(p0, p1, p2, p3)
                    mid_c = 0.5 * (p1 + p2)
                    if apex is not None and float(np.linalg.norm(apex - mid_c)) <= apex_merge_cap_px:
                        ax, ay = int(round(float(apex[0]))), int(round(float(apex[1])))
                        if (
                            0 <= ax < w
                            and 0 <= ay < h
                            and walkable_mask[ay, ax] > 0
                            and segment_stays_on_maze(p0, apex, walkable_mask)
                            and segment_stays_on_maze(apex, p3, walkable_mask)
                        ):
                            new_verts.append(apex)
                            changed = True
                            i += 2
                            continue
            new_verts.append(p1)
            i += 1
        while i < len(verts):
            new_verts.append(verts[i])
            i += 1
        verts = new_verts

    # Pass C: Snap each corner to the exact skeleton corridor intersection
    verts = refine_corners_to_skeleton_intersections(verts, walkable_mask, centerline_xy, tape_half_w)

    # Pass D: Drop tightly clustered interior waypoints only if the shortcut stays on tape
    min_cp_spacing = max(2.0 * tape_half_w, 0.75 * car_radius_px)
    if len(verts) >= 3:
        spaced = [verts[0]]
        for i in range(1, len(verts) - 1):
            close = float(np.linalg.norm(verts[i] - spaced[-1])) < min_cp_spacing
            if close and segment_stays_on_maze(spaced[-1], verts[i + 1], walkable_mask):
                continue
            spaced.append(verts[i])
        spaced.append(verts[-1])
        if (
            len(spaced) >= 3
            and float(np.linalg.norm(spaced[-2] - spaced[-1])) < min_cp_spacing
            and segment_stays_on_maze(spaced[-3], spaced[-1], walkable_mask)
        ):
            spaced.pop(-2)
        verts = spaced

    return verts


def find_front_line_seed(
    walkable_mask: np.ndarray,
    dist_map: np.ndarray,
    clear_of_obs: np.ndarray | None,
    start_ground_pos: np.ndarray,
    heading_rad: float,
    car_radius_px: float,
    tape_half_w: float,
    reachable_dict: dict,
) -> tuple[int, int] | None:
    """Search ahead along heading for a reachable tape pixel with obstacle-free line of sight."""
    h, w = walkable_mask.shape
    fwd = np.array([math.cos(heading_rad), math.sin(heading_rad)], dtype=np.float32)
    right = np.array([-math.sin(heading_rad), math.cos(heading_rad)], dtype=np.float32)

    max_s = 5.0 * car_radius_px
    lat_half = 0.85 * car_radius_px
    step = max(1.0, 0.25 * tape_half_w)
    lat_offsets = np.arange(-lat_half, lat_half + 0.5 * step, step)

    for s_start in (max(0.65 * car_radius_px, tape_half_w), 0.20 * car_radius_px):
        for s in np.arange(s_start, max_s + 0.5 * step, step):
            best_pt = None
            best_score = float("inf")
            for lat in lat_offsets:
                cand_xy = start_ground_pos + float(s) * fwd + float(lat) * right
                cx, cy = int(round(float(cand_xy[0]))), int(round(float(cand_xy[1])))
                if not (0 <= cx < w and 0 <= cy < h):
                    continue
                if walkable_mask[cy, cx] == 0 or (cx, cy) not in reachable_dict:
                    continue
                if clear_of_obs is not None and not segment_stays_on_maze(
                    start_ground_pos, np.array([float(cx), float(cy)], dtype=np.float32), clear_of_obs
                ):
                    continue
                score = abs(float(lat)) * 1.5 - 0.5 * float(dist_map[cy, cx])
                if score < best_score:
                    best_score = score
                    best_pt = (cx, cy)
            if best_pt is not None:
                return best_pt

    return None


def _find_nearest_clear_reachable_seed(
    reachable_dict: dict,
    start_pos: np.ndarray,
    clear_of_obs: np.ndarray | None,
    max_dist_px: float,
) -> tuple[int, int] | None:
    if not reachable_dict:
        return None
    pts = np.array(list(reachable_dict.keys()), dtype=np.float32)
    dists = np.linalg.norm(pts - start_pos, axis=1)
    order = np.argsort(dists)
    for idx in order[:400]:
        if float(dists[idx]) > max_dist_px:
            break
        cand = pts[idx]
        if clear_of_obs is None or segment_stays_on_maze(start_pos, cand, clear_of_obs):
            return int(cand[0]), int(cand[1])
    return None


def _solve_dijkstra_from_goal(
    walkable_mask: np.ndarray,
    dist_map: np.ndarray,
    goal_pos: np.ndarray,
    tape_half_w: float,
    max_goal_snap_px: float | None = None,
) -> tuple[dict, tuple[int, int] | None]:
    ys, xs = np.where(walkable_mask > 0)
    if len(xs) == 0:
        return {}, None
    pts = np.column_stack((xs, ys)).astype(np.float32)

    goal_dists = np.linalg.norm(pts - goal_pos, axis=1)
    g_idx = int(np.argmin(goal_dists))
    if max_goal_snap_px is not None and float(goal_dists[g_idx]) > max_goal_snap_px:
        return {}, None
    goal_seed = (int(xs[g_idx]), int(ys[g_idx]))

    h, w = walkable_mask.shape
    nbrs = (
        (-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0),
        (-1, -1, 1.4142), (1, -1, 1.4142), (-1, 1, 1.4142), (1, 1, 1.4142),
    )

    hw_norm = max(float(tape_half_w), 1.0)
    cost_to_goal = {goal_seed: 0.0}
    next_toward_goal: dict[tuple[int, int], tuple[int, int] | None] = {goal_seed: None}
    pq = [(0.0, goal_seed)]

    while pq:
        cur_cost, curr = heapq.heappop(pq)
        if cur_cost > cost_to_goal.get(curr, float("inf")):
            continue
        cx, cy = curr
        for dx, dy, step_len in nbrs:
            nx, ny = cx + dx, cy + dy
            if not (0 <= nx < w and 0 <= ny < h) or walkable_mask[ny, nx] == 0:
                continue
            d_norm = float(dist_map[ny, nx]) / hw_norm
            ridge_penalty = 1.0 / ((d_norm + 0.1) ** 2)
            new_cost = cur_cost + step_len * (0.15 + ridge_penalty)
            nxt = (nx, ny)
            if new_cost < cost_to_goal.get(nxt, float("inf")):
                cost_to_goal[nxt] = new_cost
                next_toward_goal[nxt] = curr
                heapq.heappush(pq, (new_cost, nxt))

    return next_toward_goal, goal_seed


def _goal_is_blocked(
    goal_pos: np.ndarray,
    goal_radius: float,
    ref_maze_mask: np.ndarray,
    walkable_mask: np.ndarray,
    keepout_mask: np.ndarray,
) -> bool:
    h, w = ref_maze_mask.shape
    gx, gy = int(round(float(goal_pos[0]))), int(round(float(goal_pos[1])))
    if not (0 <= gx < w and 0 <= gy < h):
        return False

    disk_r = max(2, int(round(max(0.55 * goal_radius, 3.0))))
    x0, x1 = max(0, gx - disk_r), min(w, gx + disk_r + 1)
    y0, y1 = max(0, gy - disk_r), min(h, gy + disk_r + 1)
    if x1 <= x0 or y1 <= y0:
        return False

    yy, xx = np.ogrid[y0:y1, x0:x1]
    goal_disk = ((xx - gx) ** 2 + (yy - gy) ** 2) <= (disk_r * disk_r)
    core = goal_disk & (ref_maze_mask[y0:y1, x0:x1] > 0)
    core_px = int(np.count_nonzero(core))
    if core_px == 0:
        return False
    free_px = int(np.count_nonzero(goal_disk & (walkable_mask[y0:y1, x0:x1] > 0)))
    blocked_px = int(np.count_nonzero(core & (keepout_mask[y0:y1, x0:x1] > 0)))
    return free_px == 0 or (float(blocked_px) / float(core_px)) >= 0.70


def _goal_disk_has_raw_obs(
    goal_pos: np.ndarray,
    goal_radius: float,
    ref_maze_mask: np.ndarray,
    raw_obs_mask: np.ndarray | None,
) -> bool:
    if raw_obs_mask is None:
        return False
    h, w = ref_maze_mask.shape
    gx, gy = int(round(float(goal_pos[0]))), int(round(float(goal_pos[1])))
    if not (0 <= gx < w and 0 <= gy < h):
        return False
    disk_r = max(2, int(round(max(0.55 * goal_radius, 3.0))))
    x0, x1 = max(0, gx - disk_r), min(w, gx + disk_r + 1)
    y0, y1 = max(0, gy - disk_r), min(h, gy + disk_r + 1)
    if x1 <= x0 or y1 <= y0:
        return False
    yy, xx = np.ogrid[y0:y1, x0:x1]
    goal_disk = ((xx - gx) ** 2 + (yy - gy) ** 2) <= (disk_r * disk_r)
    core = goal_disk & (ref_maze_mask[y0:y1, x0:x1] > 0)
    return bool(np.any(core & (raw_obs_mask[y0:y1, x0:x1] > 0)))


def build_maze_path_to_goal(
    ref_maze_mask: np.ndarray,
    ref_dist_map: np.ndarray,
    keepout_mask: np.ndarray | None,
    centerline_xy: np.ndarray,
    start_ground_pos: np.ndarray,
    start_heading_rad: float,
    goal_pos: np.ndarray,
    goal_radius: float,
    car_radius_px: float,
    tape_half_w: float,
) -> tuple[list[np.ndarray], np.ndarray | None, str]:
    if cv2.countNonZero(ref_maze_mask) == 0 or tape_half_w <= 0.0:
        return [], None, "BLOCKED"

    if keepout_mask is not None:
        clear_of_obs: np.ndarray | None = cv2.bitwise_not(keepout_mask)
        base_walkable = cv2.bitwise_and(ref_maze_mask, clear_of_obs)
        if _goal_is_blocked(goal_pos, goal_radius, ref_maze_mask, base_walkable, keepout_mask):
            return [], None, "GOAL_BLOCKED"
    else:
        clear_of_obs = None
        base_walkable = ref_maze_mask

    # Prefer launching forward without turning around under the chassis
    fwd_blocked_mask = base_walkable.copy()
    h, w = fwd_blocked_mask.shape
    fwd = np.array([math.cos(start_heading_rad), math.sin(start_heading_rad)], dtype=np.float32)
    sx_i, sy_i = int(round(float(start_ground_pos[0]))), int(round(float(start_ground_pos[1])))
    block_r = int(round(car_radius_px * 1.25))
    rear_offset = -0.10 * car_radius_px
    x0, x1 = max(0, sx_i - block_r), min(w, sx_i + block_r + 1)
    y0, y1 = max(0, sy_i - block_r), min(h, sy_i + block_r + 1)
    for py in range(y0, y1):
        for px in range(x0, x1):
            dx = float(px) - float(start_ground_pos[0])
            dy = float(py) - float(start_ground_pos[1])
            if (dx * dx + dy * dy) <= float(block_r * block_r):
                if (dx * float(fwd[0]) + dy * float(fwd[1])) < rear_offset:
                    fwd_blocked_mask[py, px] = 0

    max_goal_snap = max(goal_radius * 1.1, 2.5 * tape_half_w)
    next_toward_goal, goal_seed = _solve_dijkstra_from_goal(
        fwd_blocked_mask, ref_dist_map, goal_pos, tape_half_w, max_goal_snap_px=max_goal_snap
    )
    active_walkable = fwd_blocked_mask
    front_seed = find_front_line_seed(
        active_walkable,
        ref_dist_map,
        clear_of_obs,
        start_ground_pos,
        start_heading_rad,
        car_radius_px,
        tape_half_w,
        next_toward_goal,
    )

    if front_seed is None:
        # Fallback: lift rear block so car can reverse / U-turn around a blocked lane ahead
        next_toward_goal, goal_seed = _solve_dijkstra_from_goal(
            base_walkable, ref_dist_map, goal_pos, tape_half_w, max_goal_snap_px=max_goal_snap
        )
        if goal_seed is None:
            return [], None, "GOAL_BLOCKED"
        active_walkable = base_walkable
        front_seed = find_front_line_seed(
            active_walkable,
            ref_dist_map,
            clear_of_obs,
            start_ground_pos,
            start_heading_rad,
            car_radius_px,
            tape_half_w,
            next_toward_goal,
        )
        if front_seed is None:
            max_seed_dist = max(3.5 * car_radius_px, 4.0 * tape_half_w)
            front_seed = _find_nearest_clear_reachable_seed(
                next_toward_goal, start_ground_pos, clear_of_obs, max_seed_dist
            )

    if front_seed is None or goal_seed is None:
        sx_c = max(0, min(w - 1, sx_i))
        sy_c = max(0, min(h - 1, sy_i))
        if keepout_mask is not None and keepout_mask[sy_c, sx_c] > 0:
            print("[Planner] Start center overlaps keep-out mask — check OBSTACLE_CAR_MASK_SCALE / vision.py mask_r.")
        return [], None, "BLOCKED"

    snap_r = max(2, int(round(0.6 * tape_half_w)))
    front_entry_pt = snap_to_line_center(
        np.array([float(front_seed[0]), float(front_seed[1])], dtype=np.float32),
        ref_dist_map,
        snap_r,
    )

    pixel_path: list[list[float]] = []
    cur: tuple[int, int] | None = front_seed
    while cur is not None:
        pixel_path.append([float(cur[0]), float(cur[1])])
        cur = next_toward_goal[cur]

    goal_target = np.array([float(goal_seed[0]), float(goal_seed[1])], dtype=np.float32)
    gx_i, gy_i = int(round(float(goal_pos[0]))), int(round(float(goal_pos[1])))
    if 0 <= gx_i < w and 0 <= gy_i < h and (keepout_mask is None or keepout_mask[gy_i, gx_i] == 0):
        goal_target = goal_pos.astype(np.float32)

    if len(pixel_path) < 2:
        return [goal_target], front_entry_pt, "READY"

    corners = simplify_path_on_line(
        pixel_path,
        active_walkable,
        ref_dist_map,
        tape_half_w=tape_half_w,
        car_radius_px=car_radius_px,
        centerline_xy=centerline_xy,
    )
    corners[-1] = goal_target

    min_turn_deg = float(getattr(config, "MIN_TURN_ANGLE_DEG", DEFAULT_MIN_TURN_ANGLE_DEG))
    if len(corners) >= 2:
        v_entry = corners[0] - start_ground_pos
        v_corr = corners[1] - corners[0]
        n_e = float(np.linalg.norm(v_entry))
        n_c = float(np.linalg.norm(v_corr))
        if n_e > 1e-3 and n_c > 1e-3:
            cos_e = max(-1.0, min(1.0, float(np.dot(v_entry / n_e, v_corr / n_c))))
            if (
                math.degrees(math.acos(cos_e)) < 0.65 * min_turn_deg
                and segment_stays_on_maze(corners[0], corners[1], active_walkable)
            ):
                corners.pop(0)

    return corners, front_entry_pt, "READY"


class MazePlanner:
    """Reference-space goal detector, obstacle-aware planner, and orthogonal off-line bypass generator."""

    def __init__(self, obstacles_enabled: bool | None = None):
        self._obstacles_enabled = (
            bool(getattr(config, "ENABLE_OBSTACLE_DETECTION", True))
            if obstacles_enabled is None
            else bool(obstacles_enabled)
        )
        self.reset()

    def _clear_obstacle_state(self):
        if self.ref_shape is not None:
            self.keepout_mask_ref = np.zeros(self.ref_shape, dtype=np.uint8)
            self._raw_obs_mask_ref = np.zeros(self.ref_shape, dtype=np.uint8)
        else:
            self.keepout_mask_ref = None
            self._raw_obs_mask_ref = None
        self._has_keepout = False
        self.last_clearance_px = 0
        self._diag_path_ref = None
        self._diag_blocked_flags = None
        self._diag_checkpoints_ref = []
        self._diag_cp_blocked = []
        self._bypass_segments = []
        self._last_bypass_raw_spans = []
        self._last_bypass_attempt_t = 0.0
        self._effective_waypoints_ref = []
        self._diag_fail_reason = ""
        self._block_reason = ""
        self._blocked_px_count = 0

    def set_obstacles_enabled(self, enabled: bool) -> bool:
        new_state = bool(enabled)
        if new_state != self._obstacles_enabled:
            self._obstacles_enabled = new_state
            self._clear_obstacle_state()
            self._force_replan = True
            self._blocked_streak = 0
            print(f"[Planner] Obstacle handling {'ENABLED' if new_state else 'DISABLED'}.")
        return self._obstacles_enabled

    def reset(self):
        self.ref_shape: tuple[int, int] | None = None
        self.ref_maze_mask: np.ndarray | None = None
        self.ref_arena_mask: np.ndarray | None = None
        self.ref_centerline_xy = np.empty((0, 2), dtype=np.int32)
        self.ref_dist_map: np.ndarray | None = None
        self.ref_tape_half_w = 0.0

        self.goal_ref: np.ndarray | None = None
        self.goal_radius_ref = 0.0
        self.start_ref: np.ndarray | None = None
        self.front_entry_ref: np.ndarray | None = None
        self.waypoints_ref: list[np.ndarray] = []

        # Lazy cached unblocked Dijkstra map for blocked-path checkpoints & bypasses
        self._unblocked_loaded = False
        self._unblocked_next: dict[tuple[int, int], tuple[int, int] | None] = {}
        self._unblocked_goal_seed: tuple[int, int] | None = None
        self._clear_obstacle_state()

        self.state = "NO_REF"
        self._blocked_streak = 0
        self._force_replan = True
        self._last_replan_t = 0.0

    def request_replan(self):
        self._force_replan = True
        self._blocked_streak = 0

    def set_reference(self, ref: ReferenceMaze | None):
        self.reset()
        if ref is None:
            return
        self.ref_shape = ref.maze_mask.shape[:2]
        self.ref_maze_mask = ref.maze_mask.copy()
        self.ref_arena_mask = (
            ref.arena_mask.copy()
            if ref.arena_mask is not None
            else np.full(self.ref_shape, 255, dtype=np.uint8)
        )
        self.ref_centerline_xy, self.ref_dist_map, self.ref_tape_half_w = _compute_maze_geometry(
            self.ref_maze_mask
        )
        self.keepout_mask_ref = np.zeros(self.ref_shape, dtype=np.uint8)
        self._raw_obs_mask_ref = np.zeros(self.ref_shape, dtype=np.uint8)

        det = detect_goal_box(
            self.ref_maze_mask,
            self.ref_centerline_xy,
            self.ref_tape_half_w,
            car_info=None,
            dist_map=self.ref_dist_map,
        )
        if det is not None:
            self.goal_ref, self.goal_radius_ref = det
            self.state = "NO_CAR"
            print(
                f"[Planner] Ref GOAL locked at ({self.goal_ref[0]:.1f}, {self.goal_ref[1]:.1f}) "
                f"(r={self.goal_radius_ref:.1f}px, TapeHW={self.ref_tape_half_w:.1f}px)"
            )
        else:
            self.state = "NO_GOAL_BOX"
            print("[Planner] WARNING: Could not detect GOAL BOX on reference maze mask.")

    def _ensure_unblocked_dijkstra(self):
        if self._unblocked_loaded:
            return
        self._unblocked_loaded = True
        if self.ref_maze_mask is None or self.ref_dist_map is None or self.goal_ref is None:
            self._unblocked_next = {}
            self._unblocked_goal_seed = None
            return
        max_goal_snap = max(self.goal_radius_ref * 1.1, 2.5 * self.ref_tape_half_w)
        self._unblocked_next, self._unblocked_goal_seed = _solve_dijkstra_from_goal(
            self.ref_maze_mask,
            self.ref_dist_map,
            self.goal_ref,
            self.ref_tape_half_w,
            max_goal_snap_px=max_goal_snap,
        )

    def _compute_unblocked_diag_route(
        self,
        car_pos_ref: np.ndarray,
        car_heading_ref: float,
        car_radius_ref: float,
    ) -> tuple[list[np.ndarray], np.ndarray | None, str]:
        self._ensure_unblocked_dijkstra()
        if (
            self.ref_shape is None
            or self.ref_maze_mask is None
            or self.ref_dist_map is None
            or self.goal_ref is None
            or not self._unblocked_next
            or self._unblocked_goal_seed is None
        ):
            return [], None, "GOAL_UNREACHABLE"

        seed = find_front_line_seed(
            self.ref_maze_mask,
            self.ref_dist_map,
            None,
            car_pos_ref,
            car_heading_ref,
            car_radius_ref,
            self.ref_tape_half_w,
            self._unblocked_next,
        )
        max_seed_dist = max(3.5 * car_radius_ref, 4.0 * self.ref_tape_half_w)
        if seed is None:
            seed = _find_nearest_clear_reachable_seed(
                self._unblocked_next, car_pos_ref, None, max_seed_dist
            )

        if seed is None:
            ys, xs = np.where(self.ref_maze_mask > 0)
            if len(xs) == 0:
                return [], None, "EMPTY_MAZE"
            all_pts = np.column_stack((xs, ys)).astype(np.float32)
            min_d = float(np.min(np.linalg.norm(all_pts - car_pos_ref, axis=1)))
            return [], None, ("OFF_TAPE" if min_d > max_seed_dist else "TAPE_GAP")

        snap_r = max(2, int(round(0.6 * self.ref_tape_half_w)))
        seed_xy = np.array([float(seed[0]), float(seed[1])], dtype=np.float32)
        front_entry = snap_to_line_center(seed_xy, self.ref_dist_map, snap_r)

        pixel_path: list[list[float]] = []
        cur: tuple[int, int] | None = seed
        while cur is not None:
            pixel_path.append([float(cur[0]), float(cur[1])])
            cur = self._unblocked_next[cur]

        if len(pixel_path) < 2:
            return [self.goal_ref.astype(np.float32)], front_entry, ""

        corners = simplify_path_on_line(
            pixel_path,
            self.ref_maze_mask,
            self.ref_dist_map,
            tape_half_w=self.ref_tape_half_w,
            car_radius_px=car_radius_ref,
            centerline_xy=self.ref_centerline_xy,
        )
        if not corners:
            corners = [self.goal_ref.astype(np.float32)]
        else:
            corners[-1] = self.goal_ref.astype(np.float32)

        min_turn_deg = float(getattr(config, "MIN_TURN_ANGLE_DEG", DEFAULT_MIN_TURN_ANGLE_DEG))
        if len(corners) >= 2:
            v_entry = corners[0] - car_pos_ref
            v_corr = corners[1] - corners[0]
            n_e = float(np.linalg.norm(v_entry))
            n_c = float(np.linalg.norm(v_corr))
            if n_e > 1e-3 and n_c > 1e-3:
                cos_e = max(-1.0, min(1.0, float(np.dot(v_entry / n_e, v_corr / n_c))))
                if (
                    math.degrees(math.acos(cos_e)) < 0.65 * min_turn_deg
                    and segment_stays_on_maze(corners[0], corners[1], self.ref_maze_mask)
                ):
                    corners.pop(0)

        return corners, front_entry, ""

    def _select_best_bypass_for_span(
        self,
        nodes: list[np.ndarray],
        node_blocked: list[bool],
        from_idx: int,
        j_min: int,
        free_space_full: np.ndarray,
        free_dist_full: np.ndarray,
        car_radius_ref: float,
        car_heading_ref: float,
    ) -> BypassSegment:
        n_nodes = len(nodes)
        from_pt = nodes[from_idx].astype(np.float32)
        if node_blocked[from_idx] or node_blocked[j_min] or (
            j_min == n_nodes - 1 and self.state == "GOAL_BLOCKED"
        ):
            return BypassSegment(
                from_cp_idx=from_idx - 1,
                to_cp_idx=j_min - 1,
                from_pt_ref=from_pt,
                to_pt_ref=nodes[j_min].astype(np.float32),
                found=False,
            )

        max_skip = max(0, int(getattr(config, "BYPASS_MAX_SKIP_CPS", DEFAULT_BYPASS_MAX_SKIP_CPS)))
        j_max = j_min
        for k in range(j_min + 1, min(n_nodes, j_min + max_skip + 1)):
            if node_blocked[k] or (k == n_nodes - 1 and self.state == "GOAL_BLOCKED"):
                break
            j_max = k

        in_heading = (
            car_heading_ref
            if from_idx == 0
            else _vec_heading(nodes[from_idx - 1], nodes[from_idx])
        )
        out_heading_eval = (
            _vec_heading(nodes[j_max], nodes[j_max + 1]) if j_max < n_nodes - 1 else None
        )

        candidates: list[tuple[float, int, list[np.ndarray]]] = []
        for j in range(j_min, j_max + 1):
            to_pt = nodes[j].astype(np.float32)
            out_heading_j = _vec_heading(nodes[j], nodes[j + 1]) if j < n_nodes - 1 else None
            pts = compute_free_space_bypass(
                from_pt,
                to_pt,
                free_space_full,
                car_radius_ref,
                in_heading=in_heading,
                out_heading=out_heading_j,
                free_dist_full=free_dist_full,
            )
            if pts is None or len(pts) < 2:
                continue
            stitched = list(pts) + [nodes[k].astype(np.float32) for k in range(j + 1, j_max + 1)]
            score = _score_bypass_polyline(
                stitched, in_heading, out_heading_eval, car_radius_ref, free_dist_full
            )
            candidates.append((score, j, pts))

        if not candidates:
            return BypassSegment(
                from_cp_idx=from_idx - 1,
                to_cp_idx=j_min - 1,
                from_pt_ref=from_pt,
                to_pt_ref=nodes[j_min].astype(np.float32),
                found=False,
            )

        min_score = min(c[0] for c in candidates)
        tie_eps = max(6.0, 0.35 * max(car_radius_ref, 6.0))
        tied = [c for c in candidates if c[0] <= min_score + tie_eps]
        _, best_j, best_pts = max(tied, key=lambda c: c[1])

        return BypassSegment(
            from_cp_idx=from_idx - 1,
            to_cp_idx=best_j - 1,
            from_pt_ref=from_pt,
            to_pt_ref=nodes[best_j].astype(np.float32),
            points_ref=best_pts,
            detour_wps_ref=best_pts[1:-1],
            found=True,
        )

    def _evaluate_diag_and_bypasses(
        self,
        keepout_mask: np.ndarray,
        raw_obs_mask: np.ndarray | None,
        car_radius_ref: float,
        car_heading_ref: float,
        force_bypass_recompute: bool = False,
    ):
        if (
            self.ref_shape is None
            or self.ref_maze_mask is None
            or self.start_ref is None
            or not self._diag_checkpoints_ref
        ):
            self._diag_path_ref = None
            self._diag_blocked_flags = None
            self._diag_cp_blocked = []
            self._bypass_segments = []
            self._last_bypass_raw_spans = []
            self._effective_waypoints_ref = []
            self._blocked_px_count = 0
            self._block_reason = self._diag_fail_reason or self.state
            return

        rh, rw = self.ref_shape
        clear_of_obs = cv2.bitwise_not(keepout_mask)
        arena_mask = (
            self.ref_arena_mask
            if self.ref_arena_mask is not None
            else np.full((rh, rw), 255, dtype=np.uint8)
        )
        free_space_full = cv2.bitwise_and(arena_mask, clear_of_obs)

        nodes: list[np.ndarray] = [self.start_ref] + self._diag_checkpoints_ref
        n_nodes = len(nodes)
        node_blocked = [_point_in_mask(pt, keepout_mask) for pt in nodes]
        self._diag_cp_blocked = node_blocked[1:]

        seg_blocked: list[bool] = []
        sample_parts: list[np.ndarray] = []
        for i in range(n_nodes - 1):
            seg_pts = _sample_segment_points(nodes[i], nodes[i + 1], include_end=(i == n_nodes - 2))
            if len(seg_pts) > 0:
                sample_parts.append(seg_pts)
            seg_blocked.append(not _segment_clear_fine(nodes[i], nodes[i + 1], clear_of_obs))

        if sample_parts:
            diag_path = np.vstack(sample_parts).astype(np.float32)
            px = np.clip(np.round(diag_path[:, 0]).astype(np.int32), 0, rw - 1)
            py = np.clip(np.round(diag_path[:, 1]).astype(np.int32), 0, rh - 1)
            blocked_flags = keepout_mask[py, px] > 0
            raw_hit = (raw_obs_mask[py, px] > 0) if raw_obs_mask is not None else np.zeros_like(blocked_flags)
            self._diag_path_ref = diag_path
            self._diag_blocked_flags = blocked_flags
            self._blocked_px_count = int(np.count_nonzero(blocked_flags))
        else:
            blocked_flags = np.zeros(0, dtype=bool)
            raw_hit = np.zeros(0, dtype=bool)
            self._diag_path_ref = None
            self._diag_blocked_flags = None
            self._blocked_px_count = 0

        if self.state == "GOAL_BLOCKED" and self.goal_ref is not None:
            is_raw = _goal_disk_has_raw_obs(
                self.goal_ref, self.goal_radius_ref, self.ref_maze_mask, raw_obs_mask
            )
            self._block_reason = "GOAL:OBS" if is_raw else "GOAL:CLR"
        elif len(blocked_flags) > 0 and blocked_flags[0]:
            self._block_reason = "START:OBS" if raw_hit[0] else "START:CLR"
        elif bool(np.any(raw_hit & blocked_flags)):
            self._block_reason = "OBS"
        elif bool(np.any(blocked_flags)):
            self._block_reason = "CLR"
        else:
            self._block_reason = self._diag_fail_reason or "NO_PATH"

        # Minimal contiguous blocked spans: from last unblocked node -> first unblocked node
        raw_spans: list[tuple[int, int]] = []
        i = 0
        while i < n_nodes - 1:
            if not seg_blocked[i] and not node_blocked[i + 1]:
                i += 1
                continue
            from_idx = i
            j = i + 1
            while j < n_nodes and node_blocked[j]:
                j += 1
            if j >= n_nodes:
                raw_spans.append((from_idx, n_nodes - 1))
                break
            raw_spans.append((from_idx, j))
            i = j

        now_t = time.monotonic()
        retry_interval_s = float(getattr(config, "REPLAN_RETRY_INTERVAL_S", DEFAULT_REPLAN_RETRY_INTERVAL_S))
        need_bypass = force_bypass_recompute or (raw_spans != self._last_bypass_raw_spans)
        if not need_bypass:
            for seg in self._bypass_segments:
                if seg.found:
                    if not _all_segments_clear(seg.points_ref, free_space_full):
                        need_bypass = True
                        break
                elif (now_t - self._last_bypass_attempt_t) >= retry_interval_s:
                    need_bypass = True
                    break

        if need_bypass:
            self._last_bypass_raw_spans = list(raw_spans)
            self._last_bypass_attempt_t = now_t
            free_dist_full = cv2.distanceTransform(free_space_full, cv2.DIST_L2, 5)
            new_bypasses: list[BypassSegment] = []
            covered_until = -1
            for from_idx, j_min in raw_spans:
                if from_idx < covered_until:
                    continue
                seg = self._select_best_bypass_for_span(
                    nodes,
                    node_blocked,
                    from_idx,
                    j_min,
                    free_space_full,
                    free_dist_full,
                    car_radius_ref,
                    car_heading_ref,
                )
                new_bypasses.append(seg)
                if seg.found:
                    covered_until = seg.to_cp_idx + 1
            self._bypass_segments = new_bypasses

        # Build stitched controller-ready waypoint sequence: [C... -> D... -> C... -> GOAL]
        span_by_from_node = {seg.from_cp_idx + 1: seg for seg in self._bypass_segments}
        eff: list[np.ndarray] = []
        cur_node = 0
        while cur_node < n_nodes:
            if cur_node > 0:
                eff.append(nodes[cur_node].copy())
            seg = span_by_from_node.get(cur_node)
            if seg is not None and seg.found:
                eff.extend([p.copy() for p in seg.detour_wps_ref])
                cur_node = seg.to_cp_idx + 1
            else:
                cur_node += 1
        self._effective_waypoints_ref = eff

    def _build_keepout_masks(
        self,
        obs_result: ObstacleResult | None,
        car_radius_ref: float,
    ) -> tuple[np.ndarray, np.ndarray, bool]:
        assert self.ref_shape is not None
        rh, rw = self.ref_shape
        if obs_result is None or not obs_result.valid:
            raw_prev = self._raw_obs_mask_ref if self._raw_obs_mask_ref is not None else np.zeros((rh, rw), dtype=np.uint8)
            ko_prev = self.keepout_mask_ref if self.keepout_mask_ref is not None else np.zeros((rh, rw), dtype=np.uint8)
            return raw_prev, ko_prev, self._has_keepout

        if obs_result.path_blob_mask_ref.shape != (rh, rw) or obs_result.off_path_mask_ref.shape != (rh, rw):
            empty = np.zeros((rh, rw), dtype=np.uint8)
            return empty, empty.copy(), False

        raw_obs = cv2.bitwise_or(obs_result.path_blob_mask_ref, obs_result.off_path_mask_ref)

        # Fill each detected ObstacleBlob's full bbox_ref (x, y, w, h) so the solid body
        # of the obstacle (not just the tape pixels under it) is marked blocked.
        if bool(getattr(config, "OBSTACLE_KEEPOUT_USE_BBOX", DEFAULT_OBSTACLE_KEEPOUT_USE_BBOX)):
            for blob in getattr(obs_result, "blobs", ()):
                bbox = getattr(blob, "bbox_ref", None)
                if bbox is None or len(bbox) != 4:
                    continue
                bx, by, bw, bh = bbox
                if bw <= 0 or bh <= 0:
                    continue
                x0 = max(0, min(rw - 1, int(bx)))
                y0 = max(0, min(rh - 1, int(by)))
                x1 = max(x0 + 1, min(rw, int(bx + bw)))
                y1 = max(y0 + 1, min(rh, int(by + bh)))
                raw_obs[y0:y1, x0:x1] = 255

        if cv2.countNonZero(raw_obs) == 0:
            self.last_clearance_px = 0
            zero_ko = (
                self.keepout_mask_ref
                if (not self._has_keepout and self.keepout_mask_ref is not None)
                else np.zeros((rh, rw), dtype=np.uint8)
            )
            return raw_obs, zero_ko, False

        clr_scale = float(getattr(config, "OBSTACLE_CLEARANCE_SCALE", DEFAULT_OBSTACLE_CLEARANCE_SCALE))
        base_r = car_radius_ref if car_radius_ref > 0.0 else max(3.0, 2.5 * self.ref_tape_half_w)
        clr_px = max(2, int(round(clr_scale * base_r)))
        self.last_clearance_px = clr_px
        shape_flag = (
            cv2.MORPH_RECT
            if bool(getattr(config, "OBSTACLE_KEEPOUT_RECT", DEFAULT_OBSTACLE_KEEPOUT_RECT))
            else cv2.MORPH_ELLIPSE
        )
        k = cv2.getStructuringElement(shape_flag, (2 * clr_px + 1, 2 * clr_px + 1))
        return raw_obs, cv2.dilate(raw_obs, k), True

    def _active_route_blocked(self, car_pos_ref: np.ndarray, keepout_mask: np.ndarray) -> bool:
        if not self.waypoints_ref:
            return False
        clear_of_obs = cv2.bitwise_not(keepout_mask)
        if not segment_stays_on_maze(car_pos_ref, self.waypoints_ref[0], clear_of_obs):
            return True
        for i in range(len(self.waypoints_ref) - 1):
            if not segment_stays_on_maze(self.waypoints_ref[i], self.waypoints_ref[i + 1], clear_of_obs):
                return True
        return False

    def _car_drifted_off_route(self, car_pos_ref: np.ndarray, car_radius_ref: float) -> bool:
        if not self.waypoints_ref or self.start_ref is None:
            return False
        drift_lim = float(getattr(config, "PLAN_REPLAN_DRIFT_RADII", DEFAULT_PLAN_REPLAN_DRIFT_RADII)) * max(
            car_radius_ref, 1.0
        )
        min_d = closest_point_on_segment(car_pos_ref, self.start_ref, self.waypoints_ref[0])[1]
        for i in range(len(self.waypoints_ref) - 1):
            d = closest_point_on_segment(car_pos_ref, self.waypoints_ref[i], self.waypoints_ref[i + 1])[1]
            if d < min_d:
                min_d = d
        return min_d > drift_lim

    def _make_result(self, state_override: str | None = None) -> PlanResult:
        state_val = state_override if state_override is not None else self.state
        if state_val == "READY":
            eff = [wp.copy() for wp in self.waypoints_ref]
        else:
            eff = [wp.copy() for wp in self._effective_waypoints_ref]
        return PlanResult(
            state=state_val,
            goal_ref=self.goal_ref.copy() if self.goal_ref is not None else None,
            goal_radius_ref=float(self.goal_radius_ref),
            start_ref=self.start_ref.copy() if self.start_ref is not None else None,
            front_entry_ref=self.front_entry_ref.copy() if self.front_entry_ref is not None else None,
            waypoints_ref=[wp.copy() for wp in self.waypoints_ref],
            keepout_mask_ref=(
                self.keepout_mask_ref
                if (self._obstacles_enabled and self._has_keepout)
                else None
            ),
            clearance_px_ref=self.last_clearance_px if self._obstacles_enabled else 0,
            tape_half_w_ref=self.ref_tape_half_w,
            diag_path_ref=self._diag_path_ref.copy() if self._diag_path_ref is not None else None,
            diag_blocked_flags=(
                self._diag_blocked_flags.copy() if self._diag_blocked_flags is not None else None
            ),
            diag_checkpoints_ref=[cp.copy() for cp in self._diag_checkpoints_ref],
            diag_cp_blocked=list(self._diag_cp_blocked),
            bypass_segments=[
                BypassSegment(
                    from_cp_idx=s.from_cp_idx,
                    to_cp_idx=s.to_cp_idx,
                    from_pt_ref=s.from_pt_ref.copy(),
                    to_pt_ref=s.to_pt_ref.copy(),
                    points_ref=[p.copy() for p in s.points_ref],
                    detour_wps_ref=[p.copy() for p in s.detour_wps_ref],
                    found=s.found,
                )
                for s in self._bypass_segments
            ],
            effective_waypoints_ref=eff,
            block_reason=self._block_reason,
            blocked_px_count=self._blocked_px_count,
            obstacles_enabled=self._obstacles_enabled,
        )

    def update(
        self,
        ref: ReferenceMaze | None,
        obs_result: ObstacleResult | None,
        car_info: CarInfo | None,
        H_ref_to_curr: np.ndarray | None,
        cam_status: str,
        obstacles_enabled: bool | None = None,
    ) -> PlanResult:
        if obstacles_enabled is not None and bool(obstacles_enabled) != self._obstacles_enabled:
            self.set_obstacles_enabled(obstacles_enabled)

        if ref is None:
            if self.ref_maze_mask is not None:
                self.reset()
            return self._make_result("NO_REF")

        if self.ref_maze_mask is None or self.ref_shape != ref.maze_mask.shape[:2]:
            self.set_reference(ref)

        if self.goal_ref is None:
            return self._make_result("NO_GOAL_BOX")

        if cam_status == "LOST" or H_ref_to_curr is None:
            return self._make_result("CAM_LOST")

        rh, rw = self.ref_shape
        is_identity = cam_status == "OK" and np.allclose(H_ref_to_curr, np.eye(3), atol=1e-4)
        if is_identity:
            H_curr_to_ref = np.eye(3, dtype=np.float64)
        else:
            try:
                H_curr_to_ref = np.linalg.inv(H_ref_to_curr)
                H_curr_to_ref /= float(H_curr_to_ref[2, 2])
            except np.linalg.LinAlgError:
                return self._make_result("CAM_LOST")
            if not homography_is_valid(H_curr_to_ref, rw, rh):
                return self._make_result("CAM_LOST")

        car_radius_ref = 0.0
        car_pos_ref = None
        car_heading_ref = 0.0
        if car_info is not None:
            car_pos_ref = warp_points_homography(car_info.ground_center, H_curr_to_ref)[0]
            car_heading_ref = _wrap_angle(
                _warp_heading_with_homography(H_curr_to_ref, car_info.ground_center, car_info.heading_rad)
            )
            car_radius_ref = float(car_info.radius_px) * compute_homography_local_scale(
                H_curr_to_ref, car_info.ground_center
            )

        if self._obstacles_enabled:
            self._raw_obs_mask_ref, self.keepout_mask_ref, self._has_keepout = self._build_keepout_masks(
                obs_result, car_radius_ref
            )
        elif self._has_keepout:
            self._clear_obstacle_state()

        if car_pos_ref is None:
            return self._make_result("NO_CAR")

        assert self.ref_maze_mask is not None and self.ref_dist_map is not None
        now_t = time.monotonic()
        replan_streak_lim = int(getattr(config, "REPLAN_BLOCKED_FRAMES", DEFAULT_REPLAN_BLOCKED_FRAMES))
        retry_interval_s = float(getattr(config, "REPLAN_RETRY_INTERVAL_S", DEFAULT_REPLAN_RETRY_INTERVAL_S))

        need_replan = False
        if self._force_replan:
            need_replan = True
        elif self.state in ("BLOCKED", "GOAL_BLOCKED"):
            if (now_t - self._last_replan_t) >= retry_interval_s:
                need_replan = True
        elif not self.waypoints_ref:
            need_replan = True
        elif self._car_drifted_off_route(car_pos_ref, car_radius_ref):
            print("[Planner] Car moved off route — replanning from current pose.")
            need_replan = True
        elif (
            self._obstacles_enabled
            and self._has_keepout
            and self.keepout_mask_ref is not None
            and self._active_route_blocked(car_pos_ref, self.keepout_mask_ref)
        ):
            self._blocked_streak += 1
            if self._blocked_streak >= replan_streak_lim:
                print(f"[Planner] Active path hit keep-out for {self._blocked_streak} frames — replanning.")
                need_replan = True
        else:
            self._blocked_streak = 0

        if need_replan:
            self._force_replan = False
            self._blocked_streak = 0
            self._last_replan_t = now_t
            self.start_ref = car_pos_ref.copy()

            active_keepout = (
                self.keepout_mask_ref if (self._obstacles_enabled and self._has_keepout) else None
            )
            wps, front_entry, status = build_maze_path_to_goal(
                ref_maze_mask=self.ref_maze_mask,
                ref_dist_map=self.ref_dist_map,
                keepout_mask=active_keepout,
                centerline_xy=self.ref_centerline_xy,
                start_ground_pos=car_pos_ref,
                start_heading_rad=car_heading_ref,
                goal_pos=self.goal_ref,
                goal_radius=self.goal_radius_ref,
                car_radius_px=car_radius_ref,
                tape_half_w=self.ref_tape_half_w,
            )
            self.waypoints_ref = wps
            self.front_entry_ref = front_entry
            self.state = status
            if status == "READY":
                self._diag_path_ref = None
                self._diag_blocked_flags = None
                self._diag_checkpoints_ref = []
                self._diag_cp_blocked = []
                self._bypass_segments = []
                self._last_bypass_raw_spans = []
                self._effective_waypoints_ref = [wp.copy() for wp in wps]
                self._diag_fail_reason = ""
                self._block_reason = ""
                self._blocked_px_count = 0
                obs_info = f"clearance={self.last_clearance_px}px" if self._obstacles_enabled else "obs=OFF"
                print(f"[Planner] Route solved: {len(wps)} waypoints ({obs_info}).")
            elif self._obstacles_enabled and self.keepout_mask_ref is not None:
                diag_cps, diag_front, fail_reason = self._compute_unblocked_diag_route(
                    car_pos_ref, car_heading_ref, car_radius_ref
                )
                self._diag_checkpoints_ref = diag_cps
                self._diag_fail_reason = fail_reason
                if diag_front is not None:
                    self.front_entry_ref = diag_front
                self._evaluate_diag_and_bypasses(
                    self.keepout_mask_ref,
                    self._raw_obs_mask_ref,
                    car_radius_ref,
                    car_heading_ref,
                    force_bypass_recompute=True,
                )
                n_found = sum(1 for b in self._bypass_segments if b.found)
                byp_tags = ",".join(
                    f"{'START' if b.from_cp_idx < 0 else f'C{b.from_cp_idx}'}->C{b.to_cp_idx}"
                    for b in self._bypass_segments
                    if b.found
                )
                print(
                    f"[Planner] State -> {status} ({self._block_reason}, "
                    f"CPs={len(self._diag_checkpoints_ref)}, bypass={n_found}/{len(self._bypass_segments)}"
                    f"{f' [{byp_tags}]' if byp_tags else ''}, "
                    f"blocked_px={self._blocked_px_count}, clearance={self.last_clearance_px}px)."
                )
            else:
                self._diag_path_ref = None
                self._diag_blocked_flags = None
                self._diag_checkpoints_ref = []
                self._diag_cp_blocked = []
                self._bypass_segments = []
                self._last_bypass_raw_spans = []
                self._effective_waypoints_ref = []
                self._diag_fail_reason = "NO_PATH"
                self._block_reason = "NO_PATH"
                self._blocked_px_count = 0
                print(f"[Planner] State -> {status} (NO_PATH, obs=OFF).")
        elif (
            self._obstacles_enabled
            and self.state in ("BLOCKED", "GOAL_BLOCKED")
            and self.keepout_mask_ref is not None
        ):
            self._evaluate_diag_and_bypasses(
                self.keepout_mask_ref,
                self._raw_obs_mask_ref,
                car_radius_ref,
                car_heading_ref,
                force_bypass_recompute=False,
            )

        return self._make_result()


def _draw_label_box(
    canvas: np.ndarray,
    text: str,
    x: int,
    y: int,
    color: tuple[int, int, int],
    font_scale: float = 0.44,
) -> None:
    ch, cw = canvas.shape[:2]
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1)
    tx = max(4, min(cw - tw - 6, x))
    ty = max(th + 5, min(ch - 32, y))
    cv2.rectangle(canvas, (tx - 3, ty - th - 3), (tx + tw + 3, ty + 3), (15, 15, 15), -1)
    cv2.putText(canvas, text, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, font_scale, color, 1, cv2.LINE_AA)


def _draw_dashed_polyline(
    canvas: np.ndarray,
    pts: list[tuple[int, int]],
    color: tuple[int, int, int],
    dash_px: float = 10.0,
    gap_px: float = 6.0,
    thickness: int = 2,
) -> None:
    if len(pts) < 2:
        return
    period = dash_px + gap_px
    dist_accum = 0.0
    for i in range(len(pts) - 1):
        x0, y0 = float(pts[i][0]), float(pts[i][1])
        x1, y1 = float(pts[i + 1][0]), float(pts[i + 1][1])
        seg_len = math.hypot(x1 - x0, y1 - y0)
        if seg_len < 1.0:
            continue
        ux, uy = (x1 - x0) / seg_len, (y1 - y0) / seg_len
        pos = 0.0
        while pos < seg_len:
            phase = dist_accum % period
            if phase < dash_px:
                run = min(dash_px - phase, seg_len - pos)
                p_a = (int(round(x0 + ux * pos)), int(round(y0 + uy * pos)))
                p_b = (int(round(x0 + ux * (pos + run))), int(round(y0 + uy * (pos + run))))
                cv2.line(canvas, p_a, p_b, (0, 0, 0), thickness + 3, cv2.LINE_AA)
                cv2.line(canvas, p_a, p_b, color, thickness, cv2.LINE_AA)
            else:
                run = min(period - phase, seg_len - pos)
            pos += run
            dist_accum += run


def _draw_diag_path(
    canvas: np.ndarray,
    diag_path_ref: np.ndarray,
    blocked_flags: np.ndarray | None,
    block_reason: str,
    to_canvas_arr_fn,
) -> None:
    pts_i = to_canvas_arr_fn(diag_path_ref)
    n = len(pts_i)
    if n == 0:
        return
    flags = (
        np.asarray(blocked_flags, dtype=bool)
        if (blocked_flags is not None and len(blocked_flags) == n)
        else np.zeros(n, dtype=bool)
    )

    if n == 1:
        col = (0, 0, 255) if flags[0] else (255, 255, 0)
        cv2.circle(canvas, (int(pts_i[0, 0]), int(pts_i[0, 1])), 5, col, -1, cv2.LINE_AA)
        return

    seg_blocked = flags[:-1] | flags[1:]
    unblocked_runs: list[np.ndarray] = []
    blocked_runs: list[np.ndarray] = []

    start = 0
    cur_state = bool(seg_blocked[0])
    for i in range(1, len(seg_blocked)):
        st = bool(seg_blocked[i])
        if st != cur_state:
            run_pts = pts_i[start : i + 1].reshape(-1, 1, 2)
            (blocked_runs if cur_state else unblocked_runs).append(run_pts)
            start = i
            cur_state = st
    last_pts = pts_i[start : len(seg_blocked) + 1].reshape(-1, 1, 2)
    (blocked_runs if cur_state else unblocked_runs).append(last_pts)

    for run in unblocked_runs:
        cv2.polylines(canvas, [run], False, (255, 255, 0), 2, cv2.LINE_AA)

    for run in blocked_runs:
        cv2.polylines(canvas, [run], False, (0, 0, 0), 6, cv2.LINE_AA)
        cv2.polylines(canvas, [run], False, (0, 0, 255), 3, cv2.LINE_AA)

    for r_idx, run in enumerate(blocked_runs):
        mid = run[len(run) // 2, 0]
        mx, my = int(mid[0]), int(mid[1])
        cv2.circle(canvas, (mx, my), 5, (0, 0, 0), -1, cv2.LINE_AA)
        cv2.circle(canvas, (mx, my), 3, (0, 0, 255), -1, cv2.LINE_AA)
        if r_idx == 0:
            tag = f"BLOCKED ({block_reason})" if block_reason else "BLOCKED"
            _draw_label_box(canvas, tag, mx + 10, my - 10, (0, 0, 255), font_scale=0.45)


def draw_plan_overlay(
    canvas: np.ndarray,
    plan: PlanResult | None,
    ref: ReferenceMaze | None,
    H_ref_to_curr: np.ndarray | None,
    cam_status: str,
    view_mode: str,
    frame_shape: tuple[int, int],
) -> np.ndarray:
    """Draw goal box, keep-out contour, checkpoints, blocked tape, and off-line bypasses."""
    if plan is None:
        return canvas

    ch, cw = canvas.shape[:2]
    can_draw_geom = (
        ref is not None
        and view_mode in ("LIVE", "REF_ALIGNED")
        and (view_mode == "REF_ALIGNED" or (cam_status != "LOST" and H_ref_to_curr is not None))
    )

    if can_draw_geom:
        assert ref is not None
        rh, rw = ref.bgr.shape[:2]
        if view_mode == "LIVE":
            lh, lw = frame_shape
            sx, sy = float(cw) / float(max(lw, 1)), float(ch) / float(max(lh, 1))
            H_use = H_ref_to_curr
            base_w, base_h = lw, lh
        else:
            sx, sy = float(cw) / float(max(rw, 1)), float(ch) / float(max(rh, 1))
            H_use = np.eye(3, dtype=np.float64)
            base_w, base_h = rw, rh

        def _to_canvas(pt_ref: np.ndarray) -> tuple[int, int]:
            p = warp_points_homography(pt_ref, H_use)[0]
            return int(round(float(p[0]) * sx)), int(round(float(p[1]) * sy))

        def _to_canvas_arr(pts_ref: np.ndarray) -> np.ndarray:
            p = warp_points_homography(pts_ref, H_use)
            out = np.empty_like(p)
            out[:, 0] = p[:, 0] * sx
            out[:, 1] = p[:, 1] * sy
            return np.round(out).astype(np.int32)

        # 1. Keep-out clearance outline around detected obstacles (includes full bbox_ref)
        if plan.keepout_mask_ref is not None and cv2.countNonZero(plan.keepout_mask_ref) > 0:
            ko = (
                plan.keepout_mask_ref
                if view_mode == "REF_ALIGNED"
                else cv2.warpPerspective(plan.keepout_mask_ref, H_use, (base_w, base_h), flags=cv2.INTER_NEAREST)
            )
            if ko.shape[:2] != (ch, cw):
                ko = cv2.resize(ko, (cw, ch), interpolation=cv2.INTER_NEAREST)
            contours, _ = cv2.findContours(ko, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(canvas, contours, -1, (0, 140, 255), 1, cv2.LINE_AA)

        dot_r = max(3, int(round(0.65 * max(plan.tape_half_w_ref, 4.0) * sx)))

        # 2. Route: active waypoints if READY, or diagnostic tape + off-line bypass if BLOCKED
        if plan.state in ("BLOCKED", "GOAL_BLOCKED"):
            if plan.diag_path_ref is not None and len(plan.diag_path_ref) > 0:
                _draw_diag_path(
                    canvas,
                    plan.diag_path_ref,
                    plan.diag_blocked_flags,
                    plan.block_reason,
                    _to_canvas_arr,
                )
            elif plan.start_ref is not None:
                sx_i, sy_i = _to_canvas(plan.start_ref)
                tag = f"NO UNBLOCKED PATH ({plan.block_reason})" if plan.block_reason else "NO UNBLOCKED PATH"
                _draw_label_box(canvas, tag, sx_i + 10, sy_i - 8, (0, 0, 255), font_scale=0.46)

            # 2b. Off-line free-space orthogonal bypass detours around keep-out zones
            from_cp_set = {s.from_cp_idx for s in plan.bypass_segments if s.found}
            to_cp_set = {s.to_cp_idx for s in plan.bypass_segments if s.found}
            d_counter = 0
            for seg in plan.bypass_segments:
                if not seg.found or len(seg.points_ref) < 2:
                    continue
                pts_c = [_to_canvas(p) for p in seg.points_ref]
                _draw_dashed_polyline(canvas, pts_c, (0, 255, 255), dash_px=10.0, gap_px=6.0, thickness=2)
                for dw in seg.detour_wps_ref:
                    dx, dy = _to_canvas(dw)
                    dr = max(4, dot_r + 1)
                    diamond = np.array(
                        [[dx, dy - dr], [dx + dr, dy], [dx, dy + dr], [dx - dr, dy]], dtype=np.int32
                    )
                    cv2.fillConvexPoly(canvas, diamond, (0, 255, 255))
                    cv2.polylines(canvas, [diamond], True, (0, 0, 0), 1, cv2.LINE_AA)
                    _draw_label_box(canvas, f"D{d_counter}", dx + dr + 3, dy - dr + 4, (0, 255, 255), font_scale=0.42)
                    d_counter += 1

            # 2c. Nominal tape checkpoints (unblocked C#, bypass endpoints, and blocked X)
            n_cp = len(plan.diag_checkpoints_ref)
            for idx, cp in enumerate(plan.diag_checkpoints_ref):
                px, py = _to_canvas(cp)
                is_goal = idx == n_cp - 1
                is_blk = idx < len(plan.diag_cp_blocked) and plan.diag_cp_blocked[idx]
                is_from = idx in from_cp_set
                is_to = idx in to_cp_set
                lbl = "GOAL" if is_goal else f"C{idx}"

                if is_blk:
                    r_x = max(4, dot_r)
                    cv2.circle(canvas, (px, py), r_x + 1, (0, 0, 0), -1, cv2.LINE_AA)
                    cv2.circle(canvas, (px, py), r_x - 1, (0, 0, 255), -1, cv2.LINE_AA)
                    cv2.line(canvas, (px - r_x, py - r_x), (px + r_x, py + r_x), (255, 255, 255), 1, cv2.LINE_AA)
                    cv2.line(canvas, (px - r_x, py + r_x), (px + r_x, py - r_x), (255, 255, 255), 1, cv2.LINE_AA)
                    if not is_goal:
                        _draw_label_box(canvas, f"{lbl}:X", px + r_x + 3, py + 4, (0, 0, 255), font_scale=0.38)
                else:
                    if is_from:
                        cv2.circle(canvas, (px, py), dot_r + 5, (0, 0, 0), 3, cv2.LINE_AA)
                        cv2.circle(canvas, (px, py), dot_r + 5, (255, 255, 0), 2, cv2.LINE_AA)
                    if is_to:
                        cv2.circle(canvas, (px, py), dot_r + 5, (0, 0, 0), 3, cv2.LINE_AA)
                        cv2.circle(canvas, (px, py), dot_r + 5, (0, 255, 0), 2, cv2.LINE_AA)
                    dot_col = (0, 255, 0) if is_goal else (255, 220, 0)
                    cv2.circle(canvas, (px, py), dot_r + 1, (0, 0, 0), -1, cv2.LINE_AA)
                    cv2.circle(canvas, (px, py), dot_r - 1 if dot_r > 2 else dot_r, dot_col, -1, cv2.LINE_AA)
                    if not is_goal:
                        if is_from:
                            _draw_label_box(canvas, f"{lbl}(OUT)", px + dot_r + 5, py + 4, (255, 255, 0), font_scale=0.40)
                        elif is_to:
                            _draw_label_box(canvas, f"{lbl}(IN)", px + dot_r + 5, py + 4, (0, 255, 0), font_scale=0.40)
                        else:
                            cv2.putText(
                                canvas, lbl, (px + dot_r + 2, py - dot_r + 1),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.36, (0, 0, 0), 2, cv2.LINE_AA,
                            )
                            cv2.putText(
                                canvas, lbl, (px + dot_r + 2, py - dot_r + 1),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.36, (255, 255, 255), 1, cv2.LINE_AA,
                            )
        elif plan.waypoints_ref:
            pts_list = ([_to_canvas(plan.start_ref)] if plan.start_ref is not None else []) + [
                _to_canvas(wp) for wp in plan.waypoints_ref
            ]
            if len(pts_list) >= 2:
                arr = np.array(pts_list, dtype=np.int32).reshape(-1, 1, 2)
                cv2.polylines(canvas, [arr], False, (255, 255, 0), 2, cv2.LINE_AA)

            n_wp = len(plan.waypoints_ref)
            for idx, wp in enumerate(plan.waypoints_ref):
                px, py = _to_canvas(wp)
                is_goal = idx == n_wp - 1
                col = (0, 255, 0) if is_goal else (0, 165, 255) if idx == 0 else (255, 220, 0)
                cv2.circle(canvas, (px, py), dot_r, col, -1)
                lbl = "GOAL" if is_goal else f"C{idx}"
                cv2.putText(
                    canvas, lbl, (px + dot_r + 2, py - dot_r), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA
                )

        # 3. Goal box (drawn on top of path)
        if plan.goal_ref is not None:
            gx, gy = _to_canvas(plan.goal_ref)
            g_scale = compute_homography_local_scale(H_use, plan.goal_ref)
            gr = max(6, int(round(plan.goal_radius_ref * g_scale * 0.5 * (sx + sy))))
            g_col = (0, 0, 255) if plan.state == "GOAL_BLOCKED" else (0, 255, 0)
            g_txt = "GOAL BLOCKED" if plan.state == "GOAL_BLOCKED" else "GOAL BOX"
            cv2.rectangle(canvas, (gx - gr, gy - gr), (gx + gr, gy + gr), g_col, 2)
            _draw_label_box(canvas, g_txt, gx + gr + 4, gy + 5, g_col, font_scale=0.44)

        # 4. Start + front entry markers (drawn on top of path)
        if plan.start_ref is not None:
            sx_i, sy_i = _to_canvas(plan.start_ref)
            cv2.rectangle(canvas, (sx_i - dot_r, sy_i - dot_r), (sx_i + dot_r, sy_i + dot_r), (255, 0, 255), 2)
            if plan.front_entry_ref is not None:
                fx_i, fy_i = _to_canvas(plan.front_entry_ref)
                cv2.circle(canvas, (fx_i, fy_i), max(2, dot_r - 1), (255, 0, 255), -1)

    # Bottom status strip
    if plan.state == "READY":
        st_col = (0, 255, 0)
        g_str = f"({plan.goal_ref[0]:.0f},{plan.goal_ref[1]:.0f})" if plan.goal_ref is not None else "NONE"
        obs_str = f"Clr:{plan.clearance_px_ref}px" if plan.obstacles_enabled else "Obs:OFF"
        hud = (
            f"Plan:{plan.state} | WPs:{len(plan.waypoints_ref)} | Goal:{g_str} | "
            f"{obs_str} | Motors:LOCKED(0,0) | [o]obs [p]replan"
        )
    elif plan.state in ("BLOCKED", "GOAL_BLOCKED"):
        why = plan.block_reason or plan.state
        if not plan.obstacles_enabled:
            st_col = (0, 165, 255)
            hud = f"Plan:{plan.state}({why}) | Obs:OFF | Motors:LOCKED(0,0) | [o]obs [p]replan"
        else:
            n_byp = len(plan.bypass_segments)
            n_ok = sum(1 for s in plan.bypass_segments if s.found)
            n_det = sum(len(s.detour_wps_ref) for s in plan.bypass_segments if s.found)
            st_col = (0, 255, 255) if (n_byp > 0 and n_ok == n_byp) else (0, 0, 255)
            hud = (
                f"Plan:{plan.state}({why}) | CPs:{len(plan.diag_checkpoints_ref)} | "
                f"Bypass:{n_ok}/{n_byp}(D:{n_det}) | Cyan=Tape Red=Blk Yel=Detour | [o]obs [p]replan"
            )
    elif plan.state == "NO_GOAL_BOX":
        st_col = (0, 0, 255)
        hud = "Plan:NO_GOAL_BOX | Check reference maze mask | [o]obs [p]replan"
    else:
        st_col = (0, 165, 255)
        g_str = f"({plan.goal_ref[0]:.0f},{plan.goal_ref[1]:.0f})" if plan.goal_ref is not None else "NONE"
        obs_tag = "" if plan.obstacles_enabled else " | Obs:OFF"
        hud = f"Plan:{plan.state} | Goal:{g_str}{obs_tag} | Motors:LOCKED(0,0) | [o]obs [p]replan"

    cv2.rectangle(canvas, (0, ch - 26), (cw, ch), (20, 20, 20), -1)
    cv2.putText(canvas, hud, (8, ch - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.46, st_col, 1, cv2.LINE_AA)
    return canvas
