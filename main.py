import argparse
import math
import time

import cv2
import numpy as np

import config
from camera_tracker import (
    CameraTracker,
    compute_homography_local_scale,
    warp_points_homography,
)
from net_server import SharedState, start_server
from obstacle_detector import ObstacleDetector
from planner import MazePlanner, PlanResult, draw_plan_overlay, find_goal_box_center
from vision import (
    CarInfo,
    compute_car_hull_pts,
    detect_black_line,
    detect_car_from_aruco,
    get_arena_mask_from_bgr,
    odd_int,
    wrap_angle,
)
from viz import render_debug_view

VIEW_MODES = ("LIVE", "REF_ALIGNED", "DIFF_DEBUG")
WIN_NAME = "Maze Bot - Obstacle Detection (Ref Diff)"
ROT_LABELS = ("0 deg", "90 deg CW", "180 deg", "270 deg CW")

# Safety & ESP32 PWM deadband limits (match MAX_MOTOR_RAD_S = 10.0f on ESP32)
MAX_MOTOR_RAD_S = 10.0
FRAME_TIMEOUT_S = 0.5
DEADBAND_COMP_IN_PYTHON = True   # Set False if deadband remapping is done on the ESP32
ESP_PWM_MAX = 255.0              # 8-bit analogWrite (change to 1023.0 for 10-bit LEDC)
MIN_MOVE_PWM = 100.0             # Measured minimum PWM to move motors (bump to 110-120 if stalling under load)
MIN_MOVE_RAD_S = (
    ((MIN_MOVE_PWM + 0.5) / ESP_PWM_MAX) * MAX_MOTOR_RAD_S
    if DEADBAND_COMP_IN_PYTHON
    else 0.0
)

# --- Controller constants (ported directly from your Webots controller file) ---
TURN_SIGN = 1.0                  # Flip to -1.0 if yellow arrow rotates away from target
CRUISE_SPEED = 2.6               # Base forward wheel speed (rad/s); creep/steer/pivot scale from this
FACE_CENTER_TOL_DEG = 3.0        # Pivot exit window (+- deg)
REORIENT_TRIGGER_DEG = 22.0      # Stop & re-pivot if heading drifts beyond this
FINE_PIVOT_ZONE_DEG = 18.0       # Start tapering pivot speed below this angle
MAX_LATERAL_TRIM_DEG = 12.0      # Max heading trim to pull lateral error back to centerline
KP_HEADING = 1.10                # Proportional forward heading gain (rad/s per rad)

SETTLE_MAX_HOLD_S = 0.35         # Safety cap if sub-pixel ArUco jitter delays velocity settling (s)
SETTLE_LIN_VEL_RADII_S = 0.25    # Considered stopped below this speed (car radii / s)
SETTLE_YAW_VEL_DEG_S = 4.0       # Considered rotationally settled below this rate (deg / s)

# Derived actuator speeds (scaled dynamically from CRUISE_SPEED)
CREEP_SPEED = 0.29 * CRUISE_SPEED
MAX_STEER_DIFF = 0.15 * CRUISE_SPEED
PIVOT_MAX_SPEED = 0.42 * CRUISE_SPEED
PIVOT_FINE_MAX_SPEED = 0.25 * CRUISE_SPEED
PIVOT_MIN_SPEED = 0.135 * CRUISE_SPEED

PAIR_COLORS = [
    (0, 255, 0),
    (0, 200, 255),
    (255, 120, 0),
    (255, 0, 255),
    (0, 255, 255),
    (180, 255, 100),
    (255, 80, 180),
    (100, 160, 255),
]


def apply_motor_deadband(w: float) -> float:
    """Map nonzero wheel speeds into [MIN_MOVE_RAD_S, MAX_MOTOR_RAD_S] to clear ESP32 PWM deadband."""
    if not math.isfinite(w):
        return 0.0
    mag = abs(float(w))
    if mag < 1e-3:
        return 0.0
    if not DEADBAND_COMP_IN_PYTHON or MIN_MOVE_RAD_S <= 0.0:
        return math.copysign(min(MAX_MOTOR_RAD_S, mag), w)
    frac = min(1.0, mag / MAX_MOTOR_RAD_S)
    w_out = MIN_MOVE_RAD_S + frac * (MAX_MOTOR_RAD_S - MIN_MOVE_RAD_S)
    return math.copysign(min(MAX_MOTOR_RAD_S, w_out), w)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Reference-image obstacle detector for Webots / phone maze bot"
    )
    parser.add_argument("--ref", default=config.REF_SAVE_PATH, help="Path to saved reference .npz file")
    parser.add_argument("--maze-img", default=None, help="Explicit path to digital maze image (auto-detected if omitted)")
    parser.add_argument("--no-load-ref", action="store_true", help="Ignore existing saved reference .npz on startup")
    parser.add_argument("--port", type=int, default=config.PORT, help="TCP port for Webots / phone client")
    return parser.parse_args()


def rotate_image_90(img: np.ndarray, rot_k: int) -> np.ndarray:
    k = rot_k % 4
    if k == 1:
        return cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
    if k == 2:
        return cv2.rotate(img, cv2.ROTATE_180)
    if k == 3:
        return cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)
    return img


def native_to_rot_xy(rx: float, ry: float, mw: int, mh: int, rot_k: int) -> tuple[float, float]:
    k = rot_k % 4
    if k == 1:
        return float(mh - 1) - ry, rx
    if k == 2:
        return float(mw - 1) - rx, float(mh - 1) - ry
    if k == 3:
        return ry, float(mw - 1) - rx
    return rx, ry


def rot_to_native_xy(ux: float, uy: float, mw: int, mh: int, rot_k: int) -> tuple[float, float]:
    k = rot_k % 4
    if k == 1:
        return uy, float(mh - 1) - ux
    if k == 2:
        return float(mw - 1) - ux, float(mh - 1) - uy
    if k == 3:
        return float(mw - 1) - uy, ux
    return ux, uy


def warp_heading_with_homography(H: np.ndarray, pt_xy: np.ndarray, heading_rad: float) -> float:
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


def closest_point_on_segment(pt: np.ndarray, a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, float]:
    ab = b - a
    ab_len_sq = float(np.dot(ab, ab))
    if ab_len_sq < 1e-6:
        return a.copy(), float(np.linalg.norm(pt - a))
    t = max(0.0, min(1.0, float(np.dot(pt - a, ab)) / ab_len_sq))
    proj = a + t * ab
    return proj, float(np.linalg.norm(pt - proj))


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


def estimate_tape_half_w(dist_map: np.ndarray | None) -> float | None:
    if dist_map is None or float(dist_map.max()) <= 0.0:
        return None
    dil = cv2.dilate(dist_map, np.ones((3, 3), dtype=np.uint8))
    ridge = (dist_map > 0.0) & (dist_map >= dil - 1e-4)
    vals = dist_map[ridge]
    if vals.size == 0:
        return None
    return float(np.median(vals))


def has_near_collinear_points(pts: np.ndarray, eps_ratio: float = 0.05) -> bool:
    """Return True if n-1 or more points lie nearly on a single straight line."""
    arr = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
    n = len(arr)
    if n < 3:
        return True
    diff = arr[:, None, :] - arr[None, :, :]
    span = float(np.max(np.hypot(diff[:, :, 0], diff[:, :, 1])))
    if span < 1e-6:
        return True
    tol = eps_ratio * span
    for i in range(n):
        for j in range(i + 1, n):
            dx = arr[j, 0] - arr[i, 0]
            dy = arr[j, 1] - arr[i, 1]
            seg_len = math.hypot(dx, dy)
            if seg_len < 1e-6:
                continue
            perp = np.abs((arr[:, 0] - arr[i, 0]) * (-dy) + (arr[:, 1] - arr[i, 1]) * dx) / seg_len
            if int(np.count_nonzero(perp <= tol)) >= n - 1:
                return True
    return False


def _alignment_homography_is_valid(
    H: np.ndarray | None,
    src_pts: np.ndarray,
    mw: int,
    mh: int,
    lw: int,
    lh: int,
) -> bool:
    """Validate ref->live homography safely across cropped views and differing image sizes."""
    if H is None or H.shape != (3, 3) or not np.all(np.isfinite(H)) or abs(float(H[2, 2])) < 1e-8:
        return False

    Hn = H.astype(np.float64) / float(H[2, 2])
    pts = np.asarray(src_pts, dtype=np.float64).reshape(-1, 2)
    hom = (Hn @ np.hstack([pts, np.ones((len(pts), 1), dtype=np.float64)]).T).T
    if np.any(hom[:, 2] <= 1e-3):
        return False

    cx, cy = float(pts[:, 0].mean()), float(pts[:, 1].mean())
    D = float(Hn[2, 0] * cx + Hn[2, 1] * cy + Hn[2, 2])
    if abs(D) < 1e-8:
        return False
    u = float(Hn[0, 0] * cx + Hn[0, 1] * cy + Hn[0, 2]) / D
    v = float(Hn[1, 0] * cx + Hn[1, 1] * cy + Hn[1, 2]) / D
    j00 = (float(Hn[0, 0]) - u * float(Hn[2, 0])) / D
    j01 = (float(Hn[0, 1]) - u * float(Hn[2, 1])) / D
    j10 = (float(Hn[1, 0]) - v * float(Hn[2, 0])) / D
    j11 = (float(Hn[1, 1]) - v * float(Hn[2, 1])) / D
    local_scale = math.sqrt(max(abs(j00 * j11 - j01 * j10), 1e-12))

    base_scale = math.sqrt(float(max(lw * lh, 1)) / float(max(mw * mh, 1)))
    if local_scale < 0.04 * base_scale or local_scale > 25.0 * base_scale:
        return False

    hull = cv2.convexHull(pts.astype(np.float32)).reshape(-1, 2)
    if len(hull) < 3:
        return False
    proj_h = (Hn @ np.hstack([hull.astype(np.float64), np.ones((len(hull), 1), dtype=np.float64)]).T).T
    if np.any(proj_h[:, 2] <= 1e-3):
        return False
    proj_xy = proj_h[:, :2] / proj_h[:, 2:3]
    signs = []
    n_h = len(proj_xy)
    for i in range(n_h):
        a = proj_xy[(i + 1) % n_h] - proj_xy[i]
        b = proj_xy[(i + 2) % n_h] - proj_xy[(i + 1) % n_h]
        cross = float(a[0] * b[1] - a[1] * b[0])
        if abs(cross) < 1e-5:
            return False
        signs.append(cross > 0.0)
    if len(set(signs)) > 1:
        return False

    return True


def _build_live_car_mask(shape: tuple[int, int], car_info: CarInfo | None) -> np.ndarray:
    mask = np.zeros(shape, dtype=np.uint8)
    if car_info is not None:
        hull = compute_car_hull_pts(
            car_info,
            pad_px=max(3.0, 0.25 * float(car_info.radius_px)),
            base_scale=config.OBSTACLE_CAR_MASK_SCALE,
        )
        cv2.fillConvexPoly(mask, hull, 255)
    return mask


def _compute_alignment_metrics(
    H: np.ndarray,
    ref_maze_mask: np.ndarray,
    live_maze_mask: np.ndarray,
    live_arena_mask: np.ndarray,
    car_mask: np.ndarray,
    src_pts: np.ndarray,
    dst_pts: np.ndarray,
    ref_goal: np.ndarray | None,
    live_goal: np.ndarray | None,
    live_tape_hw: float,
) -> tuple[float, float | None, float]:
    """Compute IoU strictly inside the visible arena overlap, goal error, and click error."""
    mh, mw = ref_maze_mask.shape[:2]
    lh, lw = live_maze_mask.shape[:2]

    warped_ref = cv2.warpPerspective(ref_maze_mask, H, (lw, lh), flags=cv2.INTER_NEAREST)
    sheet_in_live = cv2.warpPerspective(
        np.full((mh, mw), 255, dtype=np.uint8), H, (lw, lh), flags=cv2.INTER_NEAREST
    )

    if cv2.countNonZero(live_arena_mask) > 0:
        eval_mask = (sheet_in_live > 0) & (live_arena_mask > 0) & (car_mask == 0)
    else:
        eval_mask = (sheet_in_live > 0) & (car_mask == 0)

    dk = odd_int(max(3.0, 0.7 * live_tape_hw), minimum=3)
    dil_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dk, dk))
    w_dil = cv2.dilate(warped_ref, dil_k) > 0
    l_dil = cv2.dilate(live_maze_mask, dil_k) > 0

    inter = int(np.count_nonzero(w_dil & l_dil & eval_mask))
    union = int(np.count_nonzero((w_dil | l_dil) & eval_mask))
    iou = float(inter) / float(max(union, 1))

    goal_err = None
    if ref_goal is not None and live_goal is not None:
        pg = warp_points_homography(ref_goal, H)[0]
        goal_err = float(np.linalg.norm(pg - live_goal))

    proj_pts = warp_points_homography(src_pts, H)
    click_err = float(np.mean(np.linalg.norm(proj_pts - dst_pts, axis=1)))
    return iou, goal_err, click_err


def _refine_homography_ecc(
    H_init: np.ndarray,
    ref_maze_mask: np.ndarray,
    live_maze_mask: np.ndarray,
    live_arena_mask: np.ndarray,
    car_mask: np.ndarray,
    src_pts: np.ndarray,
    dst_pts: np.ndarray,
    live_tape_hw: float,
) -> tuple[np.ndarray, bool]:
    """Coarse-to-fine ECC homography refinement over the visible, car-masked tape overlap."""
    mh, mw = ref_maze_mask.shape[:2]
    lh, lw = live_maze_mask.shape[:2]

    ref_w0 = cv2.warpPerspective(ref_maze_mask, H_init, (lw, lh), flags=cv2.INTER_LINEAR)
    sheet_in_live = cv2.warpPerspective(
        np.full((mh, mw), 255, dtype=np.uint8), H_init, (lw, lh), flags=cv2.INTER_NEAREST
    )
    ek = odd_int(max(5.0, 2.0 * live_tape_hw), minimum=5)
    sheet_eroded = cv2.erode(sheet_in_live, cv2.getStructuringElement(cv2.MORPH_RECT, (ek, ek)))

    if cv2.countNonZero(live_arena_mask) > 0:
        ecc_mask = ((sheet_eroded > 0) & (live_arena_mask > 0) & (car_mask == 0)).astype(np.uint8) * 255
    else:
        ecc_mask = ((sheet_eroded > 0) & (car_mask == 0)).astype(np.uint8) * 255
    ecc_mask[:2, :] = 0
    ecc_mask[-2:, :] = 0
    ecc_mask[:, :2] = 0
    ecc_mask[:, -2:] = 0

    if cv2.countNonZero(ecc_mask) < 500:
        return H_init, False

    live_f = live_maze_mask.astype(np.float32) / 255.0
    ref_f = ref_w0.astype(np.float32) / 255.0
    warp_delta = np.eye(3, dtype=np.float32)
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 60, 1e-4)

    try:
        for sigma in (max(2.0, 1.0 * live_tape_hw), max(1.0, 0.45 * live_tape_hw)):
            tmpl = cv2.GaussianBlur(live_f, (0, 0), sigmaX=sigma)
            inp = cv2.GaussianBlur(ref_f, (0, 0), sigmaX=sigma)
            _, warp_delta = cv2.findTransformECC(
                tmpl, inp, warp_delta, cv2.MOTION_HOMOGRAPHY, criteria, ecc_mask
            )
    except cv2.error:
        return H_init, False

    if not np.all(np.isfinite(warp_delta)):
        return H_init, False
    try:
        H_delta_inv = np.linalg.inv(warp_delta.astype(np.float64))
    except np.linalg.LinAlgError:
        return H_init, False

    H_cand = H_delta_inv @ H_init.astype(np.float64)
    if abs(float(H_cand[2, 2])) < 1e-8:
        return H_init, False
    H_cand /= float(H_cand[2, 2])

    if not _alignment_homography_is_valid(H_cand, src_pts, mw, mh, lw, lh):
        return H_init, False

    iou_init, _, _ = _compute_alignment_metrics(
        H_init, ref_maze_mask, live_maze_mask, live_arena_mask, car_mask,
        src_pts, dst_pts, None, None, live_tape_hw,
    )
    iou_cand, _, _ = _compute_alignment_metrics(
        H_cand, ref_maze_mask, live_maze_mask, live_arena_mask, car_mask,
        src_pts, dst_pts, None, None, live_tape_hw,
    )
    if iou_cand > iou_init + 0.005:
        return H_cand, True
    return H_init, False


def _compute_panel_layout(rw: int, rh: int, lw: int, lh: int) -> tuple[int, int, int, float, float, float, float]:
    target_h = float(min(560, max(lh, 360)))
    ref_w0 = float(rw) * (target_h / float(rh))
    live_w0 = float(lw) * (target_h / float(lh))
    fit_s = min(1.0, 1400.0 / max(ref_w0 + live_w0, 1.0))
    panel_h = max(100, int(round(target_h * fit_s)))
    ref_disp_w = max(100, int(round(ref_w0 * fit_s)))
    live_disp_w = max(100, int(round(live_w0 * fit_s)))
    ref_sx, ref_sy = float(ref_disp_w) / float(rw), float(panel_h) / float(rh)
    live_sx, live_sy = float(live_disp_w) / float(lw), float(panel_h) / float(lh)
    return panel_h, ref_disp_w, live_disp_w, ref_sx, ref_sy, live_sx, live_sy


def align_maze_image_to_live(
    img_path: str,
    live_frame: np.ndarray,
    car_info: CarInfo | None = None,
) -> np.ndarray | None:
    maze_img = cv2.imread(img_path, cv2.IMREAD_COLOR)
    if maze_img is None or maze_img.size == 0:
        print(f"[Ref] Failed to read maze image: {img_path}")
        return None

    mh, mw = maze_img.shape[:2]
    ref_gray = cv2.cvtColor(maze_img, cv2.COLOR_BGR2GRAY)
    _, ref_maze_mask = cv2.threshold(ref_gray, 127, 255, cv2.THRESH_BINARY_INV)
    ref_goal, _ = find_goal_box_center(ref_maze_mask, None)

    lh, lw = live_frame.shape[:2]
    live_maze_mask, live_arena_mask, _ = detect_black_line(live_frame, car_info)
    auto_live_goal, live_tape_hw = find_goal_box_center(live_maze_mask, car_info)
    car_mask = _build_live_car_mask((lh, lw), car_info)

    banner_h = 56
    preview_scale = min(1.0, float(config.DISPLAY_MAX_WIDTH) / float(max(lw, 1)))

    win = "Align Maze (Pair 4+ spread-out landmarks: REF left -> LIVE right)"
    ui = {
        "phase": "CLICK",
        "pairs": [],
        "pending_ref": None,
        "ref_rot_k": 0,
        "status_msg": "",
        "mouse_xy": None,
        "use_ecc": True,
    }

    cache = {
        "rot_k": -1, "panel_h": 0, "ref_disp_w": 0, "live_disp_w": 0,
        "ref_sx": 1.0, "ref_sy": 1.0, "live_sx": 1.0, "live_sy": 1.0,
        "ref_base": None, "live_base": None,
    }

    def _ensure_layout():
        k = ui["ref_rot_k"] % 4
        if cache["rot_k"] == k:
            return
        ref_rot = rotate_image_90(maze_img, k)
        rh, rw = ref_rot.shape[:2]
        panel_h, ref_disp_w, live_disp_w, ref_sx, ref_sy, live_sx, live_sy = _compute_panel_layout(
            rw, rh, lw, lh
        )
        cache.update(
            {
                "rot_k": k,
                "panel_h": panel_h,
                "ref_disp_w": ref_disp_w,
                "live_disp_w": live_disp_w,
                "ref_sx": ref_sx,
                "ref_sy": ref_sy,
                "live_sx": live_sx,
                "live_sy": live_sy,
                "ref_base": cv2.resize(ref_rot, (ref_disp_w, panel_h), interpolation=cv2.INTER_AREA),
                "live_base": cv2.resize(live_frame, (live_disp_w, panel_h), interpolation=cv2.INTER_AREA),
            }
        )

    def _on_mouse(event, x, y, flags, param):
        ui["mouse_xy"] = (x, y)
        if event != cv2.EVENT_LBUTTONDOWN or ui["phase"] != "CLICK":
            return
        _ensure_layout()
        panel_h = cache["panel_h"]
        ref_disp_w = cache["ref_disp_w"]
        live_disp_w = cache["live_disp_w"]
        y_rel = y - banner_h
        if not (0 <= y_rel < panel_h):
            return

        if ui["pending_ref"] is None:
            if 0 <= x < ref_disp_w:
                ux = x / cache["ref_sx"]
                uy = y_rel / cache["ref_sy"]
                rx, ry = rot_to_native_xy(ux, uy, mw, mh, ui["ref_rot_k"])
                rx = float(np.clip(rx, 0.0, mw - 1.0))
                ry = float(np.clip(ry, 0.0, mh - 1.0))
                ui["pending_ref"] = (rx, ry)
                ui["status_msg"] = ""
            else:
                ui["status_msg"] = "Click the LEFT (REF) image first for this pair."
        else:
            if ref_disp_w <= x < ref_disp_w + live_disp_w:
                lx = float(np.clip((x - ref_disp_w) / cache["live_sx"], 0.0, lw - 1.0))
                ly = float(np.clip(y_rel / cache["live_sy"], 0.0, lh - 1.0))
                ui["pairs"].append((ui["pending_ref"], (lx, ly)))
                ui["pending_ref"] = None
                ui["status_msg"] = ""
            else:
                ui["status_msg"] = "Now click the matching point on the RIGHT (LIVE) image."

    cv2.namedWindow(win, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(win, _on_mouse)

    H_raw = None
    H_refined = None
    ecc_improved = False
    collinear_warn = False
    H_result = None

    while True:
        _ensure_layout()
        panel_h = cache["panel_h"]
        ref_disp_w = cache["ref_disp_w"]
        live_disp_w = cache["live_disp_w"]
        ref_sx, ref_sy = cache["ref_sx"], cache["ref_sy"]
        live_sx, live_sy = cache["live_sx"], cache["live_sy"]
        rot_k = ui["ref_rot_k"] % 4

        if ui["phase"] == "CLICK":
            canvas = np.zeros((banner_h + panel_h, ref_disp_w + live_disp_w, 3), dtype=np.uint8)
            canvas[banner_h:, :ref_disp_w] = cache["ref_base"]
            canvas[banner_h:, ref_disp_w:] = cache["live_base"]
            cv2.line(canvas, (ref_disp_w, banner_h), (ref_disp_w, banner_h + panel_h), (255, 255, 0), 2)

            cv2.putText(
                canvas,
                f"REF (rot: {ROT_LABELS[rot_k]})",
                (8, banner_h + 22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.58, (0, 140, 255), 2, cv2.LINE_AA,
            )
            cv2.putText(
                canvas,
                "LIVE (Camera)",
                (ref_disp_w + 8, banner_h + 22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.58, (0, 200, 0), 2, cv2.LINE_AA,
            )

            if ref_goal is not None:
                ux, uy = native_to_rot_xy(float(ref_goal[0]), float(ref_goal[1]), mw, mh, rot_k)
                rgx = int(round(ux * ref_sx))
                rgy = banner_h + int(round(uy * ref_sy))
                cv2.circle(canvas, (rgx, rgy), 9, (255, 0, 255), 2)
                cv2.putText(canvas, "REF GOAL", (rgx + 11, rgy + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 0, 255), 1, cv2.LINE_AA)
            if auto_live_goal is not None:
                lgx = ref_disp_w + int(round(float(auto_live_goal[0]) * live_sx))
                lgy = banner_h + int(round(float(auto_live_goal[1]) * live_sy))
                cv2.circle(canvas, (lgx, lgy), 9, (255, 255, 0), 2)
                cv2.putText(canvas, "LIVE GOAL (auto)", (lgx + 11, lgy + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 0), 1, cv2.LINE_AA)

            for idx, (rp, lp) in enumerate(ui["pairs"]):
                color = PAIR_COLORS[idx % len(PAIR_COLORS)]
                ux, uy = native_to_rot_xy(rp[0], rp[1], mw, mh, rot_k)
                p1 = (int(round(ux * ref_sx)), banner_h + int(round(uy * ref_sy)))
                p2 = (ref_disp_w + int(round(lp[0] * live_sx)), banner_h + int(round(lp[1] * live_sy)))
                cv2.line(canvas, p1, p2, color, 1, cv2.LINE_AA)
                cv2.circle(canvas, p1, 6, color, -1)
                cv2.circle(canvas, p2, 6, color, -1)
                cv2.putText(canvas, str(idx + 1), (p1[0] + 7, p1[1] - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2, cv2.LINE_AA)
                cv2.putText(canvas, str(idx + 1), (p2[0] + 7, p2[1] - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2, cv2.LINE_AA)

            if ui["pending_ref"] is not None:
                color = PAIR_COLORS[len(ui["pairs"]) % len(PAIR_COLORS)]
                ux, uy = native_to_rot_xy(ui["pending_ref"][0], ui["pending_ref"][1], mw, mh, rot_k)
                p1 = (int(round(ux * ref_sx)), banner_h + int(round(uy * ref_sy)))
                cv2.circle(canvas, p1, 7, color, 2)
                cv2.putText(canvas, f"{len(ui['pairs']) + 1}?", (p1[0] + 8, p1[1] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2, cv2.LINE_AA)

            if ui["mouse_xy"] is not None:
                mx, my = ui["mouse_xy"]
                if banner_h <= my < banner_h + panel_h and 0 <= mx < ref_disp_w + live_disp_w:
                    cv2.line(canvas, (mx - 12, my), (mx + 12, my), (220, 220, 220), 1)
                    cv2.line(canvas, (mx, my - 12), (mx, my + 12), (220, 220, 220), 1)

            n_pairs = len(ui["pairs"])
            next_side = "RIGHT (LIVE)" if ui["pending_ref"] is not None else "LEFT (REF)"
            live_collinear = False
            if n_pairs >= 4:
                src_chk = np.array([p[0] for p in ui["pairs"]], dtype=np.float64)
                dst_chk = np.array([p[1] for p in ui["pairs"]], dtype=np.float64)
                live_collinear = has_near_collinear_points(src_chk) or has_near_collinear_points(dst_chk)

            if ui["status_msg"]:
                l1 = ui["status_msg"]
                l1_col = (0, 165, 255)
            elif live_collinear:
                l1 = f"WARNING: {n_pairs - 1}+ points nearly on 1 line! Add a point on the opposite side."
                l1_col = (0, 0, 255)
            elif n_pairs >= 4 and ui["pending_ref"] is None:
                l1 = f"Pairs: {n_pairs} READY  |  Click more corners/junctions or press Enter to preview"
                l1_col = (0, 255, 0)
            else:
                l1 = f"Pairs: {n_pairs}/4 min  |  Click pair #{n_pairs + 1} on {next_side} (spread across corners)"
                l1_col = (0, 255, 255)

            g_hint = "g=Auto goal pair | " if (ref_goal is not None and auto_live_goal is not None) else ""
            l2 = f"r/Tab=Rot REF 90CW | {g_hint}Enter=Preview | u/Bksp=Undo | ESC=Cancel"

            cv2.rectangle(canvas, (0, 0), (canvas.shape[1], banner_h), (20, 20, 20), -1)
            cv2.putText(canvas, l1, (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.54, l1_col, 1, cv2.LINE_AA)
            cv2.putText(canvas, l2, (10, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.49, (235, 235, 235), 1, cv2.LINE_AA)
            cv2.imshow(win, canvas)
        else:
            assert H_raw is not None and H_refined is not None
            H_curr = H_refined if (ui["use_ecc"] and ecc_improved) else H_raw
            src_arr = np.array([p[0] for p in ui["pairs"]], dtype=np.float32)
            dst_arr = np.array([p[1] for p in ui["pairs"]], dtype=np.float32)

            disp = live_frame.copy()
            warped_ref = cv2.warpPerspective(ref_maze_mask, H_curr, (lw, lh), flags=cv2.INTER_NEAREST)
            idx = warped_ref > 0
            if np.any(idx):
                blended = disp[idx].astype(np.float32) * 0.55 + np.array([0, 255, 0], dtype=np.float32) * 0.45
                disp[idx] = np.clip(blended, 0, 255).astype(np.uint8)

            proj_pts = warp_points_homography(src_arr, H_curr)
            for i in range(len(ui["pairs"])):
                c = PAIR_COLORS[i % len(PAIR_COLORS)]
                pd = (int(round(float(dst_arr[i, 0]))), int(round(float(dst_arr[i, 1]))))
                pp = (int(round(float(proj_pts[i, 0]))), int(round(float(proj_pts[i, 1]))))
                cv2.line(disp, pp, pd, (0, 255, 255), 2)
                cv2.circle(disp, pd, 5, c, -1)
                cv2.circle(disp, pp, 6, (255, 255, 255), 1)

            if ref_goal is not None:
                pg = warp_points_homography(ref_goal, H_curr)[0]
                pg_i = (int(round(float(pg[0]))), int(round(float(pg[1]))))
                cv2.circle(disp, pg_i, 10, (255, 0, 255), 2)
                if auto_live_goal is not None:
                    lg_i = (int(round(float(auto_live_goal[0]))), int(round(float(auto_live_goal[1]))))
                    cv2.circle(disp, lg_i, 7, (255, 255, 0), 2)
                    cv2.line(disp, pg_i, lg_i, (0, 255, 255), 2)

            iou, goal_err, click_err = _compute_alignment_metrics(
                H_curr, ref_maze_mask, live_maze_mask, live_arena_mask, car_mask,
                src_arr, dst_arr, ref_goal, auto_live_goal, live_tape_hw,
            )
            g_txt = f"{goal_err:.1f}px" if goal_err is not None else "n/a"
            mode_txt = "REFINED(ECC)" if (ui["use_ecc"] and ecc_improved) else ("RAW(ECC skipped)" if ui["use_ecc"] else "RAW(clicks)")
            warn_tag = " [COLLINEAR!]" if collinear_warn else ""
            l1 = f"Mode:{mode_txt} | IoU:{iou:.2f} | GoalErr:{g_txt} | ClickErr:{click_err:.1f}px | Pairs:{len(ui['pairs'])}{warn_tag}"
            l1_col = (0, 0, 255) if collinear_warn else (0, 255, 255)
            l2 = "Enter=Accept & Save | e=Toggle ECC | Backspace/u=Edit points | ESC=Cancel"

            overlay = disp.copy()
            cv2.rectangle(overlay, (0, 0), (disp.shape[1], banner_h), (20, 20, 20), -1)
            cv2.addWeighted(overlay, 0.6, disp, 0.4, 0, disp)
            cv2.putText(disp, l1, (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.53, l1_col, 1, cv2.LINE_AA)
            cv2.putText(disp, l2, (10, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.49, (235, 235, 235), 1, cv2.LINE_AA)

            if preview_scale < 1.0:
                disp = cv2.resize(
                    disp,
                    (int(round(lw * preview_scale)), int(round(lh * preview_scale))),
                    interpolation=cv2.INTER_AREA,
                )
            cv2.imshow(win, disp)

        k = cv2.waitKey(20) & 0xFF
        if k == 27:  # ESC
            break
        elif k in (8, 127, ord("u")):  # Backspace / Delete / u
            if ui["phase"] == "PREVIEW":
                ui["phase"] = "CLICK"
                ui["status_msg"] = ""
            elif ui["pending_ref"] is not None:
                ui["pending_ref"] = None
                ui["status_msg"] = ""
            elif ui["pairs"]:
                ui["pairs"].pop()
                ui["status_msg"] = ""
        elif ui["phase"] == "CLICK":
            if k in (ord("r"), ord("R"), 9):  # r / R / Tab -> rotate REF 90 deg CW
                ui["ref_rot_k"] = (ui["ref_rot_k"] + 1) % 4
                ui["status_msg"] = f"Rotated REF view -> {ROT_LABELS[ui['ref_rot_k']]} (existing points preserved)."
            elif k == ord("g") and ref_goal is not None and auto_live_goal is not None:
                ui["pending_ref"] = None
                ui["pairs"].append(
                    (
                        (float(ref_goal[0]), float(ref_goal[1])),
                        (float(auto_live_goal[0]), float(auto_live_goal[1])),
                    )
                )
                ui["status_msg"] = "Added auto GOAL BOX pair."
            elif k in (13, 10) and len(ui["pairs"]) >= 4 and ui["pending_ref"] is None:
                src_arr = np.array([p[0] for p in ui["pairs"]], dtype=np.float64)
                dst_arr = np.array([p[1] for p in ui["pairs"]], dtype=np.float64)
                collinear_warn = has_near_collinear_points(src_arr) or has_near_collinear_points(dst_arr)
                H_fit, _ = cv2.findHomography(src_arr, dst_arr, method=0)
                if not _alignment_homography_is_valid(H_fit, src_arr, mw, mh, lw, lh):
                    ui["status_msg"] = "Invalid/degenerate fit (collinear or folded points). Spread points across corners."
                    continue
                H_raw = H_fit.astype(np.float64) / float(H_fit[2, 2])
                H_refined, ecc_improved = _refine_homography_ecc(
                    H_raw, ref_maze_mask, live_maze_mask, live_arena_mask, car_mask,
                    src_arr.astype(np.float32), dst_arr.astype(np.float32), live_tape_hw,
                )
                iou_r, g_r, c_r = _compute_alignment_metrics(
                    H_raw, ref_maze_mask, live_maze_mask, live_arena_mask, car_mask,
                    src_arr.astype(np.float32), dst_arr.astype(np.float32), ref_goal, auto_live_goal, live_tape_hw,
                )
                iou_e, g_e, c_e = _compute_alignment_metrics(
                    H_refined, ref_maze_mask, live_maze_mask, live_arena_mask, car_mask,
                    src_arr.astype(np.float32), dst_arr.astype(np.float32), ref_goal, auto_live_goal, live_tape_hw,
                )
                print(
                    f"[Align] RAW iou={iou_r:.3f} click_err={c_r:.1f}px "
                    f"goal_err={f'{g_r:.1f}px' if g_r is not None else 'n/a'} "
                    f"collinear_warn={collinear_warn} | "
                    f"ECC({ecc_improved}) iou={iou_e:.3f} click_err={c_e:.1f}px "
                    f"goal_err={f'{g_e:.1f}px' if g_e is not None else 'n/a'}"
                )
                ui["use_ecc"] = ecc_improved
                ui["phase"] = "PREVIEW"
        elif ui["phase"] == "PREVIEW":
            if k == ord("e"):
                ui["use_ecc"] = not ui["use_ecc"]
            elif k in (13, 10):
                H_result = H_refined if (ui["use_ecc"] and ecc_improved) else H_raw
                break

    cv2.destroyWindow(win)
    return H_result


class MovementController:
    """
    Port of MovementController from your standalone Webots script.
    Uses MazePlanner's reference-space waypoints projected through CameraTracker's
    H_ref_to_curr instead of running a duplicate tracker or Dijkstra solver.
    """

    def __init__(self):
        self.paused = True  # Starts safe/stopped; press [Space] to run or pause
        self.reset()

    def reset(self):
        self._plan_sig = None
        self.checkpoints_ref: list[np.ndarray] = []
        self.visited_cps: list[bool] = []
        self.current_cp_idx = 0
        self.segment_origin_ref: np.ndarray | None = None
        self.segment_origin_cp_idx = -1

        self.prev_ground_center: np.ndarray | None = None
        self.prev_heading_rad: float | None = None
        self.prev_frame_t: float | None = None
        self.prev_H_ref_to_curr: np.ndarray | None = None
        self.settled_streak = 0
        self.phase_timer_t = 0.0
        self.last_tape_half_w: float | None = None

        self.state = "WAITING"
        self.on_line = True

        self.aim_pt: np.ndarray | None = None
        self.closest_line_pt: np.ndarray | None = None
        self.active_target_live: tuple[float, float] | None = None
        self.active_arrival_r_px = 0.0
        self.heading_err = 0.0
        self.off_line_dist = 0.0

    @staticmethod
    def _make_plan_sig(plan: PlanResult):
        if not plan.waypoints_ref:
            return None
        return tuple((round(float(p[0]), 2), round(float(p[1]), 2)) for p in plan.waypoints_ref)

    def _sync_plan(self, plan: PlanResult, ground_ref: np.ndarray | None):
        sig = self._make_plan_sig(plan)
        if sig is None or sig == self._plan_sig:
            return
        self._plan_sig = sig
        self.checkpoints_ref = [np.asarray(p, dtype=np.float32).reshape(2) for p in plan.waypoints_ref]
        self.visited_cps = [False] * len(self.checkpoints_ref)
        self.current_cp_idx = 0
        self.segment_origin_cp_idx = -1
        if plan.start_ref is not None:
            self.segment_origin_ref = np.asarray(plan.start_ref, dtype=np.float32).reshape(2)
        elif ground_ref is not None:
            self.segment_origin_ref = ground_ref.copy()
        else:
            self.segment_origin_ref = self.checkpoints_ref[0].copy()
        self.settled_streak = 0
        self.state = "FACE_CENTER"
        print(f"[Move] Loaded plan with {len(self.checkpoints_ref)} centers.")

    def _retire_up_to(self, idx: int):
        n = len(self.checkpoints_ref)
        if n == 0:
            return
        clamped = min(idx, n - 1)
        for i in range(self.current_cp_idx, clamped + 1):
            self.visited_cps[i] = True
        self.segment_origin_cp_idx = clamped
        self.segment_origin_ref = self.checkpoints_ref[clamped].copy()
        self.current_cp_idx = max(self.current_cp_idx, clamped + 1)

    def _skip_already_passed_centers(
        self,
        ground_center: np.ndarray,
        checkpoints_live: np.ndarray,
        segment_origin_live: np.ndarray,
        skip_radius_px: float,
        tape_half_w: float,
        car_radius_px: float,
    ) -> np.ndarray:
        n_cps = len(checkpoints_live)
        if self.current_cp_idx >= n_cps:
            return segment_origin_live

        best_j = -1
        best_d = skip_radius_px
        for j in range(self.current_cp_idx + 1, min(n_cps, self.current_cp_idx + 4)):
            d = float(np.linalg.norm(checkpoints_live[j] - ground_center))
            if d <= best_d:
                best_d = d
                best_j = j
        if best_j != -1:
            print(f"[Move] Reached downstream center C{best_j} — retiring earlier centers.")
            self._retire_up_to(best_j - 1)
            if 0 <= self.segment_origin_cp_idx < n_cps:
                segment_origin_live = checkpoints_live[self.segment_origin_cp_idx]

        min_along_px = 0.6 * tape_half_w
        seg_slack_px = 0.3 * tape_half_w
        max_next_off_px = 1.1 * car_radius_px

        while self.current_cp_idx < n_cps - 1:
            c_curr = checkpoints_live[self.current_cp_idx]
            c_next = checkpoints_live[self.current_cp_idx + 1]
            v_out = c_next - c_curr
            len_out = float(np.linalg.norm(v_out))
            if len_out < 1e-3:
                self._retire_up_to(self.current_cp_idx)
                segment_origin_live = checkpoints_live[self.segment_origin_cp_idx]
                continue

            dir_out = v_out / len_out
            along_out = float(np.dot(ground_center - c_curr, dir_out))
            _, d_next_seg = closest_point_on_segment(ground_center, c_curr, c_next)
            _, d_curr_seg = closest_point_on_segment(ground_center, segment_origin_live, c_curr)

            if along_out > min_along_px and d_next_seg <= min(d_curr_seg + seg_slack_px, max_next_off_px):
                print(f"[Move] Already past C{self.current_cp_idx} — advancing to C{self.current_cp_idx + 1}.")
                self._retire_up_to(self.current_cp_idx)
                segment_origin_live = checkpoints_live[self.segment_origin_cp_idx]
            else:
                break

        return segment_origin_live

    @staticmethod
    def _slow_pivot_speed(heading_err_rad: float) -> float:
        err_deg = abs(math.degrees(heading_err_rad))
        if err_deg >= FINE_PIVOT_ZONE_DEG:
            t = min(1.0, (err_deg - FINE_PIVOT_ZONE_DEG) / max(90.0 - FINE_PIVOT_ZONE_DEG, 1.0))
            mag = PIVOT_FINE_MAX_SPEED + (PIVOT_MAX_SPEED - PIVOT_FINE_MAX_SPEED) * t
        else:
            span = max(FINE_PIVOT_ZONE_DEG - FACE_CENTER_TOL_DEG, 1e-3)
            t = max(0.0, (err_deg - FACE_CENTER_TOL_DEG) / span)
            mag = PIVOT_MIN_SPEED + (PIVOT_FINE_MAX_SPEED - PIVOT_MIN_SPEED) * (t ** 1.2)
        return math.copysign(mag, TURN_SIGN * heading_err_rad)

    @staticmethod
    def _clamp_speeds(wl: float, wr: float) -> tuple[float, float]:
        return (apply_motor_deadband(wl), apply_motor_deadband(wr))

    def _clear_vis(self):
        self.aim_pt = None
        self.closest_line_pt = None
        self.active_target_live = None
        self.active_arrival_r_px = 0.0
        self.heading_err = 0.0
        self.off_line_dist = 0.0

    def step(
        self,
        plan: PlanResult | None,
        car_info: CarInfo | None,
        H_ref_to_curr: np.ndarray | None,
        cam_status: str,
        live_maze_mask: np.ndarray | None = None,
    ) -> tuple[float, float]:
        """Must be called once per NEW camera frame so settling velocity dt stays valid."""
        self._clear_vis()
        now_t = time.monotonic()

        H_step = None
        if H_ref_to_curr is not None and cam_status != "LOST":
            if self.prev_H_ref_to_curr is not None:
                try:
                    H_cand = H_ref_to_curr @ np.linalg.inv(self.prev_H_ref_to_curr)
                    if np.all(np.isfinite(H_cand)) and abs(float(H_cand[2, 2])) > 1e-8:
                        H_step = H_cand / float(H_cand[2, 2])
                except np.linalg.LinAlgError:
                    H_step = None
            self.prev_H_ref_to_curr = H_ref_to_curr.copy()
        else:
            self.prev_H_ref_to_curr = None
            self.prev_ground_center = None
            self.prev_heading_rad = None
            self.prev_frame_t = None

        if H_step is not None and self.prev_ground_center is not None:
            old_pt = self.prev_ground_center.copy()
            self.prev_ground_center = warp_points_homography(old_pt, H_step)[0]
            if self.prev_heading_rad is not None:
                self.prev_heading_rad = wrap_angle(
                    warp_heading_with_homography(H_step, old_pt, self.prev_heading_rad)
                )

        if plan is not None and plan.state == "READY" and plan.waypoints_ref:
            ground_ref = None
            if car_info is not None and H_ref_to_curr is not None and cam_status != "LOST":
                try:
                    H_curr_to_ref = np.linalg.inv(H_ref_to_curr)
                    ground_ref = warp_points_homography(
                        np.asarray(car_info.ground_center, dtype=np.float32).reshape(2),
                        H_curr_to_ref,
                    )[0]
                except np.linalg.LinAlgError:
                    ground_ref = None
            self._sync_plan(plan, ground_ref)

        if self.paused:
            self.state = "PAUSED"
            self.settled_streak = 0
            self.prev_frame_t = None
            return (0.0, 0.0)

        if cam_status == "LOST" or H_ref_to_curr is None:
            self.state = "CAMERA_LOST"
            self.settled_streak = 0
            self.prev_frame_t = None
            return (0.0, 0.0)

        if car_info is None:
            self.state = "NO_CAR"
            self.settled_streak = 0
            self.prev_frame_t = None
            return (0.0, 0.0)

        if plan is None or plan.state != "READY" or not self.checkpoints_ref:
            self.state = plan.state if plan is not None else "NO_PATH"
            self.settled_streak = 0
            self.prev_frame_t = None
            return (0.0, 0.0)

        ground_center = np.asarray(car_info.ground_center, dtype=np.float32).reshape(2)
        heading_rad = float(car_info.heading_rad)
        car_radius_px = max(float(car_info.radius_px), 1.0)

        teleport_dist_px = 3.75 * car_radius_px
        if (
            self.prev_ground_center is not None
            and float(np.linalg.norm(ground_center - self.prev_ground_center)) > teleport_dist_px
        ):
            print("[Move] Car teleport/reset detected — resetting progress (press [p] to replan if moved).")
            self.current_cp_idx = 0
            self.visited_cps = [False] * len(self.checkpoints_ref)
            self.segment_origin_cp_idx = -1
            if plan.start_ref is not None:
                self.segment_origin_ref = np.asarray(plan.start_ref, dtype=np.float32).reshape(2)
            self.prev_ground_center = None
            self.prev_heading_rad = None
            self.prev_frame_t = None
            self.settled_streak = 0
            self.state = "FACE_CENTER"

        if (
            self.prev_ground_center is not None
            and self.prev_frame_t is not None
            and self.prev_heading_rad is not None
        ):
            dt = max(1e-3, min(0.5, now_t - self.prev_frame_t))
            lin_vel_radii_s = float(np.linalg.norm(ground_center - self.prev_ground_center)) / (
                dt * car_radius_px
            )
            yaw_vel_deg_s = abs(math.degrees(wrap_angle(heading_rad - self.prev_heading_rad))) / dt
            if lin_vel_radii_s <= SETTLE_LIN_VEL_RADII_S and yaw_vel_deg_s <= SETTLE_YAW_VEL_DEG_S:
                self.settled_streak += 1
            else:
                self.settled_streak = 0
        else:
            self.settled_streak = 0

        self.prev_ground_center = ground_center.copy()
        self.prev_heading_rad = heading_rad
        self.prev_frame_t = now_t

        n_cps = len(self.checkpoints_ref)
        if n_cps == 0:
            self.state = "NO_PATH"
            return (0.0, 0.0)
        if self.current_cp_idx >= n_cps:
            self.state = "FINISHED"
            return (0.0, 0.0)

        checkpoints_live = warp_points_homography(np.vstack(self.checkpoints_ref), H_ref_to_curr)
        if not np.all(np.isfinite(checkpoints_live)):
            self.state = "CAMERA_LOST"
            return (0.0, 0.0)

        seg_origin_ref = (
            self.segment_origin_ref
            if self.segment_origin_ref is not None
            else self.checkpoints_ref[0]
        )
        segment_origin_live = warp_points_homography(seg_origin_ref, H_ref_to_curr)[0]
        if not np.all(np.isfinite(segment_origin_live)):
            self.state = "CAMERA_LOST"
            return (0.0, 0.0)

        goal_radius_px = 0.0
        if plan.goal_ref is not None:
            g_scale = compute_homography_local_scale(H_ref_to_curr, plan.goal_ref)
            goal_radius_px = float(plan.goal_radius_ref) * float(g_scale)

        if live_maze_mask is not None and cv2.countNonZero(live_maze_mask) > 0:
            dist_map = cv2.distanceTransform(live_maze_mask, cv2.DIST_L2, 5)
            hw_est = estimate_tape_half_w(dist_map)
            if hw_est is not None and hw_est > 0.0:
                self.last_tape_half_w = hw_est
        else:
            dist_map = None

        tape_half_w = (
            self.last_tape_half_w
            if (self.last_tape_half_w is not None and self.last_tape_half_w > 0.0)
            else max(1.0, 0.25 * car_radius_px)
        )

        arrival_radius_px = max(0.5 * tape_half_w, 0.5 * car_radius_px)
        slowdown_dist_px = 1.8 * car_radius_px
        plane_max_off_px = max(3.0 * tape_half_w, 1.2 * car_radius_px)
        skip_radius_px = 1.3 * arrival_radius_px
        trim_horizon_px = 2.75 * car_radius_px
        aim_lookahead_px = 1.2 * car_radius_px
        snap_r = max(2, int(round(0.5 * tape_half_w)))
        snap_max_shift_px = 0.6 * tape_half_w
        plane_rem_tol_px = 0.3 * arrival_radius_px

        if self.state != "STOP":
            segment_origin_live = self._skip_already_passed_centers(
                ground_center,
                checkpoints_live,
                segment_origin_live,
                skip_radius_px,
                tape_half_w,
                car_radius_px,
            )
            if self.current_cp_idx >= n_cps:
                self.state = "FINISHED"
                return (0.0, 0.0)

        center_a = segment_origin_live
        center_b = checkpoints_live[self.current_cp_idx]
        vec_ab = center_b - center_a
        len_ab = float(np.linalg.norm(vec_ab))
        if len_ab > 1e-3:
            dir_ab = vec_ab / len_ab
        else:
            to_b = center_b - ground_center
            n_tb = float(np.linalg.norm(to_b))
            dir_ab = (
                (to_b / n_tb)
                if n_tb > 1e-3
                else np.array([math.cos(heading_rad), math.sin(heading_rad)], dtype=np.float32)
            )

        corridor_angle_ab = math.atan2(float(dir_ab[1]), float(dir_ab[0]))

        closest_line_pt, off_line_dist = closest_point_on_segment(ground_center, center_a, center_b)
        local_on_line_thresh = tape_half_w
        if dist_map is not None:
            snapped_pt = snap_to_line_center(closest_line_pt, dist_map, search_radius=snap_r)
            if float(np.linalg.norm(snapped_pt - closest_line_pt)) <= snap_max_shift_px:
                closest_line_pt = snapped_pt
                off_line_dist = float(np.linalg.norm(ground_center - closest_line_pt))
            h_dm, w_dm = dist_map.shape
            cx_cl = max(0, min(w_dm - 1, int(round(float(closest_line_pt[0])))))
            cy_cl = max(0, min(h_dm - 1, int(round(float(closest_line_pt[1])))))
            local_hw = float(dist_map[cy_cl, cx_cl])
            if local_hw > 0.0:
                local_on_line_thresh = min(local_hw, 1.5 * tape_half_w)

        self.on_line = off_line_dist <= local_on_line_thresh
        self.closest_line_pt = closest_line_pt
        self.off_line_dist = off_line_dist
        self.active_target_live = (float(center_b[0]), float(center_b[1]))

        is_final_goal = self.current_cp_idx == n_cps - 1
        goal_stop_r = max(arrival_radius_px, goal_radius_px * 0.50)
        self.active_arrival_r_px = goal_stop_r if is_final_goal else arrival_radius_px
        dist_to_b = float(np.linalg.norm(center_b - ground_center))
        rem_along_ab = float(np.dot(center_b - ground_center, dir_ab))

        if self.state == "STOP":
            elapsed = now_t - self.phase_timer_t
            if self.settled_streak >= 2 or elapsed >= SETTLE_MAX_HOLD_S:
                self._retire_up_to(self.current_cp_idx)
                if self.current_cp_idx >= n_cps:
                    self.state = "FINISHED"
                    self.active_target_live = None
                    return (0.0, 0.0)
                self.state = "FACE_CENTER"
            return (0.0, 0.0)

        if self.state == "FACE_CENTER":
            heading_err = wrap_angle(corridor_angle_ab - heading_rad)
            self.heading_err = heading_err
            if abs(math.degrees(heading_err)) <= FACE_CENTER_TOL_DEG:
                self.state = "SETTLE"
                self.phase_timer_t = now_t
                self.settled_streak = 0
                return (0.0, 0.0)

            w_piv = self._slow_pivot_speed(heading_err)
            return self._clamp_speeds(w_piv, -w_piv)

        if self.state == "SETTLE":
            heading_err = wrap_angle(corridor_angle_ab - heading_rad)
            self.heading_err = heading_err
            elapsed = now_t - self.phase_timer_t
            if self.settled_streak >= 2 or elapsed >= SETTLE_MAX_HOLD_S:
                if abs(math.degrees(heading_err)) <= FACE_CENTER_TOL_DEG:
                    self.state = "MOVE_FORWARD"
                else:
                    self.state = "FACE_CENTER"
            return (0.0, 0.0)

        if is_final_goal:
            if dist_to_b <= goal_stop_r:
                self._retire_up_to(self.current_cp_idx)
                self.state = "FINISHED"
                self.active_target_live = None
                print("[Move] Goal reached — finished.")
                return (0.0, 0.0)
        else:
            crossed_b_plane = rem_along_ab <= plane_rem_tol_px and off_line_dist <= plane_max_off_px
            if dist_to_b <= arrival_radius_px or crossed_b_plane:
                self.state = "STOP"
                self.phase_timer_t = now_t
                self.settled_streak = 0
                return (0.0, 0.0)

        right_ab = np.array([-float(dir_ab[1]), float(dir_ab[0])], dtype=np.float32)
        signed_lat_err = float(np.dot(ground_center - closest_line_pt, right_ab))

        max_trim_rad = math.radians(MAX_LATERAL_TRIM_DEG)
        trim_rad = max(-max_trim_rad, min(max_trim_rad, math.atan2(-signed_lat_err, trim_horizon_px)))
        desired_heading = wrap_angle(corridor_angle_ab + trim_rad)
        heading_err = wrap_angle(desired_heading - heading_rad)
        self.heading_err = heading_err

        along_s = max(0.0, min(len_ab, float(np.dot(ground_center - center_a, dir_ab))))
        aim_s = min(len_ab, along_s + aim_lookahead_px)
        self.aim_pt = center_a + aim_s * dir_ab

        if abs(math.degrees(heading_err)) > REORIENT_TRIGGER_DEG and dist_to_b > arrival_radius_px:
            self.state = "FACE_CENTER"
            return (0.0, 0.0)

        self.state = "MOVE_FORWARD"

        raw_steer = TURN_SIGN * KP_HEADING * heading_err
        steer = max(-MAX_STEER_DIFF, min(MAX_STEER_DIFF, raw_steer))

        decel_factor = min(
            1.0,
            max(0.0, (dist_to_b - arrival_radius_px) / max(slowdown_dist_px, 1.0)),
        )
        fwd_speed = CREEP_SPEED + (CRUISE_SPEED - CREEP_SPEED) * decel_factor

        speed_left = max(0.0, fwd_speed + steer)
        speed_right = max(0.0, fwd_speed - steer)
        return self._clamp_speeds(speed_left, speed_right)


def _draw_controller_overlay(
    canvas: np.ndarray,
    controller: MovementController,
    live_shape: tuple[int, int],
    car_info: CarInfo | None,
) -> None:
    lh, lw = live_shape
    ch, cw = canvas.shape[:2]
    sx = float(cw) / float(max(lw, 1))
    sy = float(ch) / float(max(lh, 1))

    if controller.active_target_live is not None:
        tx = int(round(controller.active_target_live[0] * sx))
        ty = int(round(controller.active_target_live[1] * sy))
        r_vis = max(6, int(round(controller.active_arrival_r_px * 0.5 * (sx + sy))))
        cv2.circle(canvas, (tx, ty), r_vis, (0, 165, 255), 1, cv2.LINE_AA)
        cv2.circle(canvas, (tx, ty), 5, (0, 165, 255), -1, cv2.LINE_AA)

    if controller.closest_line_pt is not None:
        px = int(round(float(controller.closest_line_pt[0]) * sx))
        py = int(round(float(controller.closest_line_pt[1]) * sy))
        cv2.circle(canvas, (px, py), 4, (255, 0, 255), -1, cv2.LINE_AA)

    if controller.aim_pt is not None and car_info is not None:
        gx = int(round(float(car_info.ground_center[0]) * sx))
        gy = int(round(float(car_info.ground_center[1]) * sy))
        ax = int(round(float(controller.aim_pt[0]) * sx))
        ay = int(round(float(controller.aim_pt[1]) * sy))
        cv2.line(canvas, (gx, gy), (ax, ay), (0, 165, 255), 2, cv2.LINE_AA)
        cv2.circle(canvas, (ax, ay), 5, (0, 165, 255), -1, cv2.LINE_AA)


def _draw_motor_status_bar(
    canvas: np.ndarray,
    plan: PlanResult | None,
    wl: float,
    wr: float,
    frame_fresh: bool,
    controller: MovementController,
) -> None:
    """Replace planner.py's hardcoded Motors:LOCKED(0,0) strip with live controller telemetry."""
    if plan is None:
        return

    overrides = (
        plan.state == "READY"
        or (plan.state in ("BLOCKED", "GOAL_BLOCKED") and not plan.obstacles_enabled)
        or plan.state not in ("READY", "BLOCKED", "GOAL_BLOCKED", "NO_GOAL_BOX")
    )
    if not overrides:
        return

    ch, cw = canvas.shape[:2]
    cp_total = len(controller.checkpoints_ref)
    cp_done = sum(1 for v in controller.visited_cps if v)

    if not frame_fresh:
        st_txt = "TOUT"
        st_col = (0, 0, 255)
    elif controller.state in ("MOVE_FORWARD", "FINISHED"):
        st_txt = controller.state
        st_col = (0, 255, 0)
    elif controller.state == "PAUSED":
        st_txt = "PAUSED"
        st_col = (0, 220, 255)
    else:
        st_txt = controller.state
        st_col = (0, 165, 255)

    if plan.state == "READY":
        line_tag = "LINE" if controller.on_line else "TRIM"
        err_deg = math.degrees(controller.heading_err)
        hud = (
            f"READY | CP:{cp_done}/{cp_total} | {st_txt} | {line_tag} "
            f"Err:{err_deg:+.1f}d | M:({wl:.2f},{wr:.2f}) | [spc]run [o]obs [p]replan"
        )
    elif plan.state in ("BLOCKED", "GOAL_BLOCKED"):
        why = plan.block_reason or plan.state
        hud = f"{plan.state}({why}) | Obs:OFF | {st_txt} | M:({wl:.2f},{wr:.2f}) | [spc]run [o]obs [p]replan"
    else:
        g_str = f"({plan.goal_ref[0]:.0f},{plan.goal_ref[1]:.0f})" if plan.goal_ref is not None else "NONE"
        obs_tag = "" if plan.obstacles_enabled else " | Obs:OFF"
        hud = f"{plan.state} | Goal:{g_str}{obs_tag} | {st_txt} | M:({wl:.2f},{wr:.2f}) | [spc]run [o]obs [p]replan"

    cv2.rectangle(canvas, (0, ch - 26), (cw, ch), (20, 20, 20), -1)
    cv2.putText(canvas, hud, (8, ch - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.42, st_col, 1, cv2.LINE_AA)


def main():
    args = parse_args()
    state = SharedState()
    start_server(state, config.HOST, args.port)

    tracker = CameraTracker()
    detector = ObstacleDetector()
    planner = MazePlanner()
    controller = MovementController()
    vision_state: dict = {
        "locked_dict": None,
        "arena_normal": None,
        "last_pose_t": None,
        "camera_moving": False,
    }

    marker_height_m = config.MARKER_HEIGHT_M
    view_idx = 0

    maze_img_path = args.maze_img if args.maze_img else detector.find_maze_image_path(".")
    pending_maze_align = False

    if not args.no_load_ref:
        loaded = detector.load_reference(args.ref)
        if loaded is not None:
            tracker.set_reference(loaded.gray, loaded.arena_mask, None)
            planner.set_reference(loaded)

    if detector.ref is None:
        if maze_img_path is not None:
            print(f"[Main] Found maze image '{maze_img_path}'. Waiting for first frame to align...")
            pending_maze_align = True
        else:
            print("[Main] No saved ref or maze image found. Press 'r' on the empty maze to capture from camera.")

    cv2.namedWindow(WIN_NAME, cv2.WINDOW_AUTOSIZE)
    print(
        "[Main] Keys: [Space] run/pause motors | [m] align maze image | [r] capture camera ref | "
        "[c] clear ref | [o] toggle obstacles | [p] replan | [v] cycle view | [[]/[]] height | [q] quit"
    )
    if DEADBAND_COMP_IN_PYTHON:
        print(f"[Main] Deadband compensation ON: nonzero speeds mapped to [{MIN_MOVE_RAD_S:.2f}, {MAX_MOTOR_RAD_S:.2f}] rad/s (PWM >= {MIN_MOVE_PWM:.0f}/{ESP_PWM_MAX:.0f}).")
    print("[Main] Controller starts PAUSED. Press [Space] when ready to drive.")

    last_frame_id = -1
    last_frame = None
    last_frame_time = 0.0
    last_car = None
    last_result = None
    last_plan = None
    last_H = None
    cam_status = "NO_REF"
    cam_shift_px = 0.0
    wl, wr = 0.0, 0.0

    try:
        while True:
            with state.lock:
                fid = state.frame_id
                frame = (
                    state.latest_frame.copy()
                    if (state.latest_frame is not None and fid != last_frame_id)
                    else None
                )

            if frame is not None:
                last_frame_id = fid
                last_frame = frame
                last_frame_time = time.monotonic()
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                last_car = detect_car_from_aruco(frame, gray, vision_state, marker_height_m)

                if pending_maze_align and maze_img_path is not None:
                    pending_maze_align = False
                    H_maze = align_maze_image_to_live(maze_img_path, last_frame, last_car)
                    if H_maze is not None:
                        ref = detector.load_reference_from_image(
                            maze_img_path, last_frame.shape[:2], H_maze
                        )
                        if ref is not None:
                            tracker.set_reference(ref.gray, ref.arena_mask, None)
                            planner.set_reference(ref)
                            controller.reset()
                            controller.paused = True
                            detector.save_reference(args.ref)
                            last_plan = None
                            last_H = tracker.H_ref_to_curr.copy()
                            cam_status = "OK"
                            last_result = detector.detect(
                                last_frame,
                                last_car,
                                last_H,
                                cam_status,
                                build_debug=(VIEW_MODES[view_idx] == "DIFF_DEBUG"),
                            )
                    else:
                        print("[Main] Maze alignment cancelled. Press 'm' to retry or 'r' to capture from camera.")

                if detector.ref is not None:
                    curr_arena = get_arena_mask_from_bgr(frame, last_car)
                    last_H, cam_shift_px, cam_status = tracker.update(gray, curr_arena, last_car)
                    vision_state["camera_moving"] = cam_status in ("TRK", "FAR", "LOST")
                    if cam_status != "LOST" and last_H is not None:
                        last_result = detector.detect(
                            frame,
                            last_car,
                            last_H,
                            cam_status,
                            build_debug=(VIEW_MODES[view_idx] == "DIFF_DEBUG"),
                        )
                    else:
                        last_result = None
                    last_plan = planner.update(
                        detector.ref,
                        last_result,
                        last_car,
                        last_H,
                        cam_status,
                        obstacles_enabled=detector.enabled,
                    )
                else:
                    cam_status = "NO_REF"
                    cam_shift_px = 0.0
                    last_H = None
                    last_result = None
                    last_plan = None

                live_maze_mask = None
                if (
                    last_plan is not None
                    and last_plan.state == "READY"
                    and not controller.paused
                    and last_car is not None
                ):
                    live_maze_mask, _, _ = detect_black_line(frame, last_car)

                wl, wr = controller.step(
                    last_plan,
                    last_car,
                    last_H,
                    cam_status,
                    live_maze_mask=live_maze_mask,
                )

            frame_fresh = last_frame is not None and (time.monotonic() - last_frame_time) <= FRAME_TIMEOUT_S
            if not frame_fresh:
                wl, wr = 0.0, 0.0
                controller.settled_streak = 0
                controller.prev_frame_t = None

            with state.lock:
                state.target_speeds = (wl, wr)

            if last_frame is not None:
                canvas = render_debug_view(
                    last_frame,
                    last_car,
                    detector.ref,
                    last_result,
                    last_H,
                    cam_status,
                    cam_shift_px,
                    marker_height_m,
                    VIEW_MODES[view_idx],
                )
                canvas = draw_plan_overlay(
                    canvas,
                    last_plan,
                    detector.ref,
                    last_H,
                    cam_status,
                    VIEW_MODES[view_idx],
                    last_frame.shape[:2],
                )
                if VIEW_MODES[view_idx] == "LIVE":
                    _draw_controller_overlay(canvas, controller, last_frame.shape[:2], last_car)
                _draw_motor_status_bar(canvas, last_plan, wl, wr, frame_fresh, controller)
                cv2.imshow(WIN_NAME, canvas)

            k = cv2.waitKey(1 if last_frame is not None else 10) & 0xFF
            if k == ord("q"):
                break
            elif k == ord(" "):
                controller.paused = not controller.paused
                controller.settled_streak = 0
                controller.prev_frame_t = None
                if controller.paused:
                    wl, wr = 0.0, 0.0
                    with state.lock:
                        state.target_speeds = (0.0, 0.0)
                    print("[Move] PAUSED.")
                else:
                    print("[Move] RUNNING.")
            elif k == ord("m"):
                if maze_img_path is not None:
                    pending_maze_align = True
                else:
                    print("[Main] No maze image found. Pass --maze-img <path>.")
            elif k == ord("o"):
                detector.enabled = not detector.enabled
                print(f"[Main] Obstacle detection: {'ON' if detector.enabled else 'OFF'}")
            elif k == ord("p"):
                if detector.ref is not None:
                    planner.set_reference(detector.ref)
                    controller.reset()
                    last_plan = None
                    print("[Main] Replanning requested.")
            elif k == ord("v"):
                view_idx = (view_idx + 1) % len(VIEW_MODES)
                print(f"[Main] View mode: {VIEW_MODES[view_idx]}")
            elif k == ord("["):
                marker_height_m = max(0.0, marker_height_m - 0.005)
                vision_state["arena_normal"] = None
                vision_state["last_pose_t"] = None
                controller.reset()
                print(f"[Calib] MARKER_HEIGHT_M = {marker_height_m:.3f} m")
            elif k == ord("]"):
                marker_height_m = min(0.30, marker_height_m + 0.005)
                vision_state["arena_normal"] = None
                vision_state["last_pose_t"] = None
                controller.reset()
                print(f"[Calib] MARKER_HEIGHT_M = {marker_height_m:.3f} m")
            elif k == ord("r"):
                if last_frame is not None and hasattr(detector, "capture_reference"):
                    ref = detector.capture_reference(last_frame, last_car)
                    if ref is not None:
                        tracker.set_reference(ref.gray, ref.arena_mask, None)
                        planner.set_reference(ref)
                        detector.save_reference(args.ref)
                        controller.reset()
                        controller.paused = True
                        last_plan = None
                        last_H = tracker.H_ref_to_curr.copy()
                        cam_status = "OK"
                        last_result = detector.detect(
                            last_frame,
                            last_car,
                            last_H,
                            cam_status,
                            build_debug=(VIEW_MODES[view_idx] == "DIFF_DEBUG"),
                        )
                else:
                    print("[Main] No detector.capture_reference() found — keep your original 'r' handler if it differs.")
            elif k == ord("c"):
                detector.ref = None
                tracker.reset()
                controller.reset()
                controller.paused = True
                last_plan = None
                last_result = None
                last_H = None
                cam_status = "NO_REF"
                print("[Main] Cleared active reference.")
    finally:
        with state.lock:
            state.target_speeds = (0.0, 0.0)
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
