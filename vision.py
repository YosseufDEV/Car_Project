from dataclasses import dataclass
import math
import time

import cv2
import numpy as np

import config

_ARUCO_DETECTOR_CACHE = {}


@dataclass
class CarInfo:
    ground_center: np.ndarray  # (2,) float32
    marker_center: np.ndarray  # (2,) float32
    heading_rad: float
    marker_id: int
    corners: np.ndarray        # (4, 2) float32
    radius_px: float


def odd_int(val: float, minimum: int = 3) -> int:
    return max(minimum, int(round(val)) | 1)


def wrap_angle(rad: float) -> float:
    return (rad + math.pi) % (2.0 * math.pi) - math.pi


def compute_car_hull_pts(
    car_info: CarInfo,
    pad_px: float = 0.0,
    base_scale: float = config.CAR_MASK_SCALE,
) -> np.ndarray:
    pts = car_info.corners
    side_px = 0.25 * sum(float(np.linalg.norm(pts[(i + 1) % 4] - pts[i])) for i in range(4))
    pad_scale = 1.0 + (2.0 * pad_px) / max(side_px, 1.0)
    expanded_pts = car_info.marker_center + pad_scale * (pts - car_info.marker_center)

    mask_r = max(1.0, float(car_info.radius_px) * base_scale)
    angles = np.linspace(0.0, 2.0 * math.pi, 16, endpoint=False)
    gc = car_info.ground_center
    base_ring = np.column_stack(
        (gc[0] + mask_r * np.cos(angles), gc[1] + mask_r * np.sin(angles))
    ).astype(np.float32)

    hull = cv2.convexHull(np.vstack([expanded_pts.astype(np.float32), base_ring]))
    return hull.reshape(-1, 2).astype(np.int32)


def make_aruco_detector(dict_name: str):
    if dict_name in _ARUCO_DETECTOR_CACHE:
        return _ARUCO_DETECTOR_CACHE[dict_name]

    dictionary = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, dict_name))
    if hasattr(cv2.aruco, "ArucoDetector"):
        params = cv2.aruco.DetectorParameters()
        params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        det = cv2.aruco.ArucoDetector(dictionary, params)
        fn = lambda gray: det.detectMarkers(gray)
    else:
        params = cv2.aruco.DetectorParameters_create()
        params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        fn = lambda gray: cv2.aruco.detectMarkers(gray, dictionary, parameters=params)

    _ARUCO_DETECTOR_CACHE[dict_name] = fn
    return fn


def build_camera_matrix(width: int, height: int, fov_rad: float) -> np.ndarray:
    f = float(width) / (2.0 * math.tan(0.5 * fov_rad))
    return np.array(
        [[f, 0.0, 0.5 * width], [0.0, f, 0.5 * height], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )


def select_upward_ippe_pose(rvecs, tvecs, reproj_errs, vision_state: dict, now_t: float):
    errs = (
        np.asarray(reproj_errs, dtype=np.float64).reshape(-1)
        if reproj_errs is not None
        else np.zeros(len(rvecs), dtype=np.float64)
    )
    all_cands = []
    for idx, (rvec, tvec) in enumerate(zip(rvecs, tvecs)):
        rv = np.asarray(rvec, dtype=np.float64).reshape(3, 1)
        tv = np.asarray(tvec, dtype=np.float64).reshape(3)
        if tv[2] <= 0.0:
            continue
        R, _ = cv2.Rodrigues(rv)
        normal = R[:, 2].copy()
        normal /= max(float(np.linalg.norm(normal)), 1e-8)
        err = float(errs[idx]) if idx < errs.size else 0.0
        all_cands.append((R, tv, normal, err))

    if not all_cands:
        rv = np.asarray(rvecs[0], dtype=np.float64).reshape(3, 1)
        tv = np.asarray(tvecs[0], dtype=np.float64).reshape(3)
        R, _ = cv2.Rodrigues(rv)
        normal = R[:, 2] / max(float(np.linalg.norm(R[:, 2])), 1e-8)
        all_cands.append((R, tv, normal, 0.0))

    facing = [c for c in all_cands if float(np.dot(c[2], -c[1])) > 0.0]
    candidates = facing if facing else all_cands

    n_ref = vision_state.get("arena_normal")
    prev_t = vision_state.get("last_pose_t")
    vision_state["last_pose_t"] = now_t

    if n_ref is None:
        best_R, best_t, best_n, _ = max(
            candidates,
            key=lambda c: (-float(c[2][1]) - 0.5 * float(c[2][2])) - 0.20 * c[3],
        )
        vision_state["arena_normal"] = best_n.copy()
        return best_R, best_t, best_n

    best_R, best_t, best_n, _ = max(
        candidates,
        key=lambda c: float(np.dot(c[2], n_ref)) - 0.05 * c[3],
    )
    dt = max(1e-3, min(0.5, now_t - prev_t)) if prev_t is not None else 0.033
    tau = (
        config.NORMAL_MOVING_EMA_TAU_S
        if vision_state.get("camera_moving", False)
        else config.NORMAL_EMA_TAU_S
    )
    alpha = 1.0 - math.exp(-dt / max(tau, 1e-3))
    ema_n = (1.0 - alpha) * n_ref + alpha * best_n
    ema_n /= max(float(np.linalg.norm(ema_n)), 1e-8)
    vision_state["arena_normal"] = ema_n
    return best_R, best_t, ema_n


def refine_ground_center_with_wheels(
    frame_bgr: np.ndarray,
    est_ground: np.ndarray,
    car_radius_px: float,
) -> np.ndarray:
    h, w = frame_bgr.shape[:2]
    r = int(math.ceil(car_radius_px * 1.45))
    cx, cy = int(round(float(est_ground[0]))), int(round(float(est_ground[1])))
    x0, x1 = max(0, cx - r), min(w, cx + r + 1)
    y0, y1 = max(0, cy - r), min(h, cy + r + 1)
    if x1 <= x0 or y1 <= y0:
        return est_ground

    hsv = cv2.cvtColor(frame_bgr[y0:y1, x0:x1], cv2.COLOR_BGR2HSV)
    yellow_mask = cv2.inRange(hsv, config.WHEEL_HSV_LOWER, config.WHEEL_HSV_UPPER)
    num_labels, _, stats, centroids = cv2.connectedComponentsWithStats(yellow_mask, connectivity=8)

    car_area_px = math.pi * (car_radius_px ** 2)
    min_a = max(4.0, 0.025 * car_area_px)
    max_a = 1.20 * car_area_px
    max_snap = 0.30 * car_radius_px

    wheel_pts = [
        np.array([x0 + float(centroids[l][0]), y0 + float(centroids[l][1])], dtype=np.float32)
        for l in range(1, num_labels)
        if min_a <= float(stats[l, cv2.CC_STAT_AREA]) <= max_a
    ]
    if len(wheel_pts) >= 2:
        wheel_pts.sort(key=lambda p: float(np.linalg.norm(p - est_ground)))
        mid = 0.5 * (wheel_pts[0] + wheel_pts[1])
        if float(np.linalg.norm(mid - est_ground)) <= max_snap:
            return mid
    return est_ground


def detect_car_from_aruco(
    frame_bgr: np.ndarray,
    gray: np.ndarray,
    vision_state: dict,
    marker_height_m: float,
    yaw_offset_deg: float = config.MARKER_YAW_OFFSET_DEG,
) -> CarInfo | None:
    h, w = gray.shape[:2]
    min_side = max(6.0, 0.01 * float(min(h, w)))
    K = build_camera_matrix(w, h, config.CAM_FOV_RAD)
    hs = 0.5 * float(config.MARKER_SIZE_M)
    obj_pts = np.array(
        [[-hs, hs, 0.0], [hs, hs, 0.0], [hs, -hs, 0.0], [-hs, -hs, 0.0]],
        dtype=np.float64,
    )
    candidates = [vision_state["locked_dict"]] if vision_state.get("locked_dict") else config.ARUCO_DICT_NAMES

    for name in candidates:
        corners, ids, _ = make_aruco_detector(name)(gray)
        if ids is None or len(ids) == 0:
            continue

        best_i = max(
            range(len(corners)),
            key=lambda i: float(cv2.contourArea(np.asarray(corners[i], dtype=np.float32).reshape(4, 2))),
        )
        pts = np.ascontiguousarray(np.asarray(corners[best_i], dtype=np.float32).reshape(4, 2))
        side_px = 0.25 * sum(float(np.linalg.norm(pts[(i + 1) % 4] - pts[i])) for i in range(4))
        if side_px < min_side:
            continue

        if vision_state.get("locked_dict") is None:
            vision_state["locked_dict"] = name
            print(f"[Vision] Locked ArUco dictionary: {name}")

        sw = max(2, min(7, int(round(0.15 * side_px))))
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
        pts = cv2.cornerSubPix(gray, pts.reshape(-1, 1, 2), (sw, sw), (-1, -1), criteria).reshape(4, 2)
        marker_center = pts.mean(axis=0).astype(np.float32)

        ok, rvecs, tvecs, reproj_errs = cv2.solvePnPGeneric(
            obj_pts,
            pts.reshape(-1, 1, 2).astype(np.float64),
            K,
            None,
            flags=cv2.SOLVEPNP_IPPE_SQUARE,
        )
        if ok and len(rvecs) > 0:
            R, tvec, arena_normal = select_upward_ippe_pose(
                rvecs, tvecs, reproj_errs, vision_state, time.monotonic()
            )
            psi = math.radians(yaw_offset_deg)
            p_ground = tvec - float(marker_height_m) * arena_normal
            p_fwd = p_ground + float(config.MARKER_SIZE_M) * (math.sin(psi) * R[:, 0] + math.cos(psi) * R[:, 1])
            proj_uv, _ = cv2.projectPoints(
                np.vstack([p_ground, p_fwd]).reshape(-1, 1, 3),
                np.zeros((3, 1)),
                np.zeros((3, 1)),
                K,
                None,
            )
            est_ground, fwd_ground = proj_uv.reshape(-1, 2).astype(np.float32)
            fwd_vec = fwd_ground - est_ground
            if float(np.linalg.norm(fwd_vec)) > 1e-4:
                heading_rad = math.atan2(float(fwd_vec[1]), float(fwd_vec[0]))
            else:
                top_mid, bot_mid = 0.5 * (pts[0] + pts[1]), 0.5 * (pts[2] + pts[3])
                heading_rad = math.atan2(float(top_mid[1] - bot_mid[1]), float(top_mid[0] - bot_mid[0])) + psi
            heading_rad = wrap_angle(heading_rad)
            car_radius_px = max(float(config.CAR_RADIUS_M * float(K[0, 0]) / max(float(tvec[2]), 1e-3)), 1.0)
        else:
            top_mid, bot_mid = 0.5 * (pts[0] + pts[1]), 0.5 * (pts[2] + pts[3])
            heading_rad = wrap_angle(
                math.atan2(float(top_mid[1] - bot_mid[1]), float(top_mid[0] - bot_mid[0]))
                + math.radians(yaw_offset_deg)
            )
            car_radius_px = max(float(side_px * (config.CAR_RADIUS_M / config.MARKER_SIZE_M)), 1.0)
            est_ground = marker_center.copy()

        ground_center = (
            refine_ground_center_with_wheels(frame_bgr, est_ground, car_radius_px)
            if config.USE_YELLOW_WHEEL_REFINEMENT
            else est_ground
        )
        return CarInfo(
            ground_center=ground_center.astype(np.float32),
            marker_center=marker_center,
            heading_rad=heading_rad,
            marker_id=int(np.asarray(ids).reshape(-1)[best_i]),
            corners=pts.astype(np.float32),
            radius_px=car_radius_px,
        )
    return None


def _compute_neutral_chroma_threshold(chroma_vals: np.ndarray) -> float:
    if chroma_vals.size == 0:
        return 255.0
    cv_f = chroma_vals.astype(np.float32)
    c_med = float(np.median(cv_f))
    return c_med + max(4.0 * 1.4826 * float(np.median(np.abs(cv_f - c_med))), 0.08 * 255.0)


def get_arena_interior_mask(blurred_gray: np.ndarray, car_radius_px: float | None = None) -> np.ndarray:
    h, w = blurred_gray.shape[:2]
    min_dim = min(h, w)
    close_px = (
        min(odd_int(3.8 * car_radius_px), odd_int(0.20 * min_dim))
        if car_radius_px is not None
        else odd_int(0.13 * min_dim)
    )
    scale = min(1.0, config.ARENA_CLOSE_TARGET_KERNEL / float(max(close_px, 1)))
    if scale < 1.0:
        small_blur = cv2.resize(
            blurred_gray,
            (max(32, int(round(w * scale))), max(32, int(round(h * scale)))),
            interpolation=cv2.INTER_AREA,
        )
        small_k = odd_int(close_px * scale, minimum=3)
    else:
        small_blur, small_k = blurred_gray, close_px

    _, white_mask = cv2.threshold(small_blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    solid_white = cv2.morphologyEx(
        white_mask,
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (small_k, small_k)),
    )
    contours, _ = cv2.findContours(solid_white, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    small_arena = np.zeros_like(small_blur)
    if contours:
        cv2.drawContours(small_arena, [max(contours, key=cv2.contourArea)], -1, 255, thickness=cv2.FILLED)

    if scale < 1.0:
        arena_mask = (cv2.resize(small_arena, (w, h), interpolation=cv2.INTER_LINEAR) > 127).astype(np.uint8) * 255
    else:
        arena_mask = small_arena

    wm = max(2, int(round(0.01 * min_dim)))
    return cv2.erode(
        arena_mask,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * wm + 1, 2 * wm + 1)),
        borderType=cv2.BORDER_REPLICATE,
    )


def get_arena_mask_from_bgr(frame_bgr: np.ndarray, car_info: CarInfo | None) -> np.ndarray:
    min_dim = min(frame_bgr.shape[:2])
    k = odd_int(0.012 * min_dim, minimum=3)
    blurred_gray = cv2.cvtColor(cv2.GaussianBlur(frame_bgr, (k, k), 0), cv2.COLOR_BGR2GRAY)
    return get_arena_interior_mask(blurred_gray, car_info.radius_px if car_info is not None else None)


def detect_black_line(frame_bgr: np.ndarray, car_info: CarInfo | None):
    h, w = frame_bgr.shape[:2]
    min_dim = min(h, w)
    blur_k = odd_int(0.012 * min_dim, minimum=3)
    frame_blur = cv2.GaussianBlur(frame_bgr, (blur_k, blur_k), 0)
    blurred_gray = cv2.cvtColor(frame_blur, cv2.COLOR_BGR2GRAY)
    arena_mask = get_arena_interior_mask(
        blurred_gray,
        car_info.radius_px if car_info is not None else None,
    )

    if config.ADAPTIVE_OR_OTSU == "adaptive":
        mask = cv2.adaptiveThreshold(
            blurred_gray,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV,
            odd_int(0.06 * min_dim, minimum=11),
            10,
        )
    else:
        arena_vals = blurred_gray[arena_mask > 0]
        if arena_vals.size > 0:
            otsu_t, _ = cv2.threshold(arena_vals, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            floor_vals = arena_vals[arena_vals > otsu_t]
            dark_vals = arena_vals[arena_vals <= otsu_t]
            if floor_vals.size > 0 and dark_vals.size > 0:
                tape_thresh = float(np.percentile(dark_vals, 25)) + 0.32 * (
                    float(np.median(floor_vals)) - float(np.percentile(dark_vals, 25))
                )
            else:
                tape_thresh = float(otsu_t)
            mask = (blurred_gray <= tape_thresh).astype(np.uint8) * 255
        else:
            _, mask = cv2.threshold(blurred_gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    b_ch, g_ch, r_ch = cv2.split(frame_blur)
    chroma = cv2.subtract(cv2.max(cv2.max(b_ch, g_ch), r_ch), cv2.min(cv2.min(b_ch, g_ch), r_ch))
    neutral_thresh = _compute_neutral_chroma_threshold(chroma[arena_mask > 0])
    neutral_mask = (chroma.astype(np.float32) <= neutral_thresh).astype(np.uint8) * 255
    mask = cv2.bitwise_and(cv2.bitwise_and(mask, neutral_mask), arena_mask)

    if car_info is not None:
        sigma_blur = 0.3 * ((float(blur_k) - 1.0) * 0.5 - 1.0) + 0.8
        hull = compute_car_hull_pts(
            car_info,
            pad_px=max(2.0, 2.0 * sigma_blur),
            base_scale=config.CAR_MASK_SCALE,
        )
        cv2.fillConvexPoly(mask, hull, 0)

    mk = odd_int(0.004 * min_dim, minimum=3)
    open_k = cv2.getStructuringElement(cv2.MORPH_CROSS if mk == 3 else cv2.MORPH_ELLIPSE, (mk, mk))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, open_k)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (mk, mk)))

    arena_area = cv2.countNonZero(arena_mask) or (h * w)
    min_line_area_px = max(1, int(round(0.0005 * float(arena_area))))
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    maze_mask = np.zeros_like(mask)
    for lbl in range(1, num_labels):
        if stats[lbl, cv2.CC_STAT_AREA] >= min_line_area_px:
            maze_mask[labels == lbl] = 255

    tape_half_w = 3.5
    if cv2.countNonZero(maze_mask) > 0:
        dist_pre = cv2.distanceTransform(maze_mask, cv2.DIST_L2, 5)
        nz = dist_pre[dist_pre > 0]
        if nz.size > 0:
            max_pinhole = math.pi * (float(np.percentile(nz, 75)) ** 2)
            contours, hierarchy = cv2.findContours(maze_mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
            if hierarchy is not None:
                for idx_c, h_info in enumerate(hierarchy[0]):
                    if h_info[3] != -1 and cv2.contourArea(contours[idx_c]) <= max_pinhole:
                        cv2.drawContours(maze_mask, contours, idx_c, 255, thickness=cv2.FILLED)

            dist_clean = cv2.distanceTransform(maze_mask, cv2.DIST_L2, 5)
            # Ridge approximation (local maxima along distance map) for stable tape half-width
            dilated = cv2.dilate(dist_clean, np.ones((3, 3), dtype=np.uint8))
            ridge = dist_clean[(dist_clean > 0.5) & (dist_clean >= dilated - 1e-4)]
            if ridge.size > 0:
                tape_half_w = float(np.median(ridge))
            else:
                tape_half_w = float(np.median(nz))

    return maze_mask, arena_mask, tape_half_w
