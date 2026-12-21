from dataclasses import dataclass
import math
import os
import time

import cv2
import numpy as np

import config

_ARUCO_DETECTOR_CACHE = {}

_IPPE_CLOSE_RATIO = 1.8
_IPPE_CLOSE_ABS_PX = 0.25
_IPPE_REANCHOR_RATIO = 0.55
_IPPE_REANCHOR_ABS_PX = 0.15
_IPPE_REANCHOR_STREAK = 5
_IPPE_RESET_DT_S = 1.0


@dataclass
class CarInfo:
    ground_center: np.ndarray               # (2,) float32 — drive axle center on floor
    marker_center: np.ndarray               # (2,) float32
    heading_rad: float
    marker_id: int
    corners: np.ndarray                     # (4, 2) float32
    radius_px: float
    footprint_pts: np.ndarray | None = None       # (4, 2) float32 [FL, FR, RR, RL] at z=0
    upper_footprint_pts: np.ndarray | None = None # (4, 2) float32 [FL, FR, RR, RL] at z=body_h
    px_per_m: float = 0.0


def odd_int(val: float, minimum: int = 3) -> int:
    return max(minimum, int(round(val)) | 1)


def wrap_angle(rad: float) -> float:
    return (rad + math.pi) % (2.0 * math.pi) - math.pi


def _expand_quad_px(pts: np.ndarray, pad_px: float, scale: float = 1.0) -> np.ndarray:
    """Scale a 4-corner [FL, FR, RR, RL] quad around its centroid and pad outward per side."""
    pts_f = np.asarray(pts, dtype=np.float32).reshape(-1, 2)
    center = pts_f.mean(axis=0)
    scaled = center + float(scale) * (pts_f - center)
    if abs(pad_px) < 1e-4:
        return scaled
    if len(scaled) == 4:
        fwd_ax = 0.5 * (scaled[0] + scaled[1]) - 0.5 * (scaled[2] + scaled[3])
        rgt_ax = 0.5 * (scaled[1] + scaled[2]) - 0.5 * (scaled[0] + scaled[3])
        nf = float(np.linalg.norm(fwd_ax))
        nr = float(np.linalg.norm(rgt_ax))
        if nf > 1e-3 and nr > 1e-3:
            uf = fwd_ax / nf
            ur = rgt_ax / nr
            signs = ((1.0, -1.0), (1.0, 1.0), (-1.0, 1.0), (-1.0, -1.0))
            out = np.empty_like(scaled)
            for i, (sf, sr) in enumerate(signs):
                out[i] = scaled[i] + float(pad_px) * (sf * uf + sr * ur)
            return out
    out = np.empty_like(scaled)
    for i, p in enumerate(scaled):
        rel = p - center
        n = float(np.linalg.norm(rel))
        out[i] = p + (rel / n) * float(pad_px) if n > 1e-3 else p
    return out


def compute_car_hull_pts(
    car_info: CarInfo,
    pad_px: float = 0.0,
    base_scale: float = config.CAR_MASK_SCALE,
    use_full_footprint: bool = False,
    margin_m: float = 0.0,
) -> np.ndarray:
    margin_px = (
        max(0.0, float(margin_m)) * float(car_info.px_per_m)
        if (use_full_footprint and car_info.px_per_m > 0.0)
        else 0.0
    )
    total_pad = float(pad_px) + margin_px

    pts = car_info.corners
    side_px = 0.25 * sum(float(np.linalg.norm(pts[(i + 1) % 4] - pts[i])) for i in range(4))
    pad_scale = 1.0 + (2.0 * total_pad) / max(side_px, 1.0)
    expanded_pts = car_info.marker_center + pad_scale * (pts - car_info.marker_center)

    parts: list[np.ndarray] = [expanded_pts.astype(np.float32)]

    if car_info.footprint_pts is not None:
        if use_full_footprint:
            parts.append(_expand_quad_px(car_info.footprint_pts, total_pad, scale=base_scale))
            if car_info.upper_footprint_pts is not None:
                parts.append(_expand_quad_px(car_info.upper_footprint_pts, total_pad, scale=base_scale))
        else:
            parts.append(_expand_quad_px(car_info.footprint_pts, float(pad_px), scale=base_scale))
    else:
        mask_r = max(1.0, float(car_info.radius_px) * base_scale + total_pad)
        angles = np.linspace(0.0, 2.0 * math.pi, 16, endpoint=False)
        gc = car_info.ground_center
        base_ring = np.column_stack(
            (gc[0] + mask_r * np.cos(angles), gc[1] + mask_r * np.sin(angles))
        ).astype(np.float32)
        parts.append(base_ring)

    hull = cv2.convexHull(np.vstack(parts))
    return hull.reshape(-1, 2).astype(np.int32)


def make_aruco_detector(dict_name: str):
    if dict_name in _ARUCO_DETECTOR_CACHE:
        return _ARUCO_DETECTOR_CACHE[dict_name]

    dictionary = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, dict_name))
    if hasattr(cv2.aruco, "ArucoDetector"):
        params = cv2.aruco.DetectorParameters()
    else:
        params = cv2.aruco.DetectorParameters_create()

    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    params.cornerRefinementWinSize = 3
    params.adaptiveThreshWinSizeMin = 5
    params.adaptiveThreshWinSizeMax = 35
    params.adaptiveThreshWinSizeStep = 4   # odd windows: 5, 9, 13, 17, 21, 25, 29, 33
    params.adaptiveThreshConstant = 7
    params.perspectiveRemovePixelPerCell = 8
    params.polygonalApproxAccuracyRate = 0.05
    params.maxErroneousBitsInBorderRate = 0.45
    params.errorCorrectionRate = 0.8

    if hasattr(cv2.aruco, "ArucoDetector"):
        det = cv2.aruco.ArucoDetector(dictionary, params)
        fn = lambda gray: det.detectMarkers(gray)
    else:
        fn = lambda gray: cv2.aruco.detectMarkers(gray, dictionary, parameters=params)

    _ARUCO_DETECTOR_CACHE[dict_name] = fn
    return fn


def build_camera_matrix(width: int, height: int, fov_rad: float) -> np.ndarray:
    f = float(width) / (2.0 * math.tan(0.5 * fov_rad))
    return np.array(
        [[f, 0.0, 0.5 * width], [0.0, f, 0.5 * height], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )


def _get_camera_calib(
    width: int,
    height: int,
    vision_state: dict,
) -> tuple[np.ndarray, np.ndarray | None]:
    calib_path = str(getattr(config, "CAMERA_CALIB_PATH", ""))
    if calib_path and os.path.isfile(calib_path):
        mtime = os.path.getmtime(calib_path)
        cache_key = (calib_path, mtime, width, height)
        if vision_state.get("_calib_key") == cache_key:
            return vision_state["_calib_K"], vision_state["_calib_dist"]
        try:
            with np.load(calib_path) as data:
                K = None
                for k_name in ("K", "camera_matrix", "mtx"):
                    if k_name in data:
                        K = np.asarray(data[k_name], dtype=np.float64).reshape(3, 3).copy()
                        break
                dist = None
                for d_name in ("dist", "dist_coeffs", "D"):
                    if d_name in data:
                        dist = np.asarray(data[d_name], dtype=np.float64).reshape(-1, 1)
                        break
                if K is not None:
                    if "image_size" in data or "img_size" in data:
                        sz_key = "image_size" if "image_size" in data else "img_size"
                        sz = np.asarray(data[sz_key]).reshape(-1)
                        if sz.size >= 2 and float(sz[0]) > 0 and float(sz[1]) > 0:
                            sx = float(width) / float(sz[0])
                            sy = float(height) / float(sz[1])
                            if abs(sx - 1.0) > 1e-3 or abs(sy - 1.0) > 1e-3:
                                K[0, 0] *= sx
                                K[0, 2] *= sx
                                K[1, 1] *= sy
                                K[1, 2] *= sy
                                print(
                                    f"[Vision] Scaled camera calib {int(sz[0])}x{int(sz[1])} -> {width}x{height}."
                                )
                    vision_state["_calib_key"] = cache_key
                    vision_state["_calib_K"] = K
                    vision_state["_calib_dist"] = dist
                    print(f"[Vision] Loaded camera calibration from {calib_path}")
                    return K, dist
        except Exception as exc:
            print(f"[Vision] Failed to load {calib_path}: {exc} — falling back to CAM_FOV_RAD.")

    return build_camera_matrix(width, height, config.CAM_FOV_RAD), None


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
        if tv[2] <= 0.0 or not (np.all(np.isfinite(rv)) and np.all(np.isfinite(tv))):
            continue
        R, _ = cv2.Rodrigues(rv)
        normal = R[:, 2].copy()
        normal /= max(float(np.linalg.norm(normal)), 1e-8)
        err = float(errs[idx]) if idx < errs.size else 0.0
        if not math.isfinite(err):
            err = 1e9
        all_cands.append((R, tv, normal, err))

    if not all_cands:
        rv = np.asarray(rvecs[0], dtype=np.float64).reshape(3, 1)
        tv = np.asarray(tvecs[0], dtype=np.float64).reshape(3)
        R, _ = cv2.Rodrigues(rv)
        normal = R[:, 2] / max(float(np.linalg.norm(R[:, 2])), 1e-8)
        all_cands.append((R, tv, normal, 0.0))

    facing = [c for c in all_cands if float(np.dot(c[2], -c[1])) > 0.0]
    candidates = facing if facing else all_cands

    min_cand = min(candidates, key=lambda c: c[3])
    min_err = min_cand[3]
    close_limit = max(_IPPE_CLOSE_RATIO * min_err, min_err + _IPPE_CLOSE_ABS_PX)
    close_cands = [c for c in candidates if c[3] <= close_limit]

    n_ref = vision_state.get("arena_normal")
    prev_t = vision_state.get("last_pose_t")
    vision_state["last_pose_t"] = now_t
    raw_dt = (now_t - prev_t) if prev_t is not None else 1e9

    if n_ref is None or raw_dt > _IPPE_RESET_DT_S or raw_dt < 0.0:
        best_R, best_t, best_n, best_err = max(
            close_cands,
            key=lambda c: -float(c[2][2]) - 0.20 * c[3],
        )
        if float(np.dot(best_n, -best_t)) < 0.0:
            best_n = -best_n
        vision_state["arena_normal"] = best_n.copy()
        vision_state["ippe_reanchor_streak"] = 0
        print(
            f"[Vision] Init arena_normal=({best_n[0]:.2f}, {best_n[1]:.2f}, {best_n[2]:.2f}) "
            f"marker_z={best_t[2]:.3f}m err={best_err:.3f}px"
        )
        return best_R, best_t, best_n

    n_ref = np.asarray(n_ref, dtype=np.float64).reshape(3)
    n_ref = n_ref / max(float(np.linalg.norm(n_ref)), 1e-8)
    if float(np.dot(n_ref, -min_cand[1])) < 0.0:
        n_ref = -n_ref

    aligned_cand = max(
        candidates,
        key=lambda c: float(np.dot(c[2], n_ref)) - 0.05 * c[3],
    )

    cam_moving = bool(vision_state.get("camera_moving", False))
    clearly_better = (
        aligned_cand is not min_cand
        and min_cand[3] < _IPPE_REANCHOR_RATIO * aligned_cand[3]
        and (aligned_cand[3] - min_cand[3]) > _IPPE_REANCHOR_ABS_PX
    )
    if clearly_better:
        streak = int(vision_state.get("ippe_reanchor_streak", 0)) + 1
        vision_state["ippe_reanchor_streak"] = streak
        if cam_moving or streak >= _IPPE_REANCHOR_STREAK:
            best_R, best_t, best_n, best_err = min_cand
            if float(np.dot(best_n, -best_t)) < 0.0:
                best_n = -best_n
            vision_state["arena_normal"] = best_n.copy()
            vision_state["ippe_reanchor_streak"] = 0
            print(
                f"[Vision] Re-anchored arena_normal=({best_n[0]:.2f}, {best_n[1]:.2f}, {best_n[2]:.2f}) "
                f"err={best_err:.3f}px (was {aligned_cand[3]:.3f}px)"
            )
            return best_R, best_t, best_n
    else:
        vision_state["ippe_reanchor_streak"] = 0

    best_R, best_t, best_n, _ = aligned_cand
    dt = max(1e-3, min(0.5, raw_dt))
    tau = (
        config.NORMAL_MOVING_EMA_TAU_S
        if cam_moving
        else config.NORMAL_EMA_TAU_S
    )
    alpha = 1.0 - math.exp(-dt / max(tau, 1e-3))
    ema_n = (1.0 - alpha) * n_ref + alpha * best_n
    ema_n /= max(float(np.linalg.norm(ema_n)), 1e-8)
    if float(np.dot(ema_n, -best_t)) < 0.0:
        ema_n = -ema_n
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


def _build_2d_footprint(
    center: np.ndarray,
    heading_rad: float,
    px_per_m: float,
    front_m: float,
    rear_m: float,
    half_w_m: float,
) -> np.ndarray:
    fwd = np.array([math.cos(heading_rad), math.sin(heading_rad)], dtype=np.float32)
    rgt = np.array([-math.sin(heading_rad), math.cos(heading_rad)], dtype=np.float32)
    fp = front_m * px_per_m * fwd
    rp = rear_m * px_per_m * fwd
    wp = half_w_m * px_per_m * rgt
    return np.array(
        [center + fp - wp, center + fp + wp, center - rp + wp, center - rp - wp],
        dtype=np.float32,
    )


def detect_car_from_aruco(
    frame_bgr: np.ndarray,
    gray: np.ndarray,
    vision_state: dict,
    marker_height_m: float,
    yaw_offset_deg: float = config.MARKER_YAW_OFFSET_DEG,
) -> CarInfo | None:
    h, w = gray.shape[:2]
    min_side = max(6.0, 0.01 * float(min(h, w)))
    K, dist_coeffs = _get_camera_calib(w, h, vision_state)
    hs = 0.5 * float(config.MARKER_SIZE_M)
    obj_pts = np.array(
        [[-hs, hs, 0.0], [hs, hs, 0.0], [hs, -hs, 0.0], [-hs, -hs, 0.0]],
        dtype=np.float64,
    )
    candidates = [vision_state["locked_dict"]] if vision_state.get("locked_dict") else config.ARUCO_DICT_NAMES

    off_fwd = float(getattr(config, "MARKER_OFFSET_FWD_M", 0.0))
    off_rgt = float(getattr(config, "MARKER_OFFSET_RIGHT_M", 0.0))
    front_m = float(getattr(config, "CAR_FRONT_FROM_AXLE_M", config.CAR_RADIUS_M))
    rear_m = float(getattr(config, "CAR_REAR_FROM_AXLE_M", config.CAR_RADIUS_M))
    half_w_m = float(getattr(config, "CAR_HALF_WIDTH_M", config.CAR_RADIUS_M))
    body_h_m = float(getattr(config, "CAR_BODY_HEIGHT_M", 0.0))

    total_rejected = 0
    for name in candidates:
        corners, ids, rejected = make_aruco_detector(name)(gray)
        total_rejected += len(rejected) if rejected is not None else 0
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

        marker_center = pts.mean(axis=0).astype(np.float32)

        footprint_pts: np.ndarray | None = None
        upper_footprint_pts: np.ndarray | None = None
        px_per_m = side_px / max(float(config.MARKER_SIZE_M), 1e-6)
        solved_3d = False

        ok, rvecs, tvecs, reproj_errs = cv2.solvePnPGeneric(
            obj_pts,
            pts.reshape(-1, 1, 2).astype(np.float64),
            K,
            dist_coeffs,
            flags=cv2.SOLVEPNP_IPPE_SQUARE,
        )
        if ok and len(rvecs) > 0:
            R, tvec, arena_normal = select_upward_ippe_pose(
                rvecs, tvecs, reproj_errs, vision_state, time.monotonic()
            )
            arena_normal = arena_normal / max(float(np.linalg.norm(arena_normal)), 1e-8)
            if float(np.dot(arena_normal, -tvec)) < 0.0:
                arena_normal = -arena_normal

            psi = math.radians(yaw_offset_deg)
            p_marker_ground = tvec - float(marker_height_m) * arena_normal

            # Project marker forward axis onto floor plane, then derive floor-plane right unit vector
            fwd_raw = math.sin(psi) * R[:, 0] + math.cos(psi) * R[:, 1]
            fwd_plane = fwd_raw - float(np.dot(fwd_raw, arena_normal)) * arena_normal
            n_fp = float(np.linalg.norm(fwd_plane))
            fwd_unit = fwd_plane / n_fp if n_fp > 1e-6 else fwd_raw / max(float(np.linalg.norm(fwd_raw)), 1e-6)

            right_raw = np.cross(fwd_unit, arena_normal)
            n_rr = float(np.linalg.norm(right_raw))
            right_unit = right_raw / n_rr if n_rr > 1e-6 else R[:, 0]

            # Shift from under-marker point to drive axle center in 3D ground plane
            p_axle = p_marker_ground + off_fwd * fwd_unit + off_rgt * right_unit
            p_fwd = p_axle + 0.10 * fwd_unit

            fl_g = p_axle + front_m * fwd_unit - half_w_m * right_unit
            fr_g = p_axle + front_m * fwd_unit + half_w_m * right_unit
            rr_g = p_axle - rear_m * fwd_unit + half_w_m * right_unit
            rl_g = p_axle - rear_m * fwd_unit - half_w_m * right_unit
            ground_quad = np.vstack([fl_g, fr_g, rr_g, rl_g])
            upper_quad = ground_quad + body_h_m * arena_normal

            proj_3d = np.vstack([p_axle, p_fwd, ground_quad, upper_quad]).astype(np.float64)
            if bool(np.all(proj_3d[:, 2] > 0.01)):
                proj_uv, _ = cv2.projectPoints(
                    proj_3d.reshape(-1, 1, 3),
                    np.zeros((3, 1)),
                    np.zeros((3, 1)),
                    K,
                    dist_coeffs,
                )
                uv = proj_uv.reshape(-1, 2).astype(np.float32)
                est_ground = uv[0]
                fwd_ground = uv[1]
                footprint_pts = uv[2:6]
                upper_footprint_pts = uv[6:10] if body_h_m > 0.0 else None

                fwd_vec = fwd_ground - est_ground
                if float(np.linalg.norm(fwd_vec)) > 1e-4:
                    heading_rad = math.atan2(float(fwd_vec[1]), float(fwd_vec[0]))
                else:
                    top_mid, bot_mid = 0.5 * (pts[0] + pts[1]), 0.5 * (pts[2] + pts[3])
                    heading_rad = math.atan2(float(top_mid[1] - bot_mid[1]), float(top_mid[0] - bot_mid[0])) + psi
                heading_rad = wrap_angle(heading_rad)

                f_avg = 0.5 * (float(K[0, 0]) + float(K[1, 1]))
                px_per_m = f_avg / max(float(p_axle[2]), 1e-3)
                car_radius_px = max(float(config.CAR_RADIUS_M) * px_per_m, 1.0)
                solved_3d = True

        if not solved_3d:
            top_mid, bot_mid = 0.5 * (pts[0] + pts[1]), 0.5 * (pts[2] + pts[3])
            heading_rad = wrap_angle(
                math.atan2(float(top_mid[1] - bot_mid[1]), float(top_mid[0] - bot_mid[0]))
                + math.radians(yaw_offset_deg)
            )
            px_per_m = side_px / max(float(config.MARKER_SIZE_M), 1e-6)
            fwd_2d = np.array([math.cos(heading_rad), math.sin(heading_rad)], dtype=np.float32)
            rgt_2d = np.array([-math.sin(heading_rad), math.cos(heading_rad)], dtype=np.float32)
            est_ground = marker_center + (off_fwd * px_per_m) * fwd_2d + (off_rgt * px_per_m) * rgt_2d
            footprint_pts = _build_2d_footprint(est_ground, heading_rad, px_per_m, front_m, rear_m, half_w_m)
            car_radius_px = max(float(config.CAR_RADIUS_M) * px_per_m, 1.0)

        ground_center = (
            refine_ground_center_with_wheels(frame_bgr, est_ground, car_radius_px)
            if config.USE_YELLOW_WHEEL_REFINEMENT
            else est_ground
        )
        vision_state["aruco_miss_streak"] = 0
        return CarInfo(
            ground_center=ground_center.astype(np.float32),
            marker_center=marker_center,
            heading_rad=heading_rad,
            marker_id=int(np.asarray(ids).reshape(-1)[best_i]),
            corners=pts.astype(np.float32),
            radius_px=car_radius_px,
            footprint_pts=footprint_pts,
            upper_footprint_pts=upper_footprint_pts,
            px_per_m=float(px_per_m),
        )

    misses = vision_state.get("aruco_miss_streak", 0) + 1
    vision_state["aruco_miss_streak"] = misses
    if misses == 1 or misses % 30 == 0:
        print(
            f"[Vision] ArUco not detected (locked_dict={vision_state.get('locked_dict')}, "
            f"rejected={total_rejected}, misses={misses})"
        )
    if vision_state.get("locked_dict") is not None and misses >= 30:
        print(f"[Vision] Unlocking dict {vision_state['locked_dict']} after {misses} misses.")
        vision_state["locked_dict"] = None
        vision_state["aruco_miss_streak"] = 0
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
            use_full_footprint=False,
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
            dilated = cv2.dilate(dist_clean, np.ones((3, 3), dtype=np.uint8))
            ridge = dist_clean[(dist_clean > 0.5) & (dist_clean >= dilated - 1e-4)]
            if ridge.size > 0:
                tape_half_w = float(np.median(ridge))
            else:
                tape_half_w = float(np.median(nz))

    return maze_mask, arena_mask, tape_half_w
