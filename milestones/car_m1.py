import heapq
import json
import math
import socket
import struct
import threading
import time
import cv2
import numpy as np

# --- Network & Display ---
HOST = "127.0.0.1"
PORT = 5005
DISPLAY_MAX_WIDTH = 900

# --- Physical Car & Camera Properties (cannot be inferred from pixels alone) ---
CAM_FOV_RAD = 1.2
CAR_RADIUS_M = 0.045             # Cylinder body radius (m)
MARKER_SIZE_M = 0.05
MARKER_HEIGHT_M = 0.061
MARKER_YAW_OFFSET_DEG = 0.0      # Offset if marker "up" edge differs from car forward axis
CAR_MASK_SCALE = 0.55            # Chassis base erasure fraction of car radius
TURN_SIGN = 1.0                  # Flip to -1.0 if yellow arrow rotates away from orange target

USE_YELLOW_WHEEL_REFINEMENT = True
WHEEL_HSV_LOWER = (16, 110, 110)
WHEEL_HSV_UPPER = (38, 255, 255)

# --- Single Motion Speed Knob & Dimensionless Geometry/Control Ratios ---
CRUISE_SPEED = 2.6               # Base forward wheel speed (rad/s); creep/steer/pivot scale from this
MIN_TURN_ANGLE_DEG = 28.0        # Bends shallower than this are treated as straight corridors
FACE_CENTER_TOL_DEG = 3.0        # Pivot exit window (+- deg)
REORIENT_TRIGGER_DEG = 22.0      # Stop & re-pivot if heading drifts beyond this
FINE_PIVOT_ZONE_DEG = 18.0       # Start tapering pivot speed below this angle
MAX_LATERAL_TRIM_DEG = 12.0      # Max heading trim to pull lateral error back to centerline
KP_HEADING = 1.10                # Proportional forward heading gain (rad/s per rad)
ADAPTIVE_OR_OTSU = "otsu"        # "otsu" or "adaptive"

# Exact geometric peak of a 4-way tape intersection is sqrt(2) * tape_half_w;
# 1.20x gives margin for pixel discretization and corner rounding.
GOAL_BOX_MIN_RATIO = math.sqrt(2.0) * 1.20

# Time constants / deadlock guards (frame-rate independent)
NORMAL_EMA_TAU_S = 0.25          # Arena floor normal smoothing when camera is steady (s)
NORMAL_MOVING_EMA_TAU_S = 0.04   # Fast tracking time constant while camera shakes/tilts (s)
SETTLE_MAX_HOLD_S = 0.35         # Safety cap if sub-pixel ArUco jitter delays velocity settling (s)
SETTLE_LIN_VEL_RADII_S = 0.25    # Considered stopped below this speed (car radii / s)
SETTLE_YAW_VEL_DEG_S = 4.0       # Considered rotationally settled below this rate (deg / s)

# Dimensionless camera-tracking & replan validation thresholds
MIN_LK_INLIERS = 8
MIN_ORB_INLIERS = 10
HOMOGRAPHY_INLIER_RATIO_LK = 0.50
HOMOGRAPHY_INLIER_RATIO_ORB = 0.45
HOMOGRAPHY_SCALE_MIN = 0.25
HOMOGRAPHY_SCALE_MAX = 4.0
REANCHOR_MIN_OVERLAP = 0.55
REANCHOR_MAX_SCALE = 1.50
MISALIGN_OFF_TAPE_RATIO = 0.45
MISALIGN_STREAK_LIMIT = 4
ORB_RATIO_TEST = 0.75
ARENA_CLOSE_TARGET_KERNEL = 15.0  # Target kernel size during downscaled arena close (performance)

# Derived actuator speeds (scaled dynamically from CRUISE_SPEED)
CREEP_SPEED = 0.29 * CRUISE_SPEED
MAX_STEER_DIFF = 0.15 * CRUISE_SPEED
PIVOT_MAX_SPEED = 0.42 * CRUISE_SPEED
PIVOT_FINE_MAX_SPEED = 0.25 * CRUISE_SPEED
PIVOT_MIN_SPEED = 0.135 * CRUISE_SPEED

ARUCO_DICT_NAMES = [
    "DICT_4X4_50",
    "DICT_4X4_100",
    "DICT_4X4_250",
    "DICT_5X5_50",
    "DICT_5X5_100",
    "DICT_6X6_50",
    "DICT_6X6_250",
    "DICT_ARUCO_ORIGINAL",
]

_ARUCO_DETECTOR_CACHE = {}


def odd_int(val: float, minimum: int = 3) -> int:
    return max(minimum, int(round(val)) | 1)


def wrap_angle(rad: float) -> float:
    return (rad + math.pi) % (2.0 * math.pi) - math.pi


def warp_points_homography(pts_xy: np.ndarray, H: np.ndarray) -> np.ndarray:
    arr = np.asarray(pts_xy, dtype=np.float32)
    if arr.size == 0:
        return np.empty((0, 2), dtype=np.float32)
    return cv2.perspectiveTransform(arr.reshape(-1, 1, 2), H.astype(np.float64)).reshape(-1, 2)


def compute_homography_local_scale(H: np.ndarray, pt_xy: np.ndarray) -> float:
    x, y = float(pt_xy[0]), float(pt_xy[1])
    D = float(H[2, 0] * x + H[2, 1] * y + H[2, 2])
    if abs(D) < 1e-8:
        return 1.0
    u = float(H[0, 0] * x + H[0, 1] * y + H[0, 2]) / D
    v = float(H[1, 0] * x + H[1, 1] * y + H[1, 2]) / D
    j00 = (float(H[0, 0]) - u * float(H[2, 0])) / D
    j01 = (float(H[0, 1]) - u * float(H[2, 1])) / D
    j10 = (float(H[1, 0]) - v * float(H[2, 0])) / D
    j11 = (float(H[1, 1]) - v * float(H[2, 1])) / D
    det_j = abs(j00 * j11 - j01 * j10)
    return math.sqrt(max(det_j, 1e-6))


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


def homography_is_valid(H: np.ndarray | None, w: int, h: int) -> bool:
    if H is None or H.shape != (3, 3) or not np.all(np.isfinite(H)):
        return False
    if abs(float(H[2, 2])) < 1e-8:
        return False
    Hn = H.astype(np.float64) / float(H[2, 2])
    corners = np.array(
        [[0.0, 0.0], [w - 1.0, 0.0], [w - 1.0, h - 1.0], [0.0, h - 1.0]],
        dtype=np.float64,
    )
    hom = (Hn @ np.hstack([corners, np.ones((4, 1), dtype=np.float64)]).T).T
    ws = hom[:, 2]
    if np.any(ws <= 1e-3):
        return False
    pts = hom[:, :2] / ws[:, None]
    if not np.all(np.isfinite(pts)):
        return False
    # Orientation-preserving strictly convex quad (blocks flips and bowtie twists)
    for i in range(4):
        a = pts[(i + 1) % 4] - pts[i]
        b = pts[(i + 2) % 4] - pts[(i + 1) % 4]
        if float(a[0] * b[1] - a[1] * b[0]) <= 0.0:
            return False
    for pt in np.vstack([corners, [[0.5 * w, 0.5 * h]]]):
        s = compute_homography_local_scale(Hn, pt)
        if s < HOMOGRAPHY_SCALE_MIN or s > HOMOGRAPHY_SCALE_MAX:
            return False
    return True


def compute_car_hull_pts(car_info, pad_px: float = 0.0, base_scale: float = CAR_MASK_SCALE) -> np.ndarray:
    ground_center, marker_center, _, _, pts, car_r = car_info
    side_px = 0.25 * (
        float(np.linalg.norm(pts[1] - pts[0]))
        + float(np.linalg.norm(pts[2] - pts[1]))
        + float(np.linalg.norm(pts[3] - pts[2]))
        + float(np.linalg.norm(pts[0] - pts[3]))
    )
    pad_scale = 1.0 + (2.0 * pad_px) / max(side_px, 1.0)
    expanded_pts = marker_center + pad_scale * (pts - marker_center)

    mask_r = max(1.0, float(car_r) * base_scale)
    angles = np.linspace(0.0, 2.0 * math.pi, 16, endpoint=False)
    base_ring = np.column_stack(
        (ground_center[0] + mask_r * np.cos(angles), ground_center[1] + mask_r * np.sin(angles))
    ).astype(np.float32)
    hull_pts = np.vstack([expanded_pts.astype(np.float32), base_ring])
    return cv2.convexHull(hull_pts).reshape(-1, 2).astype(np.int32)


def build_background_feature_mask(
    shape: tuple[int, int],
    arena_mask: np.ndarray | None,
    car_info,
) -> np.ndarray:
    h, w = shape
    if arena_mask is not None and cv2.countNonZero(arena_mask) > 0:
        bg_mask = arena_mask.copy()
    else:
        bg_mask = np.full((h, w), 255, dtype=np.uint8)

    if car_info is not None:
        ground_center, _, _, _, _, car_r = car_info
        pad_px = max(2.0, 0.25 * float(car_r))
        hull = compute_car_hull_pts(car_info, pad_px=pad_px, base_scale=1.20)
        cv2.fillConvexPoly(bg_mask, hull, 0)
        # Wide ground-plane exclusion covers wheels + cast shadow moving with the car
        shadow_r = max(1, int(math.ceil(2.3 * float(car_r))))
        cv2.circle(
            bg_mask,
            (int(round(float(ground_center[0]))), int(round(float(ground_center[1])))),
            shadow_r,
            0,
            -1,
        )
    return bg_mask


class CameraTracker:
    """
    Tracks camera shake, panning, zoom, and perspective tilt strictly on the stationary
    z = 0 arena floor using forward-backward LK flow, drift-free reference refinement,
    and ORB RANSAC recovery on sudden jumps.
    """

    def __init__(self):
        self.orb = cv2.ORB_create(nfeatures=600)
        self.bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
        self.lk_criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01)
        self.reset()

    def reset(self):
        self.initialized = False
        self.ref_gray = None
        self.ref_pts = None
        self.ref_orb_kp = None
        self.ref_orb_des = None
        self.prev_gray = None
        self.prev_pts = None
        self.H_ref_to_curr = np.eye(3, dtype=np.float64)

    @staticmethod
    def _extract_corners(gray: np.ndarray, bg_mask: np.ndarray, car_info) -> np.ndarray | None:
        h, w = gray.shape
        min_dim = min(h, w)
        min_dist = max(4, int(round(0.012 * float(min_dim))))
        block_sz = odd_int(0.008 * float(min_dim), minimum=3)
        pts = cv2.goodFeaturesToTrack(
            gray,
            maxCorners=250,
            qualityLevel=0.01,
            minDistance=min_dist,
            mask=bg_mask,
            blockSize=block_sz,
        )
        # If the arena mask has too few features, allow background corners frame-wide (excluding car)
        if pts is None or len(pts) < MIN_LK_INLIERS + 4:
            full_bg = build_background_feature_mask((h, w), None, car_info)
            pts = cv2.goodFeaturesToTrack(
                gray,
                maxCorners=250,
                qualityLevel=0.01,
                minDistance=min_dist,
                mask=full_bg,
                blockSize=block_sz,
            )
        return pts

    def _compute_orb(self, gray: np.ndarray, bg_mask: np.ndarray, car_info):
        kp, des = self.orb.detectAndCompute(gray, bg_mask)
        if des is None or len(kp) < MIN_ORB_INLIERS:
            full_bg = build_background_feature_mask(gray.shape, None, car_info)
            kp, des = self.orb.detectAndCompute(gray, full_bg)
        return kp, des

    def set_reference(self, gray: np.ndarray, arena_mask: np.ndarray, car_info):
        bg_mask = build_background_feature_mask(gray.shape, arena_mask, car_info)
        pts = self._extract_corners(gray, bg_mask, car_info)
        kp, des = self._compute_orb(gray, bg_mask, car_info)
        self.ref_gray = gray.copy()
        self.ref_pts = pts.reshape(-1, 2).astype(np.float32) if pts is not None else None
        self.ref_orb_kp = kp
        self.ref_orb_des = des
        self.prev_gray = gray.copy()
        self.prev_pts = pts
        self.H_ref_to_curr = np.eye(3, dtype=np.float64)
        self.initialized = True

    def _corner_shift_px(self, H: np.ndarray, w: int, h: int) -> float:
        corners = np.array(
            [[0.0, 0.0], [w - 1.0, 0.0], [w - 1.0, h - 1.0], [0.0, h - 1.0]],
            dtype=np.float32,
        )
        warped = warp_points_homography(corners, H)
        return float(np.max(np.linalg.norm(warped - corners, axis=1)))

    def _lk_homography(
        self,
        src_gray: np.ndarray,
        dst_gray: np.ndarray,
        src_pts: np.ndarray,
        bg_mask: np.ndarray,
        init_dst_pts: np.ndarray | None = None,
    ) -> np.ndarray | None:
        h, w = dst_gray.shape
        min_dim = min(h, w)
        lk_win = odd_int(0.032 * float(min_dim), minimum=15)
        fb_thresh = max(1.0, 0.002 * float(min_dim))
        reproj_thresh = max(2.0, 0.005 * float(min_dim))

        src_f = src_pts.reshape(-1, 1, 2).astype(np.float32)
        if init_dst_pts is not None:
            init_f = init_dst_pts.reshape(-1, 1, 2).astype(np.float32)
            fwd_pts, st_fwd, _ = cv2.calcOpticalFlowPyrLK(
                src_gray,
                dst_gray,
                src_f,
                init_f.copy(),
                winSize=(lk_win, lk_win),
                maxLevel=3,
                criteria=self.lk_criteria,
                flags=cv2.OPTFLOW_USE_INITIAL_FLOW,
            )
            back_pts, st_back, _ = cv2.calcOpticalFlowPyrLK(
                dst_gray,
                src_gray,
                fwd_pts,
                src_f.copy(),
                winSize=(lk_win, lk_win),
                maxLevel=3,
                criteria=self.lk_criteria,
                flags=cv2.OPTFLOW_USE_INITIAL_FLOW,
            )
        else:
            fwd_pts, st_fwd, _ = cv2.calcOpticalFlowPyrLK(
                src_gray,
                dst_gray,
                src_f,
                None,
                winSize=(lk_win, lk_win),
                maxLevel=3,
                criteria=self.lk_criteria,
            )
            back_pts, st_back, _ = cv2.calcOpticalFlowPyrLK(
                dst_gray,
                src_gray,
                fwd_pts,
                None,
                winSize=(lk_win, lk_win),
                maxLevel=3,
                criteria=self.lk_criteria,
            )

        if fwd_pts is None or back_pts is None:
            return None

        src_xy = src_f.reshape(-1, 2)
        dst_xy = fwd_pts.reshape(-1, 2)
        fb_err = np.linalg.norm(src_xy - back_pts.reshape(-1, 2), axis=1)
        valid = (
            (st_fwd.reshape(-1) == 1)
            & (st_back.reshape(-1) == 1)
            & (fb_err <= fb_thresh)
            & (dst_xy[:, 0] >= 0.0)
            & (dst_xy[:, 0] < float(w))
            & (dst_xy[:, 1] >= 0.0)
            & (dst_xy[:, 1] < float(h))
        )
        if not np.any(valid):
            return None

        xs = np.clip(np.round(dst_xy[valid, 0]).astype(np.int32), 0, w - 1)
        ys = np.clip(np.round(dst_xy[valid, 1]).astype(np.int32), 0, h - 1)
        bg_ok = bg_mask[ys, xs] > 0
        src_good = src_xy[valid][bg_ok]
        dst_good = dst_xy[valid][bg_ok]
        if len(src_good) < MIN_LK_INLIERS:
            return None

        H, inliers = cv2.findHomography(src_good, dst_good, cv2.RANSAC, reproj_thresh)
        if H is None or inliers is None:
            return None
        inlier_count = int(inliers.sum())
        if inlier_count < MIN_LK_INLIERS:
            return None
        if float(inlier_count) / float(len(src_good)) < HOMOGRAPHY_INLIER_RATIO_LK:
            return None
        if not homography_is_valid(H, w, h):
            return None
        return H.astype(np.float64) / float(H[2, 2])

    def _orb_homography(self, curr_gray: np.ndarray, bg_mask: np.ndarray, car_info) -> np.ndarray | None:
        if self.ref_orb_des is None or self.ref_orb_kp is None:
            return None
        curr_kp, curr_des = self._compute_orb(curr_gray, bg_mask, car_info)
        if curr_des is None or len(curr_kp) < MIN_ORB_INLIERS:
            return None

        raw_matches = self.bf.knnMatch(self.ref_orb_des, curr_des, k=2)
        good = [m[0] for m in raw_matches if len(m) == 2 and m[0].distance < ORB_RATIO_TEST * m[1].distance]
        if len(good) < MIN_ORB_INLIERS:
            return None

        h, w = curr_gray.shape
        reproj_thresh = max(2.0, 0.005 * float(min(h, w)))
        src_pts = np.float32([self.ref_orb_kp[m.queryIdx].pt for m in good])
        dst_pts = np.float32([curr_kp[m.trainIdx].pt for m in good])
        H, inliers = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, reproj_thresh)
        if H is None or inliers is None:
            return None
        inlier_count = int(inliers.sum())
        if inlier_count < MIN_ORB_INLIERS:
            return None
        if float(inlier_count) / float(len(good)) < HOMOGRAPHY_INLIER_RATIO_ORB:
            return None
        if not homography_is_valid(H, w, h):
            return None
        return H.astype(np.float64) / float(H[2, 2])

    def _refine_from_reference(
        self,
        curr_gray: np.ndarray,
        bg_mask: np.ndarray,
        pred_H_ref_to_curr: np.ndarray,
    ) -> np.ndarray | None:
        if self.ref_gray is None or self.ref_pts is None or len(self.ref_pts) < MIN_LK_INLIERS:
            return None
        h, w = curr_gray.shape
        pred = warp_points_homography(self.ref_pts, pred_H_ref_to_curr)
        in_b = (
            (pred[:, 0] >= 0.0)
            & (pred[:, 0] < float(w))
            & (pred[:, 1] >= 0.0)
            & (pred[:, 1] < float(h))
        )
        if int(np.sum(in_b)) < MIN_LK_INLIERS:
            return None
        xs = np.clip(np.round(pred[in_b, 0]).astype(np.int32), 0, w - 1)
        ys = np.clip(np.round(pred[in_b, 1]).astype(np.int32), 0, h - 1)
        idxs = np.where(in_b)[0][bg_mask[ys, xs] > 0]
        if idxs.size < MIN_LK_INLIERS:
            return None
        return self._lk_homography(
            self.ref_gray, curr_gray, self.ref_pts[idxs], bg_mask, init_dst_pts=pred[idxs]
        )

    def update(
        self,
        curr_gray: np.ndarray,
        arena_mask: np.ndarray,
        car_info,
    ) -> tuple[np.ndarray | None, np.ndarray | None, float, str]:
        if not self.initialized:
            self.set_reference(curr_gray, arena_mask, car_info)
            return self.H_ref_to_curr.copy(), np.eye(3, dtype=np.float64), 0.0, "OK"

        h, w = curr_gray.shape
        min_dim = min(h, w)
        motion_deadband_px = max(0.35, 0.0005 * float(min_dim))

        bg_mask = build_background_feature_mask((h, w), arena_mask, car_info)
        H_old_ref = self.H_ref_to_curr.copy()

        # 1. Track previous -> current frame locally via forward-backward LK optical flow
        H_step = None
        if self.prev_gray is not None and self.prev_pts is not None and len(self.prev_pts) >= MIN_LK_INLIERS:
            H_step = self._lk_homography(self.prev_gray, curr_gray, self.prev_pts, bg_mask)

        # 2. Refine directly against reference frame to eliminate cumulative drift & slow creep
        H_new_ref = None
        used_orb = False
        if H_step is not None:
            pred_ref = H_step @ H_old_ref
            if homography_is_valid(pred_ref, w, h):
                pred_ref /= float(pred_ref[2, 2])
                H_refined = self._refine_from_reference(curr_gray, bg_mask, pred_ref)
                H_new_ref = H_refined if H_refined is not None else pred_ref

        # 3. Fallback to ORB ref -> curr matching for sudden large camera jumps
        if H_new_ref is None:
            H_orb = self._orb_homography(curr_gray, bg_mask, car_info)
            if H_orb is not None:
                H_new_ref = H_orb
                used_orb = True
                try:
                    H_step_orb = H_new_ref @ np.linalg.inv(H_old_ref)
                    if homography_is_valid(H_step_orb, w, h):
                        H_step = H_step_orb / float(H_step_orb[2, 2])
                except np.linalg.LinAlgError:
                    H_step = None

        # Refresh frame-to-frame corner pool for the next frame regardless of outcome
        self.prev_gray = curr_gray.copy()
        self.prev_pts = self._extract_corners(curr_gray, bg_mask, car_info)

        if H_new_ref is None:
            return None, None, 0.0, "LOST"

        if H_step is None:
            H_step = np.eye(3, dtype=np.float64)

        shift_step_px = self._corner_shift_px(H_step, w, h)
        # Measure drift vs previous reference homography too (catches slow sub-deadband creep)
        try:
            H_delta = H_new_ref @ np.linalg.inv(H_old_ref)
            shift_delta_px = self._corner_shift_px(H_delta, w, h)
        except np.linalg.LinAlgError:
            shift_delta_px = shift_step_px

        cam_shift_px = max(shift_step_px, shift_delta_px)
        if cam_shift_px < motion_deadband_px and not used_orb:
            return self.H_ref_to_curr.copy(), np.eye(3, dtype=np.float64), cam_shift_px, "OK"

        self.H_ref_to_curr = H_new_ref

        # Check whether camera panned or zoomed far enough to rebase the reference snapshot
        status = "TRK"
        if self.ref_pts is not None and len(self.ref_pts) > 0:
            warped_ref = warp_points_homography(self.ref_pts, self.H_ref_to_curr)
            in_view = (
                (warped_ref[:, 0] >= 0.0)
                & (warped_ref[:, 0] < float(w))
                & (warped_ref[:, 1] >= 0.0)
                & (warped_ref[:, 1] < float(h))
            )
            overlap = float(np.sum(in_view)) / float(len(self.ref_pts))
            center_scale = compute_homography_local_scale(
                self.H_ref_to_curr, np.array([0.5 * w, 0.5 * h], dtype=np.float32)
            )
            if (
                overlap < REANCHOR_MIN_OVERLAP
                or center_scale > REANCHOR_MAX_SCALE
                or center_scale < (1.0 / REANCHOR_MAX_SCALE)
            ):
                status = "REBASED"

        return self.H_ref_to_curr.copy(), H_step, cam_shift_px, status


class SharedState:
    def __init__(self):
        self.lock = threading.Lock()
        self.latest_frame = None
        self.frame_id = 0
        self.target_speeds = (0.0, 0.0)


def recv_exact(sock: socket.socket, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise ConnectionError("Client disconnected")
        buf.extend(chunk)
    return bytes(buf)


def handle_client(conn: socket.socket, addr, state: SharedState):
    conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    try:
        role = recv_exact(conn, 1)
        print(f"[Server] Client {addr} connected with role={role.decode(errors='replace')}")

        while True:
            if role in (b"C", b"B"):
                header = recv_exact(conn, 12)
                nbytes, width, height = struct.unpack(">III", header)
                payload = recv_exact(conn, nbytes)
                frame = np.frombuffer(payload, dtype=np.uint8).reshape((height, width, 3)).copy()
                with state.lock:
                    state.latest_frame = frame
                    state.frame_id += 1
                    wl, wr = state.target_speeds
            elif role == b"M":
                req = recv_exact(conn, 1)
                if req != b"G":
                    break
                with state.lock:
                    wl, wr = state.target_speeds
            else:
                break

            reply = json.dumps({"speed_left": float(wl), "speed_right": float(wr)}).encode("utf-8") + b"\n"
            conn.sendall(reply)
    except (ConnectionError, OSError) as exc:
        print(f"[Server] Client {addr} disconnected: {exc}")
    finally:
        conn.close()


def server_thread(state: SharedState):
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind((HOST, PORT))
    srv.listen(4)
    print(f"[Server] Listening on {HOST}:{PORT}...")
    while True:
        conn, addr = srv.accept()
        t = threading.Thread(target=handle_client, args=(conn, addr, state), daemon=True)
        t.start()


def make_aruco_detector(dict_name: str):
    if dict_name in _ARUCO_DETECTOR_CACHE:
        return _ARUCO_DETECTOR_CACHE[dict_name]

    dict_id = getattr(cv2.aruco, dict_name)
    dictionary = cv2.aruco.getPredefinedDictionary(dict_id)
    if hasattr(cv2.aruco, "ArucoDetector"):
        params = cv2.aruco.DetectorParameters()
        params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        detector = cv2.aruco.ArucoDetector(dictionary, params)
        fn = lambda gray: detector.detectMarkers(gray)
    else:
        params = cv2.aruco.DetectorParameters_create()
        params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        fn = lambda gray: cv2.aruco.detectMarkers(gray, dictionary, parameters=params)

    _ARUCO_DETECTOR_CACHE[dict_name] = fn
    return fn


def build_camera_matrix(width: int, height: int, fov_rad: float) -> np.ndarray:
    f = float(width) / (2.0 * math.tan(0.5 * fov_rad))
    return np.array(
        [
            [f, 0.0, 0.5 * float(width)],
            [0.0, f, 0.5 * float(height)],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )


def select_upward_ippe_pose(
    rvecs, tvecs, vision_state: dict, now_t: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    candidates = []
    for rvec, tvec in zip(rvecs, tvecs):
        rv = np.asarray(rvec, dtype=np.float64).reshape(3, 1)
        tv = np.asarray(tvec, dtype=np.float64).reshape(3)
        if tv[2] <= 0.0:
            continue
        R, _ = cv2.Rodrigues(rv)
        normal = R[:, 2].copy()
        n_norm = float(np.linalg.norm(normal))
        if n_norm > 1e-8:
            normal /= n_norm
        candidates.append((R, tv, normal))

    if not candidates:
        rv = np.asarray(rvecs[0], dtype=np.float64).reshape(3, 1)
        tv = np.asarray(tvecs[0], dtype=np.float64).reshape(3)
        R, _ = cv2.Rodrigues(rv)
        normal = R[:, 2] / max(float(np.linalg.norm(R[:, 2])), 1e-8)
        candidates.append((R, tv, normal))

    n_ref = vision_state.get("arena_normal")
    prev_t = vision_state.get("last_pose_t")
    vision_state["last_pose_t"] = now_t

    if n_ref is None:
        best_R, best_t, best_n = max(
            candidates, key=lambda item: -float(item[2][1]) - 0.5 * float(item[2][2])
        )
        vision_state["arena_normal"] = best_n.copy()
        return best_R, best_t, best_n

    best_R, best_t, best_n = max(candidates, key=lambda item: float(np.dot(item[2], n_ref)))

    dt = max(1e-3, min(0.5, now_t - prev_t)) if prev_t is not None else 0.033
    tau = NORMAL_MOVING_EMA_TAU_S if vision_state.get("camera_moving", False) else NORMAL_EMA_TAU_S
    alpha = 1.0 - math.exp(-dt / max(tau, 1e-3))
    ema_n = (1.0 - alpha) * n_ref + alpha * best_n
    ema_norm = float(np.linalg.norm(ema_n))
    if ema_norm > 1e-8:
        ema_n /= ema_norm
    vision_state["arena_normal"] = ema_n
    return best_R, best_t, ema_n


def refine_ground_center_with_wheels(
    frame: np.ndarray,
    est_ground: np.ndarray,
    car_radius_px: float,
) -> np.ndarray:
    h, w = frame.shape[:2]
    r = int(math.ceil(car_radius_px * 1.45))
    cx, cy = int(round(float(est_ground[0]))), int(round(float(est_ground[1])))
    x0, x1 = max(0, cx - r), min(w, cx + r + 1)
    y0, y1 = max(0, cy - r), min(h, cy + r + 1)
    if x1 <= x0 or y1 <= y0:
        return est_ground

    roi_hsv = cv2.cvtColor(frame[y0:y1, x0:x1], cv2.COLOR_BGR2HSV)
    yellow_mask = cv2.inRange(roi_hsv, WHEEL_HSV_LOWER, WHEEL_HSV_UPPER)
    num_labels, _, stats, centroids = cv2.connectedComponentsWithStats(yellow_mask, connectivity=8)

    car_area_px = math.pi * (car_radius_px ** 2)
    min_wheel_area = max(4.0, 0.025 * car_area_px)
    max_wheel_area = 1.20 * car_area_px
    max_snap_px = 0.30 * car_radius_px

    wheel_pts = []
    for lbl in range(1, num_labels):
        area = float(stats[lbl, cv2.CC_STAT_AREA])
        if min_wheel_area <= area <= max_wheel_area:
            wx = x0 + float(centroids[lbl][0])
            wy = y0 + float(centroids[lbl][1])
            wheel_pts.append(np.array([wx, wy], dtype=np.float32))

    if len(wheel_pts) >= 2:
        wheel_pts.sort(key=lambda p: float(np.linalg.norm(p - est_ground)))
        mid = 0.5 * (wheel_pts[0] + wheel_pts[1])
        if float(np.linalg.norm(mid - est_ground)) <= max_snap_px:
            return mid
    return est_ground


def detect_car_from_aruco(
    frame: np.ndarray,
    gray: np.ndarray,
    vision_state: dict,
    marker_height_m: float,
    yaw_offset_deg: float,
):
    h, w = gray.shape[:2]
    min_dim = min(h, w)
    min_marker_side_px = max(6.0, 0.01 * float(min_dim))

    K = build_camera_matrix(w, h, CAM_FOV_RAD)
    half_s = 0.5 * float(MARKER_SIZE_M)
    obj_pts = np.array(
        [
            [-half_s, +half_s, 0.0],
            [+half_s, +half_s, 0.0],
            [+half_s, -half_s, 0.0],
            [-half_s, -half_s, 0.0],
        ],
        dtype=np.float64,
    )

    locked_dict = vision_state.get("locked_dict")
    candidates = [locked_dict] if locked_dict else ARUCO_DICT_NAMES

    for name in candidates:
        detect_fn = make_aruco_detector(name)
        corners, ids, _ = detect_fn(gray)
        if ids is not None and len(ids) > 0:
            best_i = 0
            best_area = -1.0
            for idx_c, c in enumerate(corners):
                area = float(cv2.contourArea(np.asarray(c, dtype=np.float32).reshape(4, 2)))
                if area > best_area:
                    best_area = area
                    best_i = idx_c

            pts = np.asarray(corners[best_i], dtype=np.float32).reshape(4, 2)
            sides = [
                float(np.linalg.norm(pts[1] - pts[0])),
                float(np.linalg.norm(pts[2] - pts[1])),
                float(np.linalg.norm(pts[3] - pts[2])),
                float(np.linalg.norm(pts[0] - pts[3])),
            ]
            side_px = 0.25 * sum(sides)
            if side_px < min_marker_side_px:
                continue

            if vision_state.get("locked_dict") is None:
                vision_state["locked_dict"] = name
                print(f"[Vision] Locked ArUco dictionary: {name}")

            subpix_win = max(2, min(7, int(round(0.15 * side_px))))
            criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
            pts = cv2.cornerSubPix(
                gray, pts.reshape(-1, 1, 2), (subpix_win, subpix_win), (-1, -1), criteria
            ).reshape(4, 2)
            marker_center = pts.mean(axis=0)

            ok, rvecs, tvecs, _ = cv2.solvePnPGeneric(
                obj_pts,
                pts.reshape(-1, 1, 2).astype(np.float64),
                K,
                None,
                flags=cv2.SOLVEPNP_IPPE_SQUARE,
            )

            if ok and len(rvecs) > 0:
                R, tvec, arena_normal = select_upward_ippe_pose(
                    rvecs, tvecs, vision_state, time.monotonic()
                )
                psi = math.radians(yaw_offset_deg)

                p_ground_cam = tvec - float(marker_height_m) * arena_normal
                p_fwd_cam = p_ground_cam + float(MARKER_SIZE_M) * (
                    math.sin(psi) * R[:, 0] + math.cos(psi) * R[:, 1]
                )

                pts_3d_cam = np.vstack([p_ground_cam, p_fwd_cam]).reshape(-1, 1, 3)
                proj_uv, _ = cv2.projectPoints(
                    pts_3d_cam,
                    np.zeros((3, 1), dtype=np.float64),
                    np.zeros((3, 1), dtype=np.float64),
                    K,
                    None,
                )
                proj_uv = proj_uv.reshape(-1, 2)
                est_ground = proj_uv[0].astype(np.float32)
                fwd_ground = proj_uv[1].astype(np.float32)

                fwd_vec = fwd_ground - est_ground
                if float(np.linalg.norm(fwd_vec)) > 1e-4:
                    heading_rad = math.atan2(float(fwd_vec[1]), float(fwd_vec[0]))
                else:
                    top_mid = 0.5 * (pts[0] + pts[1])
                    bot_mid = 0.5 * (pts[2] + pts[3])
                    heading_rad = (
                        math.atan2(float(top_mid[1] - bot_mid[1]), float(top_mid[0] - bot_mid[0])) + psi
                    )
                heading_rad = wrap_angle(heading_rad)

                z_cam = max(float(tvec[2]), 1e-3)
                f_px = float(K[0, 0])
                car_radius_px = max(float(CAR_RADIUS_M * f_px / z_cam), 1.0)
            else:
                top_mid = 0.5 * (pts[0] + pts[1])
                bot_mid = 0.5 * (pts[2] + pts[3])
                fwd = top_mid - bot_mid
                heading_rad = wrap_angle(
                    math.atan2(float(fwd[1]), float(fwd[0])) + math.radians(yaw_offset_deg)
                )
                car_radius_px = max(float(side_px * (CAR_RADIUS_M / MARKER_SIZE_M)), 1.0)
                est_ground = marker_center.copy()

            ground_center = (
                refine_ground_center_with_wheels(frame, est_ground, car_radius_px)
                if USE_YELLOW_WHEEL_REFINEMENT
                else est_ground
            )

            marker_id = int(np.asarray(ids).reshape(-1)[best_i])
            return ground_center, marker_center, heading_rad, marker_id, pts, car_radius_px

    return None


def compute_neutral_chroma_threshold(chroma_vals: np.ndarray) -> float:
    if chroma_vals.size == 0:
        return 255.0
    cv_f = chroma_vals.astype(np.float32)
    c_med = float(np.median(cv_f))
    c_mad = float(np.median(np.abs(cv_f - c_med)))
    c_sigma = 1.4826 * c_mad
    return c_med + max(4.0 * c_sigma, 0.08 * 255.0)


def get_arena_interior_mask(blurred: np.ndarray, car_radius_px: float | None) -> np.ndarray:
    h, w = blurred.shape[:2]
    min_dim = min(h, w)
    if car_radius_px is not None:
        close_px = min(odd_int(3.8 * car_radius_px), odd_int(0.20 * min_dim))
    else:
        close_px = odd_int(0.13 * min_dim)

    # Downscale only for the large MORPH_CLOSE so live per-frame detection stays fast
    scale = min(1.0, ARENA_CLOSE_TARGET_KERNEL / float(max(close_px, 1)))
    if scale < 1.0:
        sw = max(32, int(round(w * scale)))
        sh = max(32, int(round(h * scale)))
        small_blur = cv2.resize(blurred, (sw, sh), interpolation=cv2.INTER_AREA)
        small_close_px = odd_int(close_px * scale, minimum=3)
    else:
        small_blur = blurred
        small_close_px = close_px

    _, white_mask = cv2.threshold(small_blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    close_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (small_close_px, small_close_px))
    solid_white = cv2.morphologyEx(white_mask, cv2.MORPH_CLOSE, close_k)

    contours, _ = cv2.findContours(solid_white, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    small_arena = np.zeros_like(small_blur)
    if contours:
        largest = max(contours, key=cv2.contourArea)
        cv2.drawContours(small_arena, [largest], -1, 255, thickness=cv2.FILLED)

    if scale < 1.0:
        up = cv2.resize(small_arena, (w, h), interpolation=cv2.INTER_LINEAR)
        arena_mask = (up > 127).astype(np.uint8) * 255
    else:
        arena_mask = small_arena

    wall_margin_px = max(2, int(round(0.01 * min_dim)))
    erode_k = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (2 * wall_margin_px + 1, 2 * wall_margin_px + 1)
    )
    arena_mask = cv2.erode(arena_mask, erode_k, borderType=cv2.BORDER_REPLICATE)
    return arena_mask


def extract_skeleton(binary_mask: np.ndarray) -> np.ndarray:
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


def detect_black_line(frame: np.ndarray, gray: np.ndarray, car_info):
    h, w = gray.shape[:2]
    min_dim = min(h, w)
    car_radius_px = float(car_info[5]) if car_info is not None else None

    blur_k = odd_int(0.012 * min_dim, minimum=3)
    frame_blur = cv2.GaussianBlur(frame, (blur_k, blur_k), 0)
    blurred = cv2.cvtColor(frame_blur, cv2.COLOR_BGR2GRAY)
    arena_mask = get_arena_interior_mask(blurred, car_radius_px)

    if ADAPTIVE_OR_OTSU == "adaptive":
        block_sz = odd_int(0.06 * min_dim, minimum=11)
        mask = cv2.adaptiveThreshold(
            blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, block_sz, 10
        )
    else:
        arena_vals = blurred[arena_mask > 0]
        if arena_vals.size > 0:
            otsu_t, _ = cv2.threshold(arena_vals, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            floor_vals = arena_vals[arena_vals > otsu_t]
            dark_vals = arena_vals[arena_vals <= otsu_t]
            if floor_vals.size > 0 and dark_vals.size > 0:
                i_floor = float(np.median(floor_vals))
                i_tape = float(np.percentile(dark_vals, 25))
                tape_thresh = i_tape + 0.32 * (i_floor - i_tape)
            else:
                tape_thresh = float(otsu_t)
            mask = (blurred <= tape_thresh).astype(np.uint8) * 255
        else:
            _, mask = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    b_ch, g_ch, r_ch = cv2.split(frame_blur)
    max_ch = cv2.max(cv2.max(b_ch, g_ch), r_ch)
    min_ch = cv2.min(cv2.min(b_ch, g_ch), r_ch)
    chroma = cv2.subtract(max_ch, min_ch)
    chroma_thresh = compute_neutral_chroma_threshold(chroma[arena_mask > 0])
    neutral_mask = (chroma.astype(np.float32) <= chroma_thresh).astype(np.uint8) * 255

    mask = cv2.bitwise_and(mask, neutral_mask)
    mask = cv2.bitwise_and(mask, arena_mask)

    if car_info is not None:
        sigma_blur = 0.3 * ((float(blur_k) - 1.0) * 0.5 - 1.0) + 0.8
        pad_px = max(2.0, 2.0 * sigma_blur)
        hull = compute_car_hull_pts(car_info, pad_px=pad_px, base_scale=CAR_MASK_SCALE)
        cv2.fillConvexPoly(mask, hull, 0)

    morph_k = odd_int(0.004 * min_dim, minimum=3)
    open_el = cv2.getStructuringElement(
        cv2.MORPH_CROSS if morph_k == 3 else cv2.MORPH_ELLIPSE, (morph_k, morph_k)
    )
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, open_el)
    close_el = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (morph_k, morph_k))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, close_el)

    arena_area = cv2.countNonZero(arena_mask)
    if arena_area <= 0:
        arena_area = h * w
    min_line_area_px = max(1, int(round(0.0005 * float(arena_area))))

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    maze_mask = np.zeros_like(mask)
    for lbl in range(1, num_labels):
        if stats[lbl, cv2.CC_STAT_AREA] >= min_line_area_px:
            maze_mask[labels == lbl] = 255

    if cv2.countNonZero(maze_mask) > 0:
        dist_pre = cv2.distanceTransform(maze_mask, cv2.DIST_L2, 5)
        nz = dist_pre[dist_pre > 0]
        if nz.size > 0:
            est_hw = float(np.percentile(nz, 75))
            max_pinhole_area = math.pi * (est_hw ** 2)
            contours, hierarchy = cv2.findContours(maze_mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
            if hierarchy is not None:
                for idx_c, h_info in enumerate(hierarchy[0]):
                    if h_info[3] != -1 and cv2.contourArea(contours[idx_c]) <= max_pinhole_area:
                        cv2.drawContours(maze_mask, contours, idx_c, 255, thickness=cv2.FILLED)

    skel = extract_skeleton(maze_mask)
    ys, xs = np.where(skel > 0)
    centerline_xy = np.column_stack((xs, ys)) if len(xs) > 0 else np.empty((0, 2), dtype=np.int32)
    dist_map = cv2.distanceTransform(maze_mask, cv2.DIST_L2, 5) if cv2.countNonZero(maze_mask) > 0 else None

    tape_half_w = None
    if dist_map is not None and len(centerline_xy) > 0:
        skel_vals = dist_map[centerline_xy[:, 1], centerline_xy[:, 0]]
        skel_vals = skel_vals[skel_vals > 0]
        if skel_vals.size > 0:
            tape_half_w = float(np.median(skel_vals))

    return maze_mask, centerline_xy, dist_map, tape_half_w, arena_mask


def detect_goal_box(
    maze_mask: np.ndarray,
    centerline_xy: np.ndarray,
    tape_half_w: float | None,
    car_info=None,
    dist_map=None,
):
    if cv2.countNonZero(maze_mask) == 0 or tape_half_w is None or tape_half_w <= 0.0:
        return None

    h, w = maze_mask.shape
    if dist_map is None:
        dist_map = cv2.distanceTransform(maze_mask, cv2.DIST_L2, 5)
    if float(dist_map.max()) <= 0.0:
        return None

    box_thresh = tape_half_w * GOAL_BOX_MIN_RATIO
    core_mask = (dist_map >= box_thresh).astype(np.uint8) * 255
    if cv2.countNonZero(core_mask) == 0:
        return None

    _, maze_labels, maze_stats, _ = cv2.connectedComponentsWithStats(maze_mask, connectivity=8)
    car_maze_lbl = -1
    car_ground = None
    car_excl_radius = 0.0
    if car_info is not None:
        car_ground = car_info[0]
        car_r = float(car_info[5])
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

        if bx <= edge_pad or by <= edge_pad or (bx + bw) >= w - edge_pad or (by + bh) >= h - edge_pad:
            continue

        cand_c = np.array([float(centroids[lbl][0]), float(centroids[lbl][1])], dtype=np.float32)
        if car_ground is not None and float(np.linalg.norm(cand_c - car_ground)) < car_excl_radius:
            continue

        comp_mask = labels == lbl
        core_area = float(stats[lbl, cv2.CC_STAT_AREA])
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

        if peak < local_half_w * GOAL_BOX_MIN_RATIO:
            continue

        conn_mult = 1.25 if (car_maze_lbl > 0 and p_lbl == car_maze_lbl) else 1.0
        score = conn_mult * ((peak / max(local_half_w, 1e-3)) ** 2) * core_area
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


def segment_stays_on_maze(a: np.ndarray, b: np.ndarray, walkable_mask: np.ndarray) -> bool:
    vec = b - a
    length = float(np.linalg.norm(vec))
    if length < 1e-3:
        return True
    h, w = walkable_mask.shape
    steps = max(int(math.ceil(length)), 2)
    for t in np.linspace(0.0, 1.0, steps):
        pt = a + float(t) * vec
        px, py = int(round(float(pt[0]))), int(round(float(pt[1])))
        if px < 0 or px >= w or py < 0 or py >= h:
            return False
        if walkable_mask[py, px] == 0:
            return False
    return True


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
    ix = x1 + t * (x2 - x1)
    iy = y1 + t * (y2 - y1)
    return np.array([ix, iy], dtype=np.float32)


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
    verts: list,
    walkable_mask: np.ndarray,
    centerline_xy: np.ndarray | None,
    tape_half_w: float,
) -> list:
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
        if apex is None:
            continue

        if float(np.linalg.norm(apex - refined[i])) > max_shift:
            continue

        ax, ay = int(round(float(apex[0]))), int(round(float(apex[1])))
        if not (0 <= ax < w and 0 <= ay < h) or walkable_mask[ay, ax] == 0:
            continue

        if segment_stays_on_maze(refined[i - 1], apex, walkable_mask) and segment_stays_on_maze(
            apex, refined[i + 1], walkable_mask
        ):
            refined[i] = apex

    return refined


def find_front_line_seed(
    walkable_mask: np.ndarray,
    dist_map: np.ndarray,
    start_ground_pos: np.ndarray,
    heading_rad: float,
    car_radius_px: float,
    tape_half_w: float,
    reachable_set: set | None = None,
) -> tuple[int, int] | None:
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
                if walkable_mask[cy, cx] == 0:
                    continue
                if reachable_set is not None and (cx, cy) not in reachable_set:
                    continue
                score = abs(float(lat)) * 1.5 - 0.5 * float(dist_map[cy, cx])
                if score < best_score:
                    best_score = score
                    best_pt = (cx, cy)
            if best_pt is not None:
                return best_pt

    return None


def simplify_path_on_line(
    pixel_path: list,
    walkable_mask: np.ndarray,
    dist_map: np.ndarray,
    tape_half_w: float,
    car_radius_px: float,
    centerline_xy: np.ndarray | None = None,
) -> list:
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
        dists = np.linalg.norm(path_arr - v, axis=1)
        idx = int(np.argmin(dists))
        if idx > chosen_indices[-1]:
            chosen_indices.append(idx)
    if chosen_indices[-1] != n - 1:
        chosen_indices.append(n - 1)

    min_span = max(2, int(round(tape_half_w)))

    def enforce_on_line(i0: int, i1: int) -> list:
        if i1 - i0 <= min_span:
            return [i0]
        p0 = snap_to_line_center(path_arr[i0], dist_map, snap_r)
        p1 = snap_to_line_center(path_arr[i1], dist_map, snap_r)
        if segment_stays_on_maze(p0, p1, walkable_mask):
            return [i0]
        mid = (i0 + i1) // 2
        return enforce_on_line(i0, mid) + enforce_on_line(mid, i1)

    valid_indices = []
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
            turn_deg = math.degrees(math.acos(cos_a))
            if turn_deg < MIN_TURN_ANGLE_DEG and segment_stays_on_maze(p_prev, p_next, walkable_mask):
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
                if math.degrees(math.acos(cos_turn)) >= MIN_TURN_ANGLE_DEG:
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

    # Pass D: Drop interior waypoints clustered too tightly together
    min_cp_spacing = max(2.0 * tape_half_w, 0.75 * car_radius_px)
    if len(verts) >= 3:
        spaced = [verts[0]]
        for i in range(1, len(verts) - 1):
            if float(np.linalg.norm(verts[i] - spaced[-1])) >= min_cp_spacing:
                spaced.append(verts[i])
        spaced.append(verts[-1])
        if len(spaced) >= 3 and float(np.linalg.norm(spaced[-2] - spaced[-1])) < min_cp_spacing:
            spaced.pop(-2)
        verts = spaced

    return verts


def _solve_dijkstra_from_goal(
    walkable_mask: np.ndarray,
    dist_map: np.ndarray,
    goal_pos: np.ndarray,
    tape_half_w: float,
):
    ys, xs = np.where(walkable_mask > 0)
    if len(xs) == 0:
        return {}, None
    pts = np.column_stack((xs, ys)).astype(np.float32)

    goal_dists = np.linalg.norm(pts - goal_pos, axis=1)
    g_idx = int(np.argmin(goal_dists))
    goal_seed = (int(xs[g_idx]), int(ys[g_idx]))

    h, w = walkable_mask.shape
    nbrs = [
        (-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0),
        (-1, -1, 1.4142), (1, -1, 1.4142), (-1, 1, 1.4142), (1, 1, 1.4142),
    ]

    hw_norm = max(float(tape_half_w), 1.0)
    cost_to_goal = {goal_seed: 0.0}
    next_toward_goal = {goal_seed: None}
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


def build_maze_path_to_goal(
    maze_mask: np.ndarray,
    centerline_xy: np.ndarray,
    start_ground_pos: np.ndarray,
    start_heading_rad: float,
    goal_pos: np.ndarray,
    car_radius_px: float,
    tape_half_w: float,
    dist_map=None,
) -> tuple[list, np.ndarray | None]:
    if cv2.countNonZero(maze_mask) == 0 or tape_half_w <= 0.0:
        return [], None

    if dist_map is None:
        dist_map = cv2.distanceTransform(maze_mask, cv2.DIST_L2, 5)
    base_walkable = maze_mask.copy()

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

    next_toward_goal, _ = _solve_dijkstra_from_goal(fwd_blocked_mask, dist_map, goal_pos, tape_half_w)
    active_walkable = fwd_blocked_mask
    front_seed = find_front_line_seed(
        active_walkable,
        dist_map,
        start_ground_pos,
        start_heading_rad,
        car_radius_px,
        tape_half_w,
        reachable_set=set(next_toward_goal.keys()),
    )

    if front_seed is None:
        next_toward_goal, _ = _solve_dijkstra_from_goal(base_walkable, dist_map, goal_pos, tape_half_w)
        active_walkable = base_walkable
        front_seed = find_front_line_seed(
            active_walkable,
            dist_map,
            start_ground_pos,
            start_heading_rad,
            car_radius_px,
            tape_half_w,
            reachable_set=set(next_toward_goal.keys()),
        )

    if front_seed is None:
        return [], None

    snap_r = max(2, int(round(0.6 * tape_half_w)))
    front_entry_pt = snap_to_line_center(
        np.array([float(front_seed[0]), float(front_seed[1])], dtype=np.float32),
        dist_map,
        snap_r,
    )

    pixel_path = []
    cur = front_seed
    while cur is not None:
        pixel_path.append([float(cur[0]), float(cur[1])])
        cur = next_toward_goal[cur]

    if len(pixel_path) < 2:
        return [goal_pos.astype(np.float32)], front_entry_pt

    corners = simplify_path_on_line(
        pixel_path,
        active_walkable,
        dist_map,
        tape_half_w=tape_half_w,
        car_radius_px=car_radius_px,
        centerline_xy=centerline_xy,
    )
    corners[-1] = goal_pos.astype(np.float32)

    if len(corners) >= 2:
        v_entry = corners[0] - start_ground_pos
        v_corr = corners[1] - corners[0]
        n_e = float(np.linalg.norm(v_entry))
        n_c = float(np.linalg.norm(v_corr))
        if n_e > 1e-3 and n_c > 1e-3:
            cos_e = max(-1.0, min(1.0, float(np.dot(v_entry / n_e, v_corr / n_c))))
            if (
                math.degrees(math.acos(cos_e)) < 0.65 * MIN_TURN_ANGLE_DEG
                and segment_stays_on_maze(corners[0], corners[1], active_walkable)
            ):
                corners.pop(0)

    return corners, front_entry_pt


def closest_point_on_segment(pt: np.ndarray, a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, float]:
    ab = b - a
    ab_len_sq = float(np.dot(ab, ab))
    if ab_len_sq < 1e-6:
        return a.copy(), float(np.linalg.norm(pt - a))
    t = max(0.0, min(1.0, float(np.dot(pt - a, ab)) / ab_len_sq))
    proj = a + t * ab
    return proj, float(np.linalg.norm(pt - proj))


class MovementController:
    def __init__(self):
        self.camera_tracker = CameraTracker()
        self.paused = False
        self.reset()

    def reset(self):
        self.start_pos = None
        self.front_entry_pos = None
        self.goal_pos = None
        self.goal_radius_px = 0.0
        self.stable_detect_count = 0

        self.prev_ground_center = None
        self.prev_heading_rad = None
        self.prev_frame_t = None
        self.settled_streak = 0

        self.checkpoints = []
        self.visited_cps = []
        self.current_cp_idx = 0
        self.segment_origin = None
        self.segment_origin_cp_idx = -1
        self.phase_timer_t = 0.0
        self.state = "WAITING"
        self.on_line = True

        # Unwarped reference geometry (projected onto every live frame by H_ref_to_curr)
        self.ref_start_pos = None
        self.ref_front_entry_pos = None
        self.ref_goal_pos = None
        self.ref_goal_radius_px = 0.0
        self.ref_checkpoints = []

        self.camera_tracker.reset()
        self.cam_status = "OK"
        self.cam_shift_px = 0.0
        self.misalign_streak = 0
        self.needs_reacquire = False

    def _rebase_reference(self, gray: np.ndarray, arena_mask: np.ndarray, car_info):
        self.ref_start_pos = self.start_pos.copy() if self.start_pos is not None else None
        self.ref_front_entry_pos = self.front_entry_pos.copy() if self.front_entry_pos is not None else None
        self.ref_goal_pos = self.goal_pos.copy() if self.goal_pos is not None else None
        self.ref_goal_radius_px = float(self.goal_radius_px)
        self.ref_checkpoints = [cp.copy() for cp in self.checkpoints]
        self.camera_tracker.set_reference(gray, arena_mask, car_info)

    def _apply_ref_homography(self, H: np.ndarray):
        if self.ref_start_pos is not None:
            self.start_pos = warp_points_homography(self.ref_start_pos, H)[0]
        if self.ref_front_entry_pos is not None:
            self.front_entry_pos = warp_points_homography(self.ref_front_entry_pos, H)[0]
        if self.ref_goal_pos is not None:
            local_scale = compute_homography_local_scale(H, self.ref_goal_pos)
            self.goal_pos = warp_points_homography(self.ref_goal_pos, H)[0]
            self.goal_radius_px = self.ref_goal_radius_px * local_scale
        if self.ref_checkpoints:
            warped_cps = warp_points_homography(np.vstack(self.ref_checkpoints), H)
            self.checkpoints = [warped_cps[i].copy() for i in range(len(warped_cps))]
        if self.segment_origin_cp_idx >= 0 and self.segment_origin_cp_idx < len(self.checkpoints):
            self.segment_origin = self.checkpoints[self.segment_origin_cp_idx].copy()
        elif self.start_pos is not None:
            self.segment_origin = self.start_pos.copy()

    def _replan_for_camera_move(
        self,
        ground_center: np.ndarray,
        gray: np.ndarray,
        arena_mask: np.ndarray,
        car_info,
        vision_state: dict,
    ):
        print("[Move] Camera view changed significantly — re-detecting goal and path on live frame.")
        self.start_pos = ground_center.copy()
        self.front_entry_pos = None
        self.goal_pos = None
        self.goal_radius_px = 0.0
        self.checkpoints = []
        self.visited_cps = []
        self.current_cp_idx = 0
        self.segment_origin = self.start_pos.copy()
        self.segment_origin_cp_idx = -1
        self.misalign_streak = 0
        self.needs_reacquire = False
        self.settled_streak = 0
        self.prev_ground_center = None
        self.prev_heading_rad = None
        vision_state["arena_normal"] = None
        self._rebase_reference(gray, arena_mask, car_info)

    def _validate_warped_path_on_mask(
        self,
        maze_mask: np.ndarray,
        tape_half_w: float | None,
        car_info,
    ) -> bool:
        if tape_half_w is None or tape_half_w <= 0.0 or cv2.countNonZero(maze_mask) == 0:
            return True

        h, w = maze_mask.shape
        car_ground = car_info[0] if car_info is not None else None
        car_excl_r = 1.6 * float(car_info[5]) if car_info is not None else 0.0

        # 1. Verify goal box still sits on black tape when visible and unoccluded
        if self.goal_pos is not None:
            gx, gy = int(round(float(self.goal_pos[0]))), int(round(float(self.goal_pos[1])))
            if 0 <= gx < w and 0 <= gy < h:
                goal_occluded = (
                    car_ground is not None and float(np.linalg.norm(self.goal_pos - car_ground)) <= car_excl_r
                )
                if not goal_occluded:
                    gr = max(2, int(round(2.0 * tape_half_w)))
                    patch = maze_mask[max(0, gy - gr):min(h, gy + gr + 1), max(0, gx - gr):min(w, gx + gr + 1)]
                    if cv2.countNonZero(patch) == 0:
                        return False

        # 2. Sample unvisited corridor segments and verify they stay aligned with live tape
        n_cps = len(self.checkpoints)
        if n_cps == 0 or self.current_cp_idx >= n_cps:
            return True

        step_px = max(2.0, tape_half_w)
        tol_px = max(2, int(round(1.2 * tape_half_w)))
        segs = []
        if self.segment_origin is not None and self.segment_origin_cp_idx >= 0:
            segs.append((self.segment_origin, self.checkpoints[self.current_cp_idx]))
        for k in range(self.current_cp_idx, n_cps - 1):
            segs.append((self.checkpoints[k], self.checkpoints[k + 1]))

        total_checked = 0
        off_count = 0
        for a, b in segs:
            vec = b - a
            seg_len = float(np.linalg.norm(vec))
            if seg_len < 1e-3:
                continue
            n_samples = max(2, int(math.ceil(seg_len / step_px)))
            for t in np.linspace(0.0, 1.0, n_samples):
                pt = a + float(t) * vec
                px, py = int(round(float(pt[0]))), int(round(float(pt[1])))
                if not (0 <= px < w and 0 <= py < h):
                    continue
                if car_ground is not None and float(np.linalg.norm(pt - car_ground)) <= car_excl_r:
                    continue
                patch = maze_mask[max(0, py - tol_px):min(h, py + tol_px + 1), max(0, px - tol_px):min(w, px + tol_px + 1)]
                total_checked += 1
                if cv2.countNonZero(patch) == 0:
                    off_count += 1

        if total_checked >= 5 and (float(off_count) / float(total_checked)) > MISALIGN_OFF_TAPE_RATIO:
            return False
        return True

    def _retire_up_to(self, idx: int):
        n = len(self.checkpoints)
        if n == 0:
            return
        clamped = min(idx, n - 1)
        for i in range(self.current_cp_idx, clamped + 1):
            self.visited_cps[i] = True
        self.segment_origin_cp_idx = clamped
        self.segment_origin = self.checkpoints[clamped].copy()
        self.current_cp_idx = max(self.current_cp_idx, clamped + 1)

    def _skip_already_passed_centers(
        self,
        ground_center: np.ndarray,
        skip_radius_px: float,
        tape_half_w: float,
        car_radius_px: float,
    ):
        n_cps = len(self.checkpoints)
        if self.current_cp_idx >= n_cps:
            return

        best_j = -1
        best_d = skip_radius_px
        for j in range(self.current_cp_idx + 1, min(n_cps, self.current_cp_idx + 4)):
            d = float(np.linalg.norm(self.checkpoints[j] - ground_center))
            if d <= best_d:
                best_d = d
                best_j = j
        if best_j != -1:
            print(f"[Move] Reached downstream center C{best_j} — retiring earlier centers.")
            self._retire_up_to(best_j - 1)

        min_along_px = 0.6 * tape_half_w
        seg_slack_px = 0.3 * tape_half_w
        max_next_off_px = 1.1 * car_radius_px

        while self.current_cp_idx < n_cps - 1:
            c_curr = self.checkpoints[self.current_cp_idx]
            c_next = self.checkpoints[self.current_cp_idx + 1]
            v_out = c_next - c_curr
            len_out = float(np.linalg.norm(v_out))
            if len_out < 1e-3:
                self._retire_up_to(self.current_cp_idx)
                continue

            dir_out = v_out / len_out
            along_out = float(np.dot(ground_center - c_curr, dir_out))
            _, d_next_seg = closest_point_on_segment(ground_center, c_curr, c_next)
            _, d_curr_seg = closest_point_on_segment(ground_center, self.segment_origin, c_curr)

            if along_out > min_along_px and d_next_seg <= min(d_curr_seg + seg_slack_px, max_next_off_px):
                print(f"[Move] Already past C{self.current_cp_idx} — advancing to C{self.current_cp_idx + 1}.")
                self._retire_up_to(self.current_cp_idx)
            else:
                break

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

    def step(
        self,
        gray: np.ndarray,
        car_info,
        maze_mask: np.ndarray,
        centerline_xy: np.ndarray,
        tape_half_w: float | None,
        arena_mask: np.ndarray,
        vision_state: dict,
        dist_map=None,
    ):
        # Update floor-plane homography even while paused or temporarily missing the ArUco marker
        vision_state["camera_moving"] = False
        replan_blocked = False
        if self.start_pos is not None:
            H_ref, H_step, cam_shift_px, cam_status = self.camera_tracker.update(gray, arena_mask, car_info)
            self.cam_shift_px = cam_shift_px
            self.cam_status = cam_status
            vision_state["camera_moving"] = cam_status in ("TRK", "REBASED", "LOST")

            if cam_status == "LOST":
                self.needs_reacquire = True
                self.prev_ground_center = None
                self.prev_heading_rad = None
                if car_info is not None and cv2.countNonZero(maze_mask) > 0:
                    self._replan_for_camera_move(car_info[0], gray, arena_mask, car_info, vision_state)
                else:
                    replan_blocked = True
            else:
                self._apply_ref_homography(H_ref)
                if self.prev_ground_center is not None and H_step is not None:
                    old_pt = self.prev_ground_center.copy()
                    self.prev_ground_center = warp_points_homography(old_pt, H_step)[0]
                    if self.prev_heading_rad is not None:
                        self.prev_heading_rad = wrap_angle(
                            warp_heading_with_homography(H_step, old_pt, self.prev_heading_rad)
                        )
                if cam_status == "REBASED":
                    self._rebase_reference(gray, arena_mask, car_info)

                if self.checkpoints and cv2.countNonZero(maze_mask) > 0:
                    if not self._validate_warped_path_on_mask(maze_mask, tape_half_w, car_info):
                        self.misalign_streak += 1
                        if self.misalign_streak >= MISALIGN_STREAK_LIMIT and car_info is not None:
                            self._replan_for_camera_move(car_info[0], gray, arena_mask, car_info, vision_state)
                        else:
                            replan_blocked = True
                    else:
                        self.misalign_streak = 0
                        self.needs_reacquire = False
        else:
            self.cam_shift_px = 0.0
            self.cam_status = "IDLE"

        if self.paused:
            self.state = "PAUSED"
            self.settled_streak = 0
            return (0.0, 0.0), None, None, 0.0, 0.0

        if car_info is None:
            self.state = "CAMERA_LOST" if replan_blocked else "NO_CAR"
            self.stable_detect_count = 0
            self.settled_streak = 0
            self.prev_frame_t = None
            return (0.0, 0.0), None, None, 0.0, 0.0

        if replan_blocked:
            self.state = "RETRACKING"
            self.settled_streak = 0
            return (0.0, 0.0), None, None, 0.0, 0.0

        ground_center, _, heading_rad, _, _, car_radius_px = car_info
        now_t = time.monotonic()

        teleport_dist_px = 3.75 * car_radius_px
        if (
            self.prev_ground_center is not None
            and float(np.linalg.norm(ground_center - self.prev_ground_center)) > teleport_dist_px
        ):
            print("[Move] Car teleport/reset detected — resetting path.")
            self.reset()

        if self.prev_ground_center is not None and self.prev_frame_t is not None:
            dt = max(1e-3, min(0.5, now_t - self.prev_frame_t))
            lin_vel_radii_s = float(np.linalg.norm(ground_center - self.prev_ground_center)) / (
                dt * max(car_radius_px, 1.0)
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

        if self.start_pos is None:
            self.stable_detect_count += 1
            if self.stable_detect_count < 3:
                self.state = "LOCKING_START"
                return (0.0, 0.0), None, None, 0.0, 0.0
            self.start_pos = ground_center.copy()
            self.segment_origin = self.start_pos.copy()
            self.segment_origin_cp_idx = -1
            self._rebase_reference(gray, arena_mask, car_info)
            print(f"[Move] START locked at ({self.start_pos[0]:.1f}, {self.start_pos[1]:.1f})")

        if tape_half_w is None or tape_half_w <= 0.0:
            self.state = "NO_PATH"
            return (0.0, 0.0), None, None, 0.0, 0.0

        arrival_radius_px = max(0.5 * tape_half_w, 0.5 * car_radius_px)
        slowdown_dist_px = 1.8 * car_radius_px
        plane_max_off_px = max(3.0 * tape_half_w, 1.2 * car_radius_px)
        skip_radius_px = 1.3 * arrival_radius_px
        trim_horizon_px = 2.75 * car_radius_px
        aim_lookahead_px = 1.2 * car_radius_px
        snap_r = max(2, int(round(0.5 * tape_half_w)))
        snap_max_shift_px = 0.6 * tape_half_w
        plane_rem_tol_px = 0.3 * arrival_radius_px

        if self.goal_pos is None and cv2.countNonZero(maze_mask) > 0:
            goal_det = detect_goal_box(maze_mask, centerline_xy, tape_half_w, car_info, dist_map=dist_map)
            if goal_det is not None:
                self.goal_pos, self.goal_radius_px = goal_det
                self._rebase_reference(gray, arena_mask, car_info)
                print(
                    f"[Move] GOAL detected at ({self.goal_pos[0]:.1f}, {self.goal_pos[1]:.1f}) "
                    f"(r={self.goal_radius_px:.1f} px)"
                )

        if self.goal_pos is None:
            self.state = "NO_GOAL_BOX"
            return (0.0, 0.0), None, None, 0.0, 0.0

        if not self.checkpoints and cv2.countNonZero(maze_mask) > 0:
            self.checkpoints, self.front_entry_pos = build_maze_path_to_goal(
                maze_mask,
                centerline_xy,
                self.start_pos,
                heading_rad,
                self.goal_pos,
                car_radius_px,
                tape_half_w=tape_half_w,
                dist_map=dist_map,
            )
            self.visited_cps = [False] * len(self.checkpoints)
            self.current_cp_idx = 0
            self.segment_origin = self.start_pos.copy()
            self.segment_origin_cp_idx = -1
            self.state = "FACE_CENTER"
            if self.checkpoints:
                self._rebase_reference(gray, arena_mask, car_info)
                print(f"[Move] Path solved with {len(self.checkpoints)} centers.")

        n_cps = len(self.checkpoints)
        if n_cps == 0:
            self.state = "NO_PATH"
            return (0.0, 0.0), None, None, 0.0, 0.0

        if self.current_cp_idx >= n_cps:
            self.state = "FINISHED"
            return (0.0, 0.0), None, None, 0.0, 0.0

        if self.state != "STOP":
            self._skip_already_passed_centers(ground_center, skip_radius_px, tape_half_w, car_radius_px)
            if self.current_cp_idx >= n_cps:
                self.state = "FINISHED"
                return (0.0, 0.0), None, None, 0.0, 0.0

        center_a = self.segment_origin
        center_b = self.checkpoints[self.current_cp_idx]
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
        is_final_goal = self.current_cp_idx == n_cps - 1
        dist_to_b = float(np.linalg.norm(center_b - ground_center))
        rem_along_ab = float(np.dot(center_b - ground_center, dir_ab))

        if self.state == "STOP":
            elapsed = now_t - self.phase_timer_t
            if self.settled_streak >= 2 or elapsed >= SETTLE_MAX_HOLD_S:
                self._retire_up_to(self.current_cp_idx)
                if self.current_cp_idx >= n_cps:
                    self.state = "FINISHED"
                    return (0.0, 0.0), None, None, 0.0, off_line_dist
                self.state = "FACE_CENTER"
            return (0.0, 0.0), center_b, closest_line_pt, 0.0, off_line_dist

        if self.state == "FACE_CENTER":
            heading_err = wrap_angle(corridor_angle_ab - heading_rad)
            if abs(math.degrees(heading_err)) <= FACE_CENTER_TOL_DEG:
                self.state = "SETTLE"
                self.phase_timer_t = now_t
                self.settled_streak = 0
                return (0.0, 0.0), center_b, closest_line_pt, heading_err, off_line_dist

            w_piv = self._slow_pivot_speed(heading_err)
            return (w_piv, -w_piv), center_b, closest_line_pt, heading_err, off_line_dist

        if self.state == "SETTLE":
            heading_err = wrap_angle(corridor_angle_ab - heading_rad)
            elapsed = now_t - self.phase_timer_t
            if self.settled_streak >= 2 or elapsed >= SETTLE_MAX_HOLD_S:
                if abs(math.degrees(heading_err)) <= FACE_CENTER_TOL_DEG:
                    self.state = "MOVE_FORWARD"
                else:
                    self.state = "FACE_CENTER"
            return (0.0, 0.0), center_b, closest_line_pt, heading_err, off_line_dist

        if is_final_goal:
            goal_stop_r = max(arrival_radius_px, self.goal_radius_px * 0.50)
            if dist_to_b <= goal_stop_r:
                self._retire_up_to(self.current_cp_idx)
                self.state = "FINISHED"
                return (0.0, 0.0), None, None, 0.0, off_line_dist
        else:
            crossed_b_plane = rem_along_ab <= plane_rem_tol_px and off_line_dist <= plane_max_off_px
            if dist_to_b <= arrival_radius_px or crossed_b_plane:
                self.state = "STOP"
                self.phase_timer_t = now_t
                self.settled_streak = 0
                return (0.0, 0.0), center_b, closest_line_pt, 0.0, off_line_dist

        right_ab = np.array([-float(dir_ab[1]), float(dir_ab[0])], dtype=np.float32)
        signed_lat_err = float(np.dot(ground_center - closest_line_pt, right_ab))

        max_trim_rad = math.radians(MAX_LATERAL_TRIM_DEG)
        trim_rad = max(-max_trim_rad, min(max_trim_rad, math.atan2(-signed_lat_err, trim_horizon_px)))
        desired_heading = wrap_angle(corridor_angle_ab + trim_rad)
        heading_err = wrap_angle(desired_heading - heading_rad)

        along_s = max(0.0, min(len_ab, float(np.dot(ground_center - center_a, dir_ab))))
        aim_s = min(len_ab, along_s + aim_lookahead_px)
        aim_pt = center_a + aim_s * dir_ab

        if abs(math.degrees(heading_err)) > REORIENT_TRIGGER_DEG and dist_to_b > arrival_radius_px:
            self.state = "FACE_CENTER"
            return (0.0, 0.0), center_b, closest_line_pt, heading_err, off_line_dist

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
        return (speed_left, speed_right), aim_pt, closest_line_pt, heading_err, off_line_dist


def draw_debug_overlay(
    frame: np.ndarray,
    car_info,
    maze_mask: np.ndarray,
    centerline_xy: np.ndarray,
    tape_half_w: float | None,
    controller: MovementController,
    speeds,
    aim_pt,
    closest_line_pt,
    heading_err: float,
    off_line_dist: float,
    marker_height_m: float,
    yaw_offset_deg: float,
):
    vis = frame.copy()
    h, w = vis.shape[:2]
    font_s = max(0.35, float(h) / 1100.0)
    font_t = max(1, int(round(font_s * 3.0)))
    x_hud = max(6, int(round(0.01 * w)))
    y_hud1 = max(18, int(round(0.04 * h)))
    y_hud2 = y_hud1 + max(18, int(round(0.045 * h)))

    green_overlay = np.zeros_like(vis)
    green_overlay[maze_mask > 0] = (0, 200, 0)
    vis = cv2.addWeighted(vis, 1.0, green_overlay, 0.30, 0)

    if len(centerline_xy) > 0:
        skel_vis = np.zeros((h, w), dtype=np.uint8)
        skel_vis[centerline_xy[:, 1], centerline_xy[:, 0]] = 255
        skel_thick = max(1, int(round(0.35 * tape_half_w))) if tape_half_w else 1
        if skel_thick > 1:
            k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (skel_thick, skel_thick))
            skel_vis = cv2.dilate(skel_vis, k)
        vis[skel_vis > 0] = (0, 0, 255)

    dot_r = max(3, int(round(0.75 * tape_half_w))) if tape_half_w else 4

    if controller.goal_pos is not None:
        gx, gy = int(round(float(controller.goal_pos[0]))), int(round(float(controller.goal_pos[1])))
        gr = int(round(controller.goal_radius_px))
        cv2.rectangle(vis, (gx - gr, gy - gr), (gx + gr, gy + gr), (0, 255, 0), 2)
        cv2.putText(vis, "GOAL BOX", (gx + gr + dot_r, gy + dot_r), cv2.FONT_HERSHEY_SIMPLEX, font_s, (0, 255, 0), font_t)

    if controller.start_pos is not None:
        sx, sy = int(round(float(controller.start_pos[0]))), int(round(float(controller.start_pos[1])))
        cv2.rectangle(vis, (sx - dot_r, sy - dot_r), (sx + dot_r, sy + dot_r), (255, 0, 255), 2)
        cv2.putText(vis, "START", (sx + dot_r + 3, sy - dot_r), cv2.FONT_HERSHEY_SIMPLEX, font_s, (255, 0, 255), font_t)

        if controller.front_entry_pos is not None:
            fx = int(round(float(controller.front_entry_pos[0])))
            fy = int(round(float(controller.front_entry_pos[1])))
            cv2.circle(vis, (fx, fy), max(2, dot_r - 1), (255, 0, 255), -1)

        if controller.checkpoints:
            if controller.current_cp_idx < len(controller.checkpoints):
                origin = controller.segment_origin if controller.segment_origin is not None else controller.start_pos
                unvisited_arr = np.array(
                    [origin] + controller.checkpoints[controller.current_cp_idx:], dtype=np.int32
                ).reshape(-1, 1, 2)
                if len(unvisited_arr) > 1:
                    cv2.polylines(vis, [unvisited_arr], False, (255, 255, 0), 2, cv2.LINE_AA)

            car_r_vis = float(car_info[5]) if car_info is not None else (2.5 * tape_half_w if tape_half_w else 10.0)
            arr_r_vis = max(0.5 * tape_half_w if tape_half_w else 0.0, 0.5 * car_r_vis)

            n_cps = len(controller.checkpoints)
            for idx, cp in enumerate(controller.checkpoints):
                px, py = int(round(float(cp[0]))), int(round(float(cp[1])))
                is_visited = idx < len(controller.visited_cps) and controller.visited_cps[idx]
                is_goal = idx == n_cps - 1
                if is_visited:
                    cv2.circle(vis, (px, py), dot_r, (0, 220, 0), -1)
                elif idx == controller.current_cp_idx:
                    r_vis = int(round(max(arr_r_vis, controller.goal_radius_px * 0.50) if is_goal else arr_r_vis))
                    cv2.circle(vis, (px, py), r_vis, (0, 165, 255), 1, cv2.LINE_AA)
                    cv2.circle(vis, (px, py), dot_r, (0, 165, 255), -1)
                else:
                    cv2.circle(vis, (px, py), dot_r, (255, 220, 0), -1)

                label = "GOAL" if is_goal else f"C{idx}"
                label_color = (120, 255, 120) if is_visited else (255, 255, 255)
                cv2.putText(vis, label, (px + dot_r + 2, py - dot_r), cv2.FONT_HERSHEY_SIMPLEX, font_s * 0.9, label_color, 1)

    if car_info is not None:
        ground_center, marker_center, heading_rad, marker_id, pts, car_radius_px = car_info
        gx, gy = int(round(float(ground_center[0]))), int(round(float(ground_center[1])))
        mx, my = int(round(float(marker_center[0]))), int(round(float(marker_center[1])))

        cv2.polylines(vis, [pts.astype(np.int32)], True, (255, 200, 0), 1)
        cv2.line(vis, (mx, my), (gx, gy), (255, 0, 255), 2, cv2.LINE_AA)

        footprint_color = (0, 255, 0) if controller.on_line else (0, 120, 255)
        cv2.circle(vis, (gx, gy), int(round(car_radius_px)), footprint_color, 2, cv2.LINE_AA)
        cv2.circle(vis, (gx, gy), max(2, dot_r - 1), (0, 255, 255), -1)

        arrow_len = int(round(1.9 * car_radius_px))
        ax = int(round(float(ground_center[0]) + arrow_len * math.cos(heading_rad)))
        ay = int(round(float(ground_center[1]) + arrow_len * math.sin(heading_rad)))
        cv2.arrowedLine(vis, (gx, gy), (ax, ay), (0, 255, 255), 2, tipLength=0.25)

        if aim_pt is not None:
            tx, ty = int(round(float(aim_pt[0]))), int(round(float(aim_pt[1])))
            cv2.line(vis, (gx, gy), (tx, ty), (0, 165, 255), 2, cv2.LINE_AA)
            cv2.circle(vis, (tx, ty), max(2, dot_r - 1), (0, 165, 255), -1)

        line_tag = "ON_LINE" if controller.on_line else "TRIM"
        hud1 = (
            f"ID:{marker_id} Yaw:{math.degrees(heading_rad):.1f} deg | "
            f"Err:{math.degrees(heading_err):.1f} deg | LineDist:{off_line_dist:.1f} px ({line_tag})"
        )
        cv2.putText(vis, hud1, (x_hud, y_hud1), cv2.FONT_HERSHEY_SIMPLEX, font_s, (0, 255, 255), font_t)
    else:
        cv2.putText(vis, "Car ArUco: NOT DETECTED", (x_hud, y_hud1), cv2.FONT_HERSHEY_SIMPLEX, font_s, (0, 0, 255), font_t)

    state_color = (0, 255, 0) if controller.state in ("MOVE_FORWARD", "FINISHED") else (0, 165, 255)
    cp_total = len(controller.checkpoints)
    visited_count = sum(1 for v in controller.visited_cps if v)
    hw_str = f"{tape_half_w:.1f}" if tape_half_w is not None else "--"
    hud2 = (
        f"State:{controller.state} CP:{visited_count}/{cp_total} "
        f"Cam:{controller.cam_status}({controller.cam_shift_px:.1f}) "
        f"TapeW:{hw_str} H:{marker_height_m * 100.0:.1f}cm L:{speeds[0]:.2f} R:{speeds[1]:.2f}"
    )
    cv2.putText(vis, hud2, (x_hud, y_hud2), cv2.FONT_HERSHEY_SIMPLEX, font_s, state_color, font_t)

    return vis


def main():
    state = SharedState()
    t = threading.Thread(target=server_thread, args=(state,), daemon=True)
    t.start()

    vision_state = {
        "locked_dict": None,
        "arena_normal": None,
        "last_pose_t": None,
        "camera_moving": False,
    }
    last_frame_id = -1
    controller = MovementController()
    marker_height_m = MARKER_HEIGHT_M
    yaw_offset_deg = MARKER_YAW_OFFSET_DEG

    win_name = "Webots Vision Debug (Live Detection + Camera Homography Tracking)"
    cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
    window_sized = False

    print(
        "[Vision] Waiting for Webots frames... "
        "SPACE: pause/resume, '[' / ']': marker height (m), ',' / '.': yaw offset, 'r': reset, 'q': quit."
    )
    while True:
        frame = None
        with state.lock:
            if state.latest_frame is not None and state.frame_id != last_frame_id:
                frame = state.latest_frame.copy()
                last_frame_id = state.frame_id

        if frame is not None:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            car_info = detect_car_from_aruco(frame, gray, vision_state, marker_height_m, yaw_offset_deg)

            # Always detect the black line live on the current camera frame (never cache stale masks)
            maze_mask, centerline_xy, dist_map, tape_half_w, arena_mask = detect_black_line(
                frame, gray, car_info
            )

            speeds, aim_pt, closest_line_pt, heading_err, off_line_dist = controller.step(
                gray,
                car_info,
                maze_mask,
                centerline_xy,
                tape_half_w=tape_half_w,
                arena_mask=arena_mask,
                vision_state=vision_state,
                dist_map=dist_map,
            )
            with state.lock:
                state.target_speeds = speeds

            vis = draw_debug_overlay(
                frame,
                car_info,
                maze_mask,
                centerline_xy,
                tape_half_w,
                controller,
                speeds,
                aim_pt,
                closest_line_pt,
                heading_err,
                off_line_dist,
                marker_height_m,
                yaw_offset_deg,
            )

            if not window_sized:
                h, w = vis.shape[:2]
                if w > DISPLAY_MAX_WIDTH:
                    scale = DISPLAY_MAX_WIDTH / w
                    cv2.resizeWindow(win_name, DISPLAY_MAX_WIDTH, int(h * scale))
                else:
                    cv2.resizeWindow(win_name, w, h)
                window_sized = True

            cv2.imshow(win_name, vis)
        else:
            time.sleep(0.002)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            with state.lock:
                state.target_speeds = (0.0, 0.0)
            break
        elif key == ord(" "):
            controller.paused = not controller.paused
        elif key == ord("["):
            marker_height_m = max(0.0, marker_height_m - 0.005)
            controller.reset()
            print(f"[Calib] MARKER_HEIGHT_M = {marker_height_m:.3f} m")
        elif key == ord("]"):
            marker_height_m = min(0.30, marker_height_m + 0.005)
            controller.reset()
            print(f"[Calib] MARKER_HEIGHT_M = {marker_height_m:.3f} m")
        elif key == ord(","):
            yaw_offset_deg = (yaw_offset_deg - 2.0 + 180.0) % 360.0 - 180.0
            controller.reset()
            print(f"[Calib] MARKER_YAW_OFFSET_DEG = {yaw_offset_deg:.1f}")
        elif key == ord("."):
            yaw_offset_deg = (yaw_offset_deg + 2.0 + 180.0) % 360.0 - 180.0
            controller.reset()
            print(f"[Calib] MARKER_YAW_OFFSET_DEG = {yaw_offset_deg:.1f}")
        elif key == ord("r"):
            vision_state["arena_normal"] = None
            vision_state["last_pose_t"] = None
            vision_state["camera_moving"] = False
            controller.reset()
            print("[Move] Reset start point, goal box, arena normal, and maze path.")

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
