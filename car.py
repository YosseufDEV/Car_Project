import heapq
import json
import math
import socket
import struct
import threading
import time
import cv2
import numpy as np

HOST = "127.0.0.1"
PORT = 5005

# --- Display & Calibration ---
DISPLAY_MAX_WIDTH = 900

# Car geometry from Webots: Cylinder radius = 0.045 m (diameter 0.09 m), wheel radius = 0.025 m
CAR_RADIUS_M = 0.045
MARKER_SIZE_M = None

# Physical car width & roof-to-ground parallax ratios relative to roof ArUco marker side length:
CAR_RADIUS_TO_MARKER_RATIO = 0.72
MARKER_HEIGHT_TO_SIDE_RATIO = 1.52
MARKER_PARALLAX_X_RATIO = -0.14
USE_YELLOW_WHEEL_REFINEMENT = True

# Rotate the detected marker "up" vector if camera perspective skew offsets it from the car's nose
MARKER_YAW_OFFSET_DEG = 0.0
MIN_MARKER_SIDE_PX = 10.0        # Reject tiny false-positive ArUco detections on floor/line edges
TELEPORT_RESET_DIST_PX = 75.0    # Auto-reset START, GOAL & waypoints if car teleports/resets

# --- Line, Maze & Goal-Box Detection ---
ARENA_WALL_MARGIN_PX = 6
LINE_CLOSE_KERNEL_PX = 75
LINE_GAP_BRIDGE_PX = 7           # Bridges camera grain without bleeding onto white floor
MIN_LINE_AREA_PX = 150
MAX_LINE_SATURATION = 85
CENTERLINE_THICKNESS_PX = 2
ADAPTIVE_OR_OTSU = "otsu"
GOAL_BOX_MIN_RATIO = 1.85        # Thick-core threshold (> 1.414x 4-way cross) to isolate the big black box

# --- Discontinuous-Line Healing (Enforces Continuous Maze Path Invariant) ---
MAX_COLLINEAR_GAP_PX = 34.0      # Max gap to bridge between facing collinear tape tips (px)
MAX_COMPONENT_GAP_PX = 26.0      # Max gap to bridge between facing tips of disconnected components (px)
MAX_FALLBACK_JUMP_PX = 65.0      # Emergency component bridge radius if a wider break still splits the path (px)

# --- On-Tape Corner-Apex Waypoint Segmentation ---
CURVATURE_EPSILON_PX = 5.5       # Initial Ramer-Douglas-Peucker tolerance along solved maze centerline
MIN_TURN_ANGLE_DEG = 28.0        # Merge any bend shallower than this so straight corridors have 0 extra points
CORNER_MERGE_DIST_PX = 34.0      # Collapse chamfered double-vertices (e.g. C3/C4) into 1 sharp corner

# --- Center-A -> Center-B Movement & Low-Speed Precision Turning ---
CRUISE_SPEED = 2.6               # Forward cruise wheel speed along A -> B (rad/s)
CREEP_SPEED = 0.75               # Slow approach wheel speed entering center B (rad/s)
CORNER_SLOWDOWN_DIST_PX = 36.0   # Distance before center B to start decelerating (px)

CORNER_ARRIVAL_RADIUS_PX = 10.0  # Distance from center B to stop and switch to next segment (px)
CORNER_PLANE_MAX_OFF_PX = 24.0   # Max lateral offset allowed for perpendicular-plane arrival trigger (px)
DOWNSTREAM_SKIP_RADIUS_PX = 13.0 # Skip ahead if already within this radius of a downstream center (px)
CORNER_STOP_HOLD_S = 0.18        # Full-stop settle time at center B before pivoting (s)
POST_PIVOT_SETTLE_S = 0.12       # Brief settle after pivoting to let inertia die out before moving (s)

MAX_LATERAL_TRIM_DEG = 12.0      # Max heading trim from A -> B direction to pull lateral error to 0 (deg)
LATERAL_TRIM_HORIZON_PX = 55.0   # Longitudinal distance over which lateral offset is smoothly closed (px)
KP_HEADING = 1.10                # Gentle forward heading gain so steering never jerks (rad/s per rad)
MAX_STEER_DIFF = 0.40            # Hard cap on forward differential wheel speed (rad/s)
ON_LINE_THRESHOLD_PX = 8.0       # HUD indicator threshold for centered-on-line status (px)
TURN_SIGN = 1.0                  # Flip to -1.0 if yellow arrow rotates AWAY from the orange target line

# Slow, low-error in-place pivot parameters (FACE_CENTER phase)
FACE_CENTER_TOL_DEG = 3.0        # Exit FACE_CENTER once aligned within +-3.0 deg of A -> B direction
REORIENT_TRIGGER_DEG = 22.0      # Stop & realign if heading ever drifts >22 deg off A -> B direction
FINE_PIVOT_ZONE_DEG = 18.0       # Below this angle, taper down to ultra-slow final alignment speed
PIVOT_MAX_SPEED = 1.10           # Max pivot wheel speed (~35 deg/s yaw rate -> minimal error) (rad/s)
PIVOT_FINE_MAX_SPEED = 0.65      # Pivot wheel speed at start of fine zone (~20 deg/s) (rad/s)
PIVOT_MIN_SPEED = 0.35           # Final crawl pivot wheel speed (~11 deg/s) into +-3 deg window (rad/s)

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
    dict_id = getattr(cv2.aruco, dict_name)
    dictionary = cv2.aruco.getPredefinedDictionary(dict_id)
    if hasattr(cv2.aruco, "ArucoDetector"):
        params = cv2.aruco.DetectorParameters()
        params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        detector = cv2.aruco.ArucoDetector(dictionary, params)
        return lambda gray: detector.detectMarkers(gray)
    else:
        params = cv2.aruco.DetectorParameters_create()
        params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        return lambda gray: cv2.aruco.detectMarkers(gray, dictionary, parameters=params)


def refine_ground_center_with_wheels(
    frame: np.ndarray,
    est_ground: np.ndarray,
    car_radius_px: float,
) -> np.ndarray:
    """
    Refines the ground-plane axle center using the visible yellow wheels near `est_ground`,
    clamped tightly within 10 px of the parallax estimate so it never jumps.
    """
    h, w = frame.shape[:2]
    r = int(math.ceil(car_radius_px * 1.45))
    cx, cy = int(round(float(est_ground[0]))), int(round(float(est_ground[1])))
    x0, x1 = max(0, cx - r), min(w, cx + r + 1)
    y0, y1 = max(0, cy - r), min(h, cy + r + 1)
    if x1 <= x0 or y1 <= y0:
        return est_ground

    roi_hsv = cv2.cvtColor(frame[y0:y1, x0:x1], cv2.COLOR_BGR2HSV)
    yellow_mask = cv2.inRange(roi_hsv, (16, 110, 110), (38, 255, 255))
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(yellow_mask, connectivity=8)

    wheel_pts = []
    for lbl in range(1, num_labels):
        area = stats[lbl, cv2.CC_STAT_AREA]
        if 15 <= area <= 1200:
            wx = x0 + float(centroids[lbl][0])
            wy = y0 + float(centroids[lbl][1])
            wheel_pts.append(np.array([wx, wy], dtype=np.float32))

    if len(wheel_pts) >= 2:
        wheel_pts.sort(key=lambda p: float(np.linalg.norm(p - est_ground)))
        mid = 0.5 * (wheel_pts[0] + wheel_pts[1])
        if float(np.linalg.norm(mid - est_ground)) <= 10.0:
            return mid
    return est_ground


def detect_car_from_aruco(
    frame: np.ndarray,
    gray: np.ndarray,
    locked_dict: list,
    height_ratio: float,
    yaw_offset_deg: float,
):
    """
    Detects the roof ArUco marker and projects it down onto the ground plane (`ground_center`)
    using the camera's oblique perspective parallax + yellow wheel-axle refinement.
    """
    candidates = [locked_dict[0]] if locked_dict[0] else ARUCO_DICT_NAMES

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
            if side_px < MIN_MARKER_SIDE_PX:
                continue

            if locked_dict[0] is None:
                locked_dict[0] = name
                print(f"[Vision] Locked ArUco dictionary: {name}")

            criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
            pts = cv2.cornerSubPix(gray, pts.reshape(-1, 1, 2), (5, 5), (-1, -1), criteria).reshape(4, 2)

            marker_center = pts.mean(axis=0)
            top_mid = 0.5 * (pts[0] + pts[1])
            bot_mid = 0.5 * (pts[2] + pts[3])
            fwd = top_mid - bot_mid

            heading_rad = math.atan2(fwd[1], fwd[0]) + math.radians(yaw_offset_deg)
            heading_rad = (heading_rad + math.pi) % (2.0 * math.pi) - math.pi

            if MARKER_SIZE_M is not None and MARKER_SIZE_M > 0:
                px_per_m = side_px / MARKER_SIZE_M
                car_radius_px = float(CAR_RADIUS_M * px_per_m)
            else:
                car_radius_px = float(side_px * CAR_RADIUS_TO_MARKER_RATIO)
            car_radius_px = max(car_radius_px, 10.0)

            parallax_dx = float(side_px * MARKER_PARALLAX_X_RATIO)
            parallax_dy = float(side_px * height_ratio)
            est_ground = np.array(
                [float(marker_center[0]) + parallax_dx, float(marker_center[1]) + parallax_dy],
                dtype=np.float32,
            )
            ground_center = (
                refine_ground_center_with_wheels(frame, est_ground, car_radius_px)
                if USE_YELLOW_WHEEL_REFINEMENT
                else est_ground
            )

            marker_id = int(np.asarray(ids).reshape(-1)[best_i])
            return ground_center, marker_center, heading_rad, marker_id, pts, car_radius_px

    return None


def get_arena_interior_mask(blurred: np.ndarray) -> np.ndarray:
    _, white_mask = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    close_k = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (LINE_CLOSE_KERNEL_PX, LINE_CLOSE_KERNEL_PX)
    )
    solid_white = cv2.morphologyEx(white_mask, cv2.MORPH_CLOSE, close_k)

    contours, _ = cv2.findContours(solid_white, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    arena_mask = np.zeros_like(blurred)
    if contours:
        largest = max(contours, key=cv2.contourArea)
        cv2.drawContours(arena_mask, [largest], -1, 255, thickness=cv2.FILLED)

    if ARENA_WALL_MARGIN_PX > 0:
        erode_k = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (2 * ARENA_WALL_MARGIN_PX + 1, 2 * ARENA_WALL_MARGIN_PX + 1)
        )
        arena_mask = cv2.erode(arena_mask, erode_k, borderType=cv2.BORDER_REPLICATE)

    return arena_mask


def extract_skeleton(binary_mask: np.ndarray) -> np.ndarray:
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


def bridge_broken_tape_gaps(maze_mask: np.ndarray, skel: np.ndarray) -> np.ndarray:
    """
    Enforces the rule that maze paths are never discontinuous:
      - Finds all 1-neighbor skeleton endpoints and computes each tip's outward tangent.
      - Connects facing collinear tips (up to MAX_COLLINEAR_GAP_PX) and facing corner tips
        from separate connected components (up to MAX_COMPONENT_GAP_PX) with a tape-width
        segment, without ever merging parallel corridors.
    """
    h, w = maze_mask.shape
    skel_bin = (skel > 0).astype(np.uint8)
    if int(skel_bin.sum()) < 10:
        return maze_mask

    # Count 8-neighbors for every skeleton pixel
    kernel = np.array([[1, 1, 1], [1, 0, 1], [1, 1, 1]], dtype=np.uint8)
    nbr_count = cv2.filter2D(skel_bin, cv2.CV_8U, kernel, borderType=cv2.BORDER_CONSTANT)
    ey, ex = np.where((skel_bin > 0) & (nbr_count == 1))
    if len(ex) < 2:
        return maze_mask

    dist_map = cv2.distanceTransform(maze_mask, cv2.DIST_L2, 5)
    skel_vals = dist_map[skel_bin > 0]
    skel_vals = skel_vals[skel_vals > 0]
    tape_half_w = float(np.median(skel_vals)) if len(skel_vals) > 0 else 5.0
    bridge_thickness = max(3, int(round(2.0 * tape_half_w)))

    _, comp_labels = cv2.connectedComponents(maze_mask, connectivity=8)

    tips = []
    for x0, y0 in zip(ex, ey):
        # Trace up to 7 pixels inward along the skeleton to estimate outward tip tangent
        visited = {(int(x0), int(y0))}
        cur = (int(x0), int(y0))
        for _ in range(7):
            cx, cy = cur
            nxt = None
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    if dx == 0 and dy == 0:
                        continue
                    nx, ny = cx + dx, cy + dy
                    if 0 <= nx < w and 0 <= ny < h and skel_bin[ny, nx] > 0 and (nx, ny) not in visited:
                        nxt = (nx, ny)
                        break
                if nxt is not None:
                    break
            if nxt is None:
                break
            visited.add(nxt)
            cur = nxt

        dx_out = float(x0 - cur[0])
        dy_out = float(y0 - cur[1])
        norm = math.hypot(dx_out, dy_out)
        if norm < 1.5:
            continue
        t_hat = np.array([dx_out / norm, dy_out / norm], dtype=np.float32)
        pt = np.array([float(x0), float(y0)], dtype=np.float32)
        c_id = int(comp_labels[int(y0), int(x0)])
        tips.append((pt, t_hat, c_id))

    if len(tips) < 2:
        return maze_mask

    healed = maze_mask.copy()
    bridges_drawn = 0
    for i in range(len(tips)):
        p1, t1, c1 = tips[i]
        for j in range(i + 1, len(tips)):
            p2, t2, c2 = tips[j]
            diff = p2 - p1
            dist = float(np.linalg.norm(diff))
            if dist < 2.0:
                continue

            u12 = diff / dist
            align1 = float(np.dot(t1, u12))
            align2 = float(np.dot(t2, -u12))
            anti_parallel = float(np.dot(t1, t2))

            # Midpoint must lie in white space (a true break, not across an existing black line)
            mx = int(round(0.5 * float(p1[0] + p2[0])))
            my = int(round(0.5 * float(p1[1] + p2[1])))
            if not (0 <= mx < w and 0 <= my < h) or maze_mask[my, mx] > 0:
                continue

            is_collinear_break = (
                dist <= MAX_COLLINEAR_GAP_PX
                and align1 >= 0.78
                and align2 >= 0.78
                and anti_parallel <= -0.70
            )
            is_disconnected_corner_break = (
                c1 != c2
                and c1 > 0
                and c2 > 0
                and dist <= MAX_COMPONENT_GAP_PX
                and align1 >= 0.25
                and align2 >= 0.25
            )

            if is_collinear_break or is_disconnected_corner_break:
                cv2.line(
                    healed,
                    (int(round(float(p1[0]))), int(round(float(p1[1])))),
                    (int(round(float(p2[0]))), int(round(float(p2[1])))),
                    255,
                    thickness=bridge_thickness,
                )
                bridges_drawn += 1

    if bridges_drawn > 0:
        close_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        healed = cv2.morphologyEx(healed, cv2.MORPH_CLOSE, close_k)

    return healed


def detect_black_line(frame: np.ndarray, gray: np.ndarray, car_info):
    """
    Thresholds ONLY the black maze tape & goal box strictly inside the white arena board,
    then heals any discontinuous breaks along the tape skeleton.
    """
    blurred = cv2.GaussianBlur(gray, (7, 7), 0)
    arena_mask = get_arena_interior_mask(blurred)

    if ADAPTIVE_OR_OTSU == "adaptive":
        mask = cv2.adaptiveThreshold(
            blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 35, 10
        )
    else:
        arena_vals = blurred[arena_mask > 0]
        if arena_vals.size > 0:
            otsu_t, _ = cv2.threshold(arena_vals, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            mask = (blurred <= otsu_t).astype(np.uint8) * 255
        else:
            _, mask = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    neutral_mask = (hsv[:, :, 1] <= MAX_LINE_SATURATION).astype(np.uint8) * 255
    mask = cv2.bitwise_and(mask, neutral_mask)
    mask = cv2.bitwise_and(mask, arena_mask)

    if car_info is not None:
        ground_center, marker_center, _, _, pts, car_radius_px = car_info
        expanded_pts = marker_center + 1.08 * (pts - marker_center)
        cv2.fillConvexPoly(mask, expanded_pts.astype(np.int32), 0)
        cv2.circle(
            mask,
            (int(round(float(ground_center[0]))), int(round(float(ground_center[1])))),
            max(4, int(round(car_radius_px * 0.50))),
            0,
            -1,
        )

    close_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (LINE_GAP_BRIDGE_PX, LINE_GAP_BRIDGE_PX))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, close_k)

    contours, hierarchy = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if hierarchy is not None:
        for idx_c, h_info in enumerate(hierarchy[0]):
            if h_info[3] != -1 and cv2.contourArea(contours[idx_c]) < 400:
                cv2.drawContours(mask, contours, idx_c, 255, thickness=cv2.FILLED)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    maze_mask = np.zeros_like(mask)
    for lbl in range(1, num_labels):
        if stats[lbl, cv2.CC_STAT_AREA] >= MIN_LINE_AREA_PX:
            maze_mask[labels == lbl] = 255

    skel = extract_skeleton(maze_mask)
    healed_mask = bridge_broken_tape_gaps(maze_mask, skel)
    if not np.array_equal(healed_mask, maze_mask):
        maze_mask = healed_mask
        skel = extract_skeleton(maze_mask)

    ys, xs = np.where(skel > 0)
    centerline_xy = np.column_stack((xs, ys)) if len(xs) > 0 else np.empty((0, 2), dtype=np.int32)

    return maze_mask, centerline_xy


def detect_goal_box(maze_mask: np.ndarray, centerline_xy: np.ndarray, car_info=None):
    """
    Isolates the large solid black destination box while rejecting:
      1. Dark wall/shadow blobs touching the outer camera frame edges.
      2. The robot's own body/wheel shadow near `ground_center`.
      3. Any isolated blob disconnected from the maze tape network.
    """
    if cv2.countNonZero(maze_mask) == 0:
        return None

    h, w = maze_mask.shape
    dist_map = cv2.distanceTransform(maze_mask, cv2.DIST_L2, 5)
    if float(dist_map.max()) <= 0.0:
        return None

    if len(centerline_xy) > 0:
        skel_vals = dist_map[centerline_xy[:, 1], centerline_xy[:, 0]]
        skel_vals = skel_vals[skel_vals > 0]
        tape_half_w = float(np.median(skel_vals)) if len(skel_vals) > 0 else 6.0
    else:
        tape_half_w = 6.0

    box_thresh = tape_half_w * GOAL_BOX_MIN_RATIO
    core_mask = (dist_map >= box_thresh).astype(np.uint8) * 255
    if cv2.countNonZero(core_mask) == 0:
        return None

    _, maze_labels, maze_stats, _ = cv2.connectedComponentsWithStats(maze_mask, connectivity=8)
    car_maze_lbl = -1
    car_ground = None
    car_excl_radius = 50.0
    if car_info is not None:
        car_ground = car_info[0]
        car_excl_radius = max(float(car_info[5]) * 2.6, 50.0)
        cx_i = max(0, min(w - 1, int(round(float(car_ground[0])))))
        cy_i = max(0, min(h - 1, int(round(float(car_ground[1])))))
        patch = maze_labels[max(0, cy_i - 35):min(h, cy_i + 36), max(0, cx_i - 35):min(w, cx_i + 36)]
        nz = patch[patch > 0]
        if nz.size > 0:
            vals, counts = np.unique(nz, return_counts=True)
            car_maze_lbl = int(vals[int(np.argmax(counts))])

    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(core_mask, connectivity=8)
    best_lbl = -1
    best_score = -1.0
    for lbl in range(1, num_labels):
        bx = int(stats[lbl, cv2.CC_STAT_LEFT])
        by = int(stats[lbl, cv2.CC_STAT_TOP])
        bw = int(stats[lbl, cv2.CC_STAT_WIDTH])
        bh = int(stats[lbl, cv2.CC_STAT_HEIGHT])

        if bx <= 3 or by <= 3 or (bx + bw) >= w - 3 or (by + bh) >= h - 3:
            continue

        if car_ground is not None:
            cand_c = np.array([float(centroids[lbl][0]), float(centroids[lbl][1])], dtype=np.float32)
            if float(np.linalg.norm(cand_c - car_ground)) < car_excl_radius:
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
        conn_mult = 1.25 if (car_maze_lbl > 0 and p_lbl == car_maze_lbl) else 1.0
        score = conn_mult * (peak ** 2) * core_area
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


def wrap_angle(rad: float) -> float:
    return (rad + math.pi) % (2.0 * math.pi) - math.pi


def snap_to_line_center(pt_xy: np.ndarray, dist_map: np.ndarray, search_radius: int = 4) -> np.ndarray:
    """Snaps a point onto the medial ridge (distance-transform peak) of the black tape."""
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
    """Verifies that every 1 px step along straight segment a->b stays inside `walkable_mask`."""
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
    """Computes the exact 2D intersection of infinite lines (p1->p2) and (p3->p4)."""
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
) -> tuple[np.ndarray, np.ndarray]:
    """
    Fits a straight line (point `p0`, unit direction `d_hat`) directly to the interior
    red morphological skeleton pixels (`skel_pts`) lying along corridor `a -> b`.
    Trims both ends of the segment by up to 10 px so T-junction / L-corner bulges
    cannot pull the fitted line off the true corridor center.
    """
    ab = b - a
    seg_len = float(np.linalg.norm(ab))
    if seg_len < 1e-3:
        return a.copy(), np.array([1.0, 0.0], dtype=np.float32)

    u = ab / seg_len
    if skel_pts is None or len(skel_pts) < 8:
        return 0.5 * (a + b), u

    margin = min(10.0, 0.22 * seg_len)
    rel = skel_pts - a
    along = rel @ u
    perp = np.abs(rel[:, 0] * (-u[1]) + rel[:, 1] * u[0])

    inlier_mask = (along >= margin) & (along <= (seg_len - margin)) & (perp <= 6.5)
    inliers = skel_pts[inlier_mask]
    if len(inliers) < 8:
        return 0.5 * (a + b), u

    line_params = np.asarray(
        cv2.fitLine(inliers.astype(np.float32), cv2.DIST_L2, 0, 0.01, 0.01)
    ).reshape(-1)
    vx, vy, x0, y0 = float(line_params[0]), float(line_params[1]), float(line_params[2]), float(line_params[3])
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
    centerline_xy: np.ndarray,
) -> list:
    """
    Places every interior corner vertex C_i at the exact geometric intersection of the
    incoming corridor's fitted red skeleton line and the outgoing corridor's fitted red
    skeleton line, eliminating junction-bulge offsets (e.g., C2 -> C3).
    """
    if len(verts) < 2 or centerline_xy is None or len(centerline_xy) == 0:
        return verts

    skel_pts = centerline_xy.astype(np.float32)
    h, w = walkable_mask.shape

    corridor_lines = []
    for i in range(len(verts) - 1):
        p0, d_hat = fit_corridor_centerline(verts[i], verts[i + 1], skel_pts)
        corridor_lines.append((p0, d_hat))

    refined = [v.copy() for v in verts]
    for i in range(1, len(refined) - 1):
        p_in, d_in = corridor_lines[i - 1]
        p_out, d_out = corridor_lines[i]
        apex = intersect_lines_2d(p_in, p_in + 40.0 * d_in, p_out, p_out + 40.0 * d_out)
        if apex is None:
            continue

        if float(np.linalg.norm(apex - refined[i])) > 16.0:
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
    reachable_set: set | None = None,
) -> tuple[int, int] | None:
    """
    Steps ray-by-ray directly OUT OF THE FRONT OF THE CAR along `heading_rad` past the
    roof ArUco marker projection (`s = 4 .. max(car_radius_px * 5.0, 120.0) px`) and returns
    the very first reachable black-tape pixel ahead of the car's nose.
    """
    h, w = walkable_mask.shape
    fwd = np.array([math.cos(heading_rad), math.sin(heading_rad)], dtype=np.float32)
    right = np.array([-math.sin(heading_rad), math.cos(heading_rad)], dtype=np.float32)

    max_s = max(float(car_radius_px) * 5.0, 120.0)
    lat_offsets = np.arange(-16.0, 17.0, 2.0)

    for s in np.arange(4.0, max_s + 1.0, 2.0):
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
    centerline_xy: np.ndarray | None = None,
    epsilon_px: float = CURVATURE_EPSILON_PX,
) -> list:
    """
    Produces sharp corner-apex waypoints guaranteed 100% INSIDE `walkable_mask`,
    with each corner placed at the exact intersection of its incoming and outgoing
    red skeleton centerlines.
    """
    n = len(pixel_path)
    if n == 0:
        return []
    if n == 1:
        return [snap_to_line_center(np.array(pixel_path[0], dtype=np.float32), dist_map)]

    path_arr = np.array(pixel_path, dtype=np.float32)

    smooth_arr = path_arr.copy()
    if n >= 5:
        kernel = np.ones(5, dtype=np.float32) / 5.0
        sx = np.convolve(smooth_arr[:, 0], kernel, mode="same")
        sy = np.convolve(smooth_arr[:, 1], kernel, mode="same")
        sx[0], sy[0] = path_arr[0, 0], path_arr[0, 1]
        sx[-1], sy[-1] = path_arr[-1, 0], path_arr[-1, 1]
        smooth_arr = np.column_stack((sx, sy))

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

    def enforce_on_line(i0: int, i1: int) -> list:
        if i1 - i0 <= 1:
            return [i0]
        p0 = snap_to_line_center(path_arr[i0], dist_map)
        p1 = snap_to_line_center(path_arr[i1], dist_map)
        if segment_stays_on_maze(p0, p1, walkable_mask):
            return [i0]
        mid = (i0 + i1) // 2
        return enforce_on_line(i0, mid) + enforce_on_line(mid, i1)

    valid_indices = []
    for k in range(len(chosen_indices) - 1):
        valid_indices.extend(enforce_on_line(chosen_indices[k], chosen_indices[k + 1]))
    valid_indices.append(n - 1)

    verts = [snap_to_line_center(path_arr[i], dist_map) for i in valid_indices]

    # Pass A: Merge collinear points along the same straight black corridor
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

    # Pass B: Collapse chamfered double-corners (e.g. C3/C4 < CORNER_MERGE_DIST_PX apart)
    # into 1 sharp corner apex WITHOUT snapping back into the rounded inner fillet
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
            if seg_len < CORNER_MERGE_DIST_PX and n_in >= 10.0 and n_out >= 10.0:
                cos_turn = max(-1.0, min(1.0, float(np.dot(v_in / n_in, v_out / n_out))))
                if math.degrees(math.acos(cos_turn)) >= MIN_TURN_ANGLE_DEG:
                    apex = intersect_lines_2d(p0, p1, p2, p3)
                    mid_c = 0.5 * (p1 + p2)
                    if apex is not None and float(np.linalg.norm(apex - mid_c)) <= 22.0:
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

    # Pass C: Place each corner vertex at the exact intersection of incoming and outgoing
    # red skeleton centerlines so corridor segments (like C2 -> C3) sit dead-center on the line
    verts = refine_corners_to_skeleton_intersections(verts, walkable_mask, centerline_xy)

    return verts


def _solve_dijkstra_from_goal(walkable_mask: np.ndarray, dist_map: np.ndarray, goal_pos: np.ndarray):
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

            d_edge = float(dist_map[ny, nx])
            ridge_penalty = 1.0 / ((d_edge + 0.5) ** 2)
            new_cost = cur_cost + step_len * (0.15 + ridge_penalty)
            nxt = (nx, ny)

            if new_cost < cost_to_goal.get(nxt, float("inf")):
                cost_to_goal[nxt] = new_cost
                next_toward_goal[nxt] = curr
                heapq.heappush(pq, (new_cost, nxt))

    return next_toward_goal, goal_seed


def _connect_disconnected_components_for_path(
    walkable_mask: np.ndarray,
    goal_reachable_pts: set,
    front_seed_hint: tuple[int, int],
) -> np.ndarray:
    """
    Emergency continuity guarantee: if a wider break still leaves `front_seed_hint`
    disconnected from `goal_reachable_pts`, iteratively bridges the narrowest gap
    (<= MAX_FALLBACK_JUMP_PX) between disconnected components until connected.
    """
    bridged = walkable_mask.copy()
    if not goal_reachable_pts:
        return bridged

    for _ in range(6):
        num_labels, labels = cv2.connectedComponents(bridged, connectivity=8)
        fx, fy = front_seed_hint
        car_lbl = int(labels[fy, fx])
        if car_lbl == 0:
            break

        # Find all component labels that already reach the goal region
        goal_lbls = set()
        for gx, gy in goal_reachable_pts:
            lbl = int(labels[gy, gx])
            if lbl > 0:
                goal_lbls.add(lbl)

        if car_lbl in goal_lbls:
            break

        # Bridge the closest pixel pair between `car_lbl` and any non-`car_lbl` component
        # (preferring `goal_lbls` first, otherwise any intermediate component)
        ys_car, xs_car = np.where(labels == car_lbl)
        if len(xs_car) == 0:
            break
        pts_car = np.column_stack((xs_car, ys_car)).astype(np.float32)

        target_mask = np.isin(labels, list(goal_lbls)) if goal_lbls else ((labels > 0) & (labels != car_lbl))
        ys_tgt, xs_tgt = np.where(target_mask)
        if len(xs_tgt) == 0:
            break
        pts_tgt = np.column_stack((xs_tgt, ys_tgt)).astype(np.float32)

        # Subsample if huge for instant execution
        if len(pts_car) > 1500:
            pts_car = pts_car[:: len(pts_car) // 1500 + 1]
        if len(pts_tgt) > 1500:
            pts_tgt = pts_tgt[:: len(pts_tgt) // 1500 + 1]

        diff = pts_car[:, None, :] - pts_tgt[None, :, :]
        dist_sq = np.sum(diff * diff, axis=2)
        min_idx = int(np.argmin(dist_sq))
        i_car, i_tgt = divmod(min_idx, pts_tgt.shape[0])
        min_dist = math.sqrt(float(dist_sq[i_car, i_tgt]))

        if min_dist > MAX_FALLBACK_JUMP_PX:
            break

        p_a = (int(round(float(pts_car[i_car, 0]))), int(round(float(pts_car[i_car, 1]))))
        p_b = (int(round(float(pts_tgt[i_tgt, 0]))), int(round(float(pts_tgt[i_tgt, 1]))))
        cv2.line(bridged, p_a, p_b, 255, thickness=9)
        print(f"[Vision] Bridged {min_dist:.1f} px path break between {p_a} and {p_b}.")

    return bridged


def build_maze_path_to_goal(
    maze_mask: np.ndarray,
    centerline_xy: np.ndarray,
    start_ground_pos: np.ndarray,
    start_heading_rad: float,
    goal_pos: np.ndarray,
    car_radius_px: float,
    epsilon_px: float = CURVATURE_EPSILON_PX,
) -> tuple[list, np.ndarray | None]:
    """
    Solves the maze strictly along the black tape starting IN FRONT OF THE CAR facing its
    orientation (`start_heading_rad`), guaranteeing a continuous path to `goal_pos`.
    """
    if cv2.countNonZero(maze_mask) == 0:
        return [], None

    dist_map = cv2.distanceTransform(maze_mask, cv2.DIST_L2, 5)
    base_walkable = maze_mask.copy()

    fwd_blocked_mask = base_walkable.copy()
    h, w = fwd_blocked_mask.shape
    fwd = np.array([math.cos(start_heading_rad), math.sin(start_heading_rad)], dtype=np.float32)
    sx_i, sy_i = int(round(float(start_ground_pos[0]))), int(round(float(start_ground_pos[1])))
    block_r = int(round(max(car_radius_px * 1.25, 22.0)))
    x0, x1 = max(0, sx_i - block_r), min(w, sx_i + block_r + 1)
    y0, y1 = max(0, sy_i - block_r), min(h, sy_i + block_r + 1)
    for py in range(y0, y1):
        for px in range(x0, x1):
            dx = float(px) - float(start_ground_pos[0])
            dy = float(py) - float(start_ground_pos[1])
            dist_sq = dx * dx + dy * dy
            if dist_sq <= float(block_r * block_r):
                proj = dx * float(fwd[0]) + dy * float(fwd[1])
                if proj < -2.0:
                    fwd_blocked_mask[py, px] = 0

    next_toward_goal, _ = _solve_dijkstra_from_goal(fwd_blocked_mask, dist_map, goal_pos)
    active_walkable = fwd_blocked_mask
    front_seed = find_front_line_seed(
        active_walkable,
        dist_map,
        start_ground_pos,
        start_heading_rad,
        car_radius_px,
        reachable_set=set(next_toward_goal.keys()),
    )

    if front_seed is None:
        next_toward_goal, _ = _solve_dijkstra_from_goal(base_walkable, dist_map, goal_pos)
        active_walkable = base_walkable
        front_seed = find_front_line_seed(
            active_walkable,
            dist_map,
            start_ground_pos,
            start_heading_rad,
            car_radius_px,
            reachable_set=set(next_toward_goal.keys()),
        )

    # Guaranteed continuity: if a wider break still disconnected the car's line from GOAL BOX,
    # bridge the narrowest gap between disconnected components and re-solve Dijkstra
    if front_seed is None:
        any_front_seed = find_front_line_seed(
            base_walkable,
            dist_map,
            start_ground_pos,
            start_heading_rad,
            car_radius_px,
            reachable_set=None,
        )
        if any_front_seed is not None and next_toward_goal:
            bridged_walkable = _connect_disconnected_components_for_path(
                base_walkable, set(next_toward_goal.keys()), any_front_seed
            )
            bridged_dist = cv2.distanceTransform(bridged_walkable, cv2.DIST_L2, 5)
            next_toward_goal, _ = _solve_dijkstra_from_goal(bridged_walkable, bridged_dist, goal_pos)
            active_walkable = bridged_walkable
            dist_map = bridged_dist
            front_seed = find_front_line_seed(
                active_walkable,
                dist_map,
                start_ground_pos,
                start_heading_rad,
                car_radius_px,
                reachable_set=set(next_toward_goal.keys()),
            )

    if front_seed is None:
        return [], None

    front_entry_pt = snap_to_line_center(
        np.array([float(front_seed[0]), float(front_seed[1])], dtype=np.float32),
        dist_map,
    )

    pixel_path = []
    cur = front_seed
    while cur is not None:
        pixel_path.append([float(cur[0]), float(cur[1])])
        cur = next_toward_goal[cur]

    if len(pixel_path) < 2:
        return [goal_pos.astype(np.float32)], front_entry_pt

    corners = simplify_path_on_line(
        pixel_path, active_walkable, dist_map, centerline_xy=centerline_xy, epsilon_px=epsilon_px
    )
    corners[-1] = goal_pos.astype(np.float32)

    if len(corners) >= 2:
        v_entry = corners[0] - start_ground_pos
        v_corr = corners[1] - corners[0]
        n_e = float(np.linalg.norm(v_entry))
        n_c = float(np.linalg.norm(v_corr))
        if n_e > 1e-3 and n_c > 1e-3:
            cos_e = max(-1.0, min(1.0, float(np.dot(v_entry / n_e, v_corr / n_c))))
            if math.degrees(math.acos(cos_e)) < 18.0 and segment_stays_on_maze(corners[0], corners[1], active_walkable):
                corners.pop(0)

    return corners, front_entry_pt


def closest_point_on_segment(pt: np.ndarray, a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, float]:
    """Returns the closest point on line segment a->b and the Euclidean distance to it."""
    ab = b - a
    ab_len_sq = float(np.dot(ab, ab))
    if ab_len_sq < 1e-6:
        return a.copy(), float(np.linalg.norm(pt - a))
    t = max(0.0, min(1.0, float(np.dot(pt - a, ab)) / ab_len_sq))
    proj = a + t * ab
    return proj, float(np.linalg.norm(pt - proj))


# ==============================================================================
# CENTER-A -> CENTER-B MOVEMENT CONTROLLER (v1 Checkpoint):
#   1. STOP        -> Full stop at center B before retiring it.
#   2. FACE_CENTER -> Slow, low-error pivot in place until facing the exact
#                     direction from center A to center B (+-3.0 deg).
#   3. SETTLE      -> Brief pause so wheel inertia stops completely.
#   4. MOVE_FORWARD-> Move strictly forward in the direction from center A
#                     to center B with gentle lateral line-centering trim.
# ==============================================================================
class MovementController:
    def __init__(self):
        self.state = "WAITING"
        self.paused = False
        self.start_pos = None
        self.front_entry_pos = None
        self.goal_pos = None
        self.goal_radius_px = 18.0
        self.stable_detect_count = 0
        self.last_seen_center = None

        self.checkpoints = []
        self.visited_cps = []
        self.current_cp_idx = 0
        self.segment_origin = None
        self.phase_timer_t = 0.0
        self.on_line = True

    def reset(self):
        self.start_pos = None
        self.front_entry_pos = None
        self.goal_pos = None
        self.goal_radius_px = 18.0
        self.stable_detect_count = 0
        self.last_seen_center = None
        self.checkpoints = []
        self.visited_cps = []
        self.current_cp_idx = 0
        self.segment_origin = None
        self.phase_timer_t = 0.0
        self.state = "WAITING"
        self.on_line = True

    def _retire_up_to(self, idx: int):
        """Marks checkpoint `idx` and all earlier checkpoints as visited so the car never looks back."""
        n = len(self.checkpoints)
        if n == 0:
            return
        clamped = min(idx, n - 1)
        for i in range(self.current_cp_idx, clamped + 1):
            self.visited_cps[i] = True
        self.segment_origin = self.checkpoints[clamped].copy()
        self.current_cp_idx = max(self.current_cp_idx, clamped + 1)

    def _skip_already_passed_centers(self, ground_center: np.ndarray):
        """Retires any center the robot has already passed so it never turns back."""
        n_cps = len(self.checkpoints)
        if self.current_cp_idx >= n_cps:
            return

        best_j = -1
        best_d = DOWNSTREAM_SKIP_RADIUS_PX
        for j in range(self.current_cp_idx + 1, min(n_cps, self.current_cp_idx + 4)):
            d = float(np.linalg.norm(self.checkpoints[j] - ground_center))
            if d <= best_d:
                best_d = d
                best_j = j
        if best_j != -1:
            print(f"[Move] Reached downstream center C{best_j} — retiring earlier centers.")
            self._retire_up_to(best_j - 1)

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

            if along_out > 4.0 and d_next_seg <= min(d_curr_seg + 2.0, 22.0):
                print(f"[Move] Already past C{self.current_cp_idx} — advancing to C{self.current_cp_idx + 1}.")
                self._retire_up_to(self.current_cp_idx)
            else:
                break

    @staticmethod
    def _slow_pivot_speed(heading_err_rad: float) -> float:
        """Low-speed precision pivot to eliminate angular overshoot and wheel slip."""
        err_deg = abs(math.degrees(heading_err_rad))
        if err_deg >= FINE_PIVOT_ZONE_DEG:
            t = min(1.0, (err_deg - FINE_PIVOT_ZONE_DEG) / max(90.0 - FINE_PIVOT_ZONE_DEG, 1.0))
            mag = PIVOT_FINE_MAX_SPEED + (PIVOT_MAX_SPEED - PIVOT_FINE_MAX_SPEED) * t
        else:
            span = max(FINE_PIVOT_ZONE_DEG - FACE_CENTER_TOL_DEG, 1e-3)
            t = max(0.0, (err_deg - FACE_CENTER_TOL_DEG) / span)
            mag = PIVOT_MIN_SPEED + (PIVOT_FINE_MAX_SPEED - PIVOT_MIN_SPEED) * (t ** 1.2)
        return math.copysign(mag, TURN_SIGN * heading_err_rad)

    def step(self, car_info, maze_mask: np.ndarray, centerline_xy: np.ndarray):
        if self.paused:
            self.state = "PAUSED"
            return (0.0, 0.0), None, None, 0.0, 0.0

        if car_info is None:
            self.state = "NO_CAR"
            self.stable_detect_count = 0
            return (0.0, 0.0), None, None, 0.0, 0.0

        ground_center, _, heading_rad, _, _, car_radius_px = car_info

        # Auto-reset if Webots teleports/resets the car
        if (
            self.last_seen_center is not None
            and float(np.linalg.norm(ground_center - self.last_seen_center)) > TELEPORT_RESET_DIST_PX
        ):
            print("[Move] Car teleport/reset detected — resetting path.")
            self.reset()
        self.last_seen_center = ground_center.copy()

        # Lock ground START after 3 stable frames
        if self.start_pos is None:
            self.stable_detect_count += 1
            if self.stable_detect_count < 3:
                self.state = "LOCKING_START"
                return (0.0, 0.0), None, None, 0.0, 0.0
            self.start_pos = ground_center.copy()
            print(f"[Move] START locked at ({self.start_pos[0]:.1f}, {self.start_pos[1]:.1f})")

        # Detect GOAL black box
        if self.goal_pos is None and cv2.countNonZero(maze_mask) > 0:
            goal_det = detect_goal_box(maze_mask, centerline_xy, car_info)
            if goal_det is not None:
                self.goal_pos, self.goal_radius_px = goal_det
                print(
                    f"[Move] GOAL detected at ({self.goal_pos[0]:.1f}, {self.goal_pos[1]:.1f}) "
                    f"(r={self.goal_radius_px:.1f} px)"
                )

        if self.goal_pos is None:
            self.state = "NO_GOAL_BOX"
            return (0.0, 0.0), None, None, 0.0, 0.0

        # Build on-tape corner path once
        if not self.checkpoints and cv2.countNonZero(maze_mask) > 0:
            self.checkpoints, self.front_entry_pos = build_maze_path_to_goal(
                maze_mask,
                centerline_xy,
                self.start_pos,
                heading_rad,
                self.goal_pos,
                car_radius_px,
                CURVATURE_EPSILON_PX,
            )
            self.visited_cps = [False] * len(self.checkpoints)
            self.current_cp_idx = 0
            self.segment_origin = self.start_pos.copy()
            self.state = "FACE_CENTER"
            if self.checkpoints:
                print(f"[Move] Path solved with {len(self.checkpoints)} centers.")

        n_cps = len(self.checkpoints)
        if n_cps == 0:
            self.state = "NO_PATH"
            return (0.0, 0.0), None, None, 0.0, 0.0

        if self.current_cp_idx >= n_cps:
            self.state = "FINISHED"
            return (0.0, 0.0), None, None, 0.0, 0.0

        if self.state != "STOP":
            self._skip_already_passed_centers(ground_center)
            if self.current_cp_idx >= n_cps:
                self.state = "FINISHED"
                return (0.0, 0.0), None, None, 0.0, 0.0

        # Active segment: Center A (`center_a`) -> Center B (`center_b`)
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

        # Project car onto segment A -> B
        closest_line_pt, off_line_dist = closest_point_on_segment(ground_center, center_a, center_b)
        dist_map = cv2.distanceTransform(maze_mask, cv2.DIST_L2, 5)
        snapped_pt = snap_to_line_center(closest_line_pt, dist_map, search_radius=3)
        if float(np.linalg.norm(snapped_pt - closest_line_pt)) <= 3.5:
            closest_line_pt = snapped_pt
            off_line_dist = float(np.linalg.norm(ground_center - closest_line_pt))

        self.on_line = off_line_dist <= ON_LINE_THRESHOLD_PX
        is_final_goal = self.current_cp_idx == n_cps - 1
        dist_to_b = float(np.linalg.norm(center_b - ground_center))
        rem_along_ab = float(np.dot(center_b - ground_center, dir_ab))

        # ==================================================================
        # 1. STOP: Hold full stop at center B, retire B, and switch to
        #          FACE_CENTER for the next segment.
        # ==================================================================
        if self.state == "STOP":
            if (time.monotonic() - self.phase_timer_t) >= CORNER_STOP_HOLD_S:
                self._retire_up_to(self.current_cp_idx)
                if self.current_cp_idx >= n_cps:
                    self.state = "FINISHED"
                    return (0.0, 0.0), None, None, 0.0, off_line_dist
                self.state = "FACE_CENTER"
            else:
                return (0.0, 0.0), center_b, closest_line_pt, 0.0, off_line_dist

        # ==================================================================
        # 2. FACE_CENTER: Pivot slowly in place until facing the exact
        #                 direction from center A to center B (+-3.0 deg).
        # ==================================================================
        if self.state == "FACE_CENTER":
            heading_err = wrap_angle(corridor_angle_ab - heading_rad)
            if abs(math.degrees(heading_err)) <= FACE_CENTER_TOL_DEG:
                self.state = "SETTLE"
                self.phase_timer_t = time.monotonic()
                return (0.0, 0.0), center_b, closest_line_pt, heading_err, off_line_dist

            w_piv = self._slow_pivot_speed(heading_err)
            return (w_piv, -w_piv), center_b, closest_line_pt, heading_err, off_line_dist

        # ==================================================================
        # 3. SETTLE: Brief pause so rotational inertia stops completely
        #            before driving forward along A -> B.
        # ==================================================================
        if self.state == "SETTLE":
            heading_err = wrap_angle(corridor_angle_ab - heading_rad)
            if (time.monotonic() - self.phase_timer_t) >= POST_PIVOT_SETTLE_S:
                if abs(math.degrees(heading_err)) <= FACE_CENTER_TOL_DEG:
                    self.state = "MOVE_FORWARD"
                else:
                    self.state = "FACE_CENTER"
                return (0.0, 0.0), center_b, closest_line_pt, heading_err, off_line_dist
            return (0.0, 0.0), center_b, closest_line_pt, heading_err, off_line_dist

        # ==================================================================
        # 4. MOVE_FORWARD: Move strictly forward in the direction from
        #                  center A to center B until reaching center B.
        # ==================================================================
        if is_final_goal:
            goal_stop_r = max(CORNER_ARRIVAL_RADIUS_PX, self.goal_radius_px * 0.50)
            if dist_to_b <= goal_stop_r:
                self._retire_up_to(self.current_cp_idx)
                self.state = "FINISHED"
                return (0.0, 0.0), None, None, 0.0, off_line_dist
        else:
            crossed_b_plane = rem_along_ab <= 3.0 and off_line_dist <= CORNER_PLANE_MAX_OFF_PX
            if dist_to_b <= CORNER_ARRIVAL_RADIUS_PX or crossed_b_plane:
                self.state = "STOP"
                self.phase_timer_t = time.monotonic()
                return (0.0, 0.0), center_b, closest_line_pt, 0.0, off_line_dist

        right_ab = np.array([-float(dir_ab[1]), float(dir_ab[0])], dtype=np.float32)
        signed_lat_err = float(np.dot(ground_center - closest_line_pt, right_ab))

        max_trim_rad = math.radians(MAX_LATERAL_TRIM_DEG)
        trim_rad = max(-max_trim_rad, min(max_trim_rad, math.atan2(-signed_lat_err, LATERAL_TRIM_HORIZON_PX)))
        desired_heading = wrap_angle(corridor_angle_ab + trim_rad)
        heading_err = wrap_angle(desired_heading - heading_rad)

        along_s = max(0.0, min(len_ab, float(np.dot(ground_center - center_a, dir_ab))))
        aim_s = min(len_ab, along_s + 24.0)
        aim_pt = center_a + aim_s * dir_ab

        if abs(math.degrees(heading_err)) > REORIENT_TRIGGER_DEG and dist_to_b > CORNER_ARRIVAL_RADIUS_PX:
            self.state = "FACE_CENTER"
            return (0.0, 0.0), center_b, closest_line_pt, heading_err, off_line_dist

        self.state = "MOVE_FORWARD"

        raw_steer = TURN_SIGN * KP_HEADING * heading_err
        steer = max(-MAX_STEER_DIFF, min(MAX_STEER_DIFF, raw_steer))

        decel_factor = min(
            1.0,
            max(0.0, (dist_to_b - CORNER_ARRIVAL_RADIUS_PX) / max(CORNER_SLOWDOWN_DIST_PX, 1.0)),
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
    controller: MovementController,
    speeds,
    aim_pt,
    closest_line_pt,
    heading_err: float,
    off_line_dist: float,
    height_ratio: float,
    yaw_offset_deg: float,
):
    vis = frame.copy()

    # 1. Highlight detected black maze lines in translucent green
    green_overlay = np.zeros_like(vis)
    green_overlay[maze_mask > 0] = (0, 200, 0)
    vis = cv2.addWeighted(vis, 1.0, green_overlay, 0.30, 0)

    # 2. Draw raw morphological skeleton in thin red
    if len(centerline_xy) > 0:
        skel_vis = np.zeros(vis.shape[:2], dtype=np.uint8)
        skel_vis[centerline_xy[:, 1], centerline_xy[:, 0]] = 255
        if CENTERLINE_THICKNESS_PX > 1:
            k = cv2.getStructuringElement(
                cv2.MORPH_ELLIPSE, (CENTERLINE_THICKNESS_PX, CENTERLINE_THICKNESS_PX)
            )
            skel_vis = cv2.dilate(skel_vis, k)
        vis[skel_vis > 0] = (0, 0, 255)

    # 3. Draw detected big black destination box
    if controller.goal_pos is not None:
        gx, gy = int(round(float(controller.goal_pos[0]))), int(round(float(controller.goal_pos[1])))
        gr = int(round(controller.goal_radius_px))
        cv2.rectangle(vis, (gx - gr, gy - gr), (gx + gr, gy + gr), (0, 255, 0), 2)
        cv2.putText(vis, "GOAL BOX", (gx + gr + 6, gy + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 255, 0), 2)

    # 4. Draw initial ground start point, front-of-car entry anchor, solved maze path, and corners
    if controller.start_pos is not None:
        sx, sy = int(round(float(controller.start_pos[0]))), int(round(float(controller.start_pos[1])))
        cv2.rectangle(vis, (sx - 7, sy - 7), (sx + 7, sy + 7), (255, 0, 255), 2)
        cv2.putText(vis, "START", (sx + 10, sy - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 255), 2)

        if controller.front_entry_pos is not None:
            fx = int(round(float(controller.front_entry_pos[0])))
            fy = int(round(float(controller.front_entry_pos[1])))
            cv2.circle(vis, (fx, fy), 4, (255, 0, 255), -1)

        if controller.checkpoints:
            if controller.current_cp_idx < len(controller.checkpoints):
                origin = controller.segment_origin if controller.segment_origin is not None else controller.start_pos
                unvisited_arr = np.array(
                    [origin] + controller.checkpoints[controller.current_cp_idx:], dtype=np.int32
                ).reshape(-1, 1, 2)
                if len(unvisited_arr) > 1:
                    cv2.polylines(vis, [unvisited_arr], False, (255, 255, 0), 2, cv2.LINE_AA)

            n_cps = len(controller.checkpoints)
            for idx, cp in enumerate(controller.checkpoints):
                px, py = int(round(float(cp[0]))), int(round(float(cp[1])))
                is_visited = idx < len(controller.visited_cps) and controller.visited_cps[idx]
                is_goal = idx == n_cps - 1
                if is_visited:
                    cv2.circle(vis, (px, py), 5, (0, 220, 0), -1)
                elif idx == controller.current_cp_idx:
                    r_vis = (
                        int(round(max(CORNER_ARRIVAL_RADIUS_PX, controller.goal_radius_px * 0.50)))
                        if is_goal
                        else int(round(CORNER_ARRIVAL_RADIUS_PX))
                    )
                    cv2.circle(vis, (px, py), r_vis, (0, 165, 255), 1, cv2.LINE_AA)
                    cv2.circle(vis, (px, py), 5, (0, 165, 255), -1)
                else:
                    cv2.circle(vis, (px, py), 5, (255, 220, 0), -1)

                label = "GOAL" if is_goal else f"C{idx}"
                label_color = (120, 255, 120) if is_visited else (255, 255, 255)
                cv2.putText(
                    vis,
                    label,
                    (px + 7, py - 5),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.48,
                    label_color,
                    1,
                )

    # 5. Draw roof ArUco marker, parallax drop-line, ground wheel-base footprint, and heading arrow
    if car_info is not None:
        ground_center, marker_center, heading_rad, marker_id, pts, car_radius_px = car_info
        gx, gy = int(round(float(ground_center[0]))), int(round(float(ground_center[1])))
        mx, my = int(round(float(marker_center[0]))), int(round(float(marker_center[1])))

        cv2.polylines(vis, [pts.astype(np.int32)], True, (255, 200, 0), 1)
        cv2.line(vis, (mx, my), (gx, gy), (255, 0, 255), 2, cv2.LINE_AA)

        footprint_color = (0, 255, 0) if controller.on_line else (0, 120, 255)
        cv2.circle(vis, (gx, gy), int(round(car_radius_px)), footprint_color, 2, cv2.LINE_AA)
        cv2.circle(vis, (gx, gy), 4, (0, 255, 255), -1)

        arrow_len = max(int(round(car_radius_px)) + 16, 38)
        ax = int(round(float(ground_center[0]) + arrow_len * math.cos(heading_rad)))
        ay = int(round(float(ground_center[1]) + arrow_len * math.sin(heading_rad)))
        cv2.arrowedLine(vis, (gx, gy), (ax, ay), (0, 255, 255), 2, tipLength=0.25)

        if aim_pt is not None:
            tx, ty = int(round(float(aim_pt[0]))), int(round(float(aim_pt[1])))
            cv2.line(vis, (gx, gy), (tx, ty), (0, 165, 255), 2, cv2.LINE_AA)
            cv2.circle(vis, (tx, ty), 4, (0, 165, 255), -1)

        line_tag = "ON_LINE" if controller.on_line else "TRIM"
        hud1 = (
            f"ID:{marker_id} Yaw:{math.degrees(heading_rad):.1f} deg | "
            f"Err:{math.degrees(heading_err):.1f} deg | LineDist:{off_line_dist:.1f} px ({line_tag})"
        )
        cv2.putText(vis, hud1, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (0, 255, 255), 2)
    else:
        cv2.putText(vis, "Car ArUco: NOT DETECTED", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

    state_color = (0, 255, 0) if controller.state in ("MOVE_FORWARD", "FINISHED") else (0, 165, 255)
    cp_total = len(controller.checkpoints)
    visited_count = sum(1 for v in controller.visited_cps if v)
    hud2 = (
        f"State: {controller.state} | Centers: {visited_count}/{cp_total} | "
        f"H:{height_ratio:.2f} YawOff:{yaw_offset_deg:.0f} | L:{speeds[0]:.2f} R:{speeds[1]:.2f}"
    )
    cv2.putText(vis, hud2, (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.54, state_color, 2)

    return vis


def main():
    state = SharedState()
    t = threading.Thread(target=server_thread, args=(state,), daemon=True)
    t.start()

    locked_dict = [None]
    last_frame_id = -1
    controller = MovementController()
    height_ratio = MARKER_HEIGHT_TO_SIDE_RATIO
    yaw_offset_deg = MARKER_YAW_OFFSET_DEG

    win_name = "Webots Vision Debug (Center A -> Center B)"
    cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
    window_sized = False

    print(
        "[Vision] Waiting for Webots frames... "
        "SPACE: pause/resume, '[' / ']': parallax height, ',' / '.': yaw offset, 'r': reset, 'q': quit."
    )
    while True:
        frame = None
        with state.lock:
            if state.latest_frame is not None and state.frame_id != last_frame_id:
                frame = state.latest_frame.copy()
                last_frame_id = state.frame_id

        if frame is not None:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            car_info = detect_car_from_aruco(frame, gray, locked_dict, height_ratio, yaw_offset_deg)
            maze_mask, centerline_xy = detect_black_line(frame, gray, car_info)

            speeds, aim_pt, closest_line_pt, heading_err, off_line_dist = controller.step(
                car_info, maze_mask, centerline_xy
            )
            with state.lock:
                state.target_speeds = speeds

            vis = draw_debug_overlay(
                frame,
                car_info,
                maze_mask,
                centerline_xy,
                controller,
                speeds,
                aim_pt,
                closest_line_pt,
                heading_err,
                off_line_dist,
                height_ratio,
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

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            with state.lock:
                state.target_speeds = (0.0, 0.0)
            break
        elif key == ord(" "):
            controller.paused = not controller.paused
        elif key == ord("["):
            height_ratio = max(0.0, height_ratio - 0.05)
            controller.reset()
            print(f"[Calib] MARKER_HEIGHT_TO_SIDE_RATIO = {height_ratio:.2f}")
        elif key == ord("]"):
            height_ratio = min(2.5, height_ratio + 0.05)
            controller.reset()
            print(f"[Calib] MARKER_HEIGHT_TO_SIDE_RATIO = {height_ratio:.2f}")
        elif key == ord(","):
            yaw_offset_deg = (yaw_offset_deg - 2.0 + 180.0) % 360.0 - 180.0
            controller.reset()
            print(f"[Calib] MARKER_YAW_OFFSET_DEG = {yaw_offset_deg:.1f}")
        elif key == ord("."):
            yaw_offset_deg = (yaw_offset_deg + 2.0 + 180.0) % 360.0 - 180.0
            controller.reset()
            print(f"[Calib] MARKER_YAW_OFFSET_DEG = {yaw_offset_deg:.1f}")
        elif key == ord("r"):
            controller.reset()
            print("[Move] Reset start point, goal box, and maze path.")

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
