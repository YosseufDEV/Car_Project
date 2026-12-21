import math

# --- Network & Display ---
HOST = "0.0.0.0"
PORT = 5005
DISPLAY_MAX_WIDTH = 1920
REF_SAVE_PATH = "reference_maze.npz"

# --- Camera Calibration ---
CAM_FOV_RAD = 1.2               # Fallback horizontal FOV (rad) when no calib file exists
CAMERA_CALIB_PATH = "camera_calib.npz"  # Optional OpenCV calib (.npz: K/camera_matrix, dist/dist_coeffs)

# --- Physical Car & Marker Geometry (m) ---
CAR_LENGTH_M = 0.2125           # Total chassis length from CAD (212.5 mm)
CAR_BODY_WIDTH_M = 0.1015       # Rear/main chassis body width from CAD (101.5 mm)
CAR_WING_WIDTH_M = 0.152        # Front wing width from CAD (152 mm)
CAR_BODY_HEIGHT_M = 0.075       # Approx top height of breadboard/wires/sensor above floor (m)

# Ruler-measured constants — update these for your exact build:
AXLE_FROM_REAR_M = 0.110        # Rear acrylic edge -> drive wheel axle center (m)
CAR_TIRE_OUTER_WIDTH_M = 0.152  # Outer left tire face -> outer right tire face (m)
CAR_CHASSIS_EXTRA_FRONT_M = 0.0 # Extra overhang past front acrylic edge (e.g. ultrasonic)

MARKER_SIZE_M = 0.045           # Outer BLACK square border of ArUco marker (45 mm)
MARKER_HEIGHT_M = 0.068         # Floor -> marker surface (162 mm); fine-tune with '[' / ']'
MARKER_YAW_OFFSET_DEG = 0.0     # Offset if marker "up" differs from car forward axis

MARKER_FROM_FRONT_M = 0.150     
MARKER_MEAS_TO_CENTER = False    # False if MARKER_FROM_FRONT_M hits the leading black edge
MARKER_LEFT_M = 0.060           
MARKER_RIGHT_M = 0.053         

# Derived offsets: marker center -> drive axle center (floor plane)
_MARKER_FROM_REAR_M = (
    (CAR_LENGTH_M - MARKER_FROM_FRONT_M)
    if MARKER_MEAS_TO_CENTER
    else (CAR_LENGTH_M - MARKER_FROM_FRONT_M - 0.5 * MARKER_SIZE_M)
)
MARKER_OFFSET_FWD_M = AXLE_FROM_REAR_M - _MARKER_FROM_REAR_M
MARKER_OFFSET_RIGHT_M = -0.5 * (MARKER_LEFT_M - MARKER_RIGHT_M)  # -0.0035 m (shift 3.5 mm left)

# Derived chassis extents relative to drive axle center
CAR_FRONT_FROM_AXLE_M = (CAR_LENGTH_M - AXLE_FROM_REAR_M) + CAR_CHASSIS_EXTRA_FRONT_M
CAR_REAR_FROM_AXLE_M = AXLE_FROM_REAR_M
CAR_HALF_WIDTH_M = 0.5 * max(CAR_WING_WIDTH_M, CAR_TIRE_OUTER_WIDTH_M)

# Worst-case rotation sweep radius around drive axle (for planner clearance)
CAR_RADIUS_M = max(
    math.hypot(CAR_FRONT_FROM_AXLE_M, CAR_HALF_WIDTH_M),
    math.hypot(CAR_REAR_FROM_AXLE_M, 0.5 * CAR_BODY_WIDTH_M),
    0.5 * CAR_TIRE_OUTER_WIDTH_M,
)

# --- Car Masking ---
CAR_MASK_SCALE = 0.55           # Scaled chassis erasure for line extraction
OBSTACLE_CAR_MASK_SCALE = 1.0   # Exact projected footprint scale for obstacle masking
OBSTACLE_CAR_MARGIN_M = 0.015   # Extra physical margin (m) around full footprint & electronics
CAR_HOLD_S = 0.25               # Keep last car mask (s) if ArUco drops out briefly

USE_YELLOW_WHEEL_REFINEMENT = False  # Real wheels are black; keep False off Webots
WHEEL_HSV_LOWER = (16, 110, 110)
WHEEL_HSV_UPPER = (38, 255, 255)

# --- Line / Arena Extraction ---
ADAPTIVE_OR_OTSU = "otsu"       # "otsu" or "adaptive"
ARENA_CLOSE_TARGET_KERNEL = 15.0

# --- Camera Homography Tracking ---
NORMAL_EMA_TAU_S = 0.25
NORMAL_MOVING_EMA_TAU_S = 0.04
MIN_LK_INLIERS = 8
MIN_ORB_INLIERS = 10
ORB_NFEATURES = 800
ORB_RATIO_TEST = 0.75
HOMOGRAPHY_INLIER_RATIO_LK = 0.50
HOMOGRAPHY_INLIER_RATIO_ORB = 0.45
HOMOGRAPHY_SCALE_MIN = 0.25
HOMOGRAPHY_SCALE_MAX = 4.0
FAR_VIEW_MIN_OVERLAP = 0.55
FAR_VIEW_MAX_SCALE = 1.50

# --- Reference-Image Obstacle Detection (CIE Lab, uint8 0..255) ---
ENABLE_OBSTACLE_DETECTION = False  # Set False to bypass obstacle detection (or toggle with 'o')
LAB_AB_THRESH = 16.0              # Color shift (ignores neutral/slightly-blue shadows)
BRIGHT_L_THRESH = 28              # Brighter than ref local max (catches light objs on black tape)
DARK_L_THRESH = 45                # Darker than ref local min (catches dark objs on white floor)
SHADOW_RATIO_MAX = 0.40           # Lowered from 0.52 so dark neutral shadows do not false-trigger
SHADOW_AB_MAX = 28.0              # Max cool-blue shift ignored as ambient shadow on white floor
GAIN_CLAMP_MIN = 0.65             # Global floor-brightness gain bounds
GAIN_CLAMP_MAX = 1.50
OBSTACLE_CONFIRM_FRAMES = 3       # Consecutive frames needed to confirm an obstacle
MIN_OBSTACLE_TAPE_RATIO = 0.80    # Min blob area as fraction of (tape_width)^2
MIN_PATH_OVERLAP_RATIO = 0.85     # Min overlap px on ref tape as fraction of tape_width

# --- Path Planning & Obstacle Replanning ---
GOAL_BOX_MIN_RATIO = 1.697          # math.sqrt(2.0) * 1.20
MIN_TURN_ANGLE_DEG = 28.0
OBSTACLE_CLEARANCE_SCALE = 1.05     # Dilate raw obstacles by fraction of car_radius_px
REPLAN_BLOCKED_FRAMES = 3           # Consecutive blocked frames before replanning
REPLAN_RETRY_INTERVAL_S = 0.40      # Retry interval while in BLOCKED / GOAL_BLOCKED
PLAN_REPLAN_DRIFT_RADII = 2.5       # Replan if car moves > N radii off active route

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

MAZE_IMAGE_CANDIDATES = (
    "maze.png",
    "maze.jpg",
    "maze.jpeg",
    "Untitled.jpg",
    "Untitled.png",
)
