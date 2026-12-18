# --- Network & Display ---
HOST = "127.0.0.1"
PORT = 5005
DISPLAY_MAX_WIDTH = 1920
REF_SAVE_PATH = "reference_maze.npz"

# --- Physical Car & Camera Properties ---
CAM_FOV_RAD = 1.2
CAR_RADIUS_M = 0.045            # Chassis cylinder radius (m)
MARKER_SIZE_M = 0.05
MARKER_HEIGHT_M = 0.061         # Height above floor (m); fine-tune with '[' / ']'
MARKER_YAW_OFFSET_DEG = 0.0     # Offset if marker "up" differs from car forward axis
CAR_MASK_SCALE = 0.55           # Chassis base erasure scale for line extraction
OBSTACLE_CAR_MASK_SCALE = 1.25  # Slightly wider hull erasure so car never flags itself
CAR_HOLD_S = 0.25               # Keep last car mask (s) if ArUco drops out briefly

USE_YELLOW_WHEEL_REFINEMENT = True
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
LAB_AB_THRESH = 16.0            # Color shift (ignores neutral/slightly-blue shadows)
BRIGHT_L_THRESH = 28            # Brighter than ref local max (catches light objs on black tape)
DARK_L_THRESH = 45              # Darker than ref local min (catches dark objs on white floor)
SHADOW_RATIO_MAX = 0.52         # live_L / ref_L_lo must fall below this to count as dark obstacle
GAIN_CLAMP_MIN = 0.65           # Global floor-brightness gain bounds
GAIN_CLAMP_MAX = 1.50
OBSTACLE_CONFIRM_FRAMES = 3     # Consecutive frames needed to confirm an obstacle
MIN_OBSTACLE_TAPE_RATIO = 0.80  # Min blob area as fraction of (tape_width)^2
MIN_PATH_OVERLAP_RATIO = 0.85   # Min overlap px on ref tape as fraction of tape_width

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
