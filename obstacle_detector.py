from dataclasses import dataclass
import os
from pathlib import Path
import time

import cv2
import numpy as np

import config
from camera_tracker import homography_is_valid
from vision import CarInfo, compute_car_hull_pts, detect_black_line, odd_int


@dataclass
class ReferenceMaze:
    bgr: np.ndarray            # (H, W, 3) uint8
    gray: np.ndarray           # (H, W) uint8
    lab: np.ndarray            # (H, W, 3) uint8 blurred
    lab_lo: np.ndarray         # (H, W, 3) uint8 local min envelope
    lab_hi: np.ndarray         # (H, W, 3) uint8 local max envelope
    maze_mask: np.ndarray      # (H, W) uint8 (255 = reference black tape path)
    arena_mask: np.ndarray     # (H, W) uint8 (255 = inside white arena)
    valid_mask: np.ndarray     # (H, W) uint8 (255 = observed cleanly without car)
    tape_half_w: float
    captured_with_car: bool
    blur_k: int
    jitter_r: int


@dataclass
class ObstacleBlob:
    bbox_ref: tuple[int, int, int, int]  # (x, y, w, h) in reference coords
    centroid_ref: tuple[float, float]
    area_px: int
    path_overlap_px: int
    blocks_path: bool


@dataclass
class ObstacleResult:
    valid: bool
    aligned_live_bgr: np.ndarray
    path_blob_mask_ref: np.ndarray   # Confirmed blobs overlapping reference tape
    off_path_mask_ref: np.ndarray    # Confirmed blobs NOT overlapping reference tape
    overlap_mask_ref: np.ndarray     # Exact pixels where obstacle & ref tape collide
    blobs: list[ObstacleBlob]
    l_gain: float
    diff_debug_bgr: np.ndarray | None = None

    @property
    def path_blocked(self) -> bool:
        return any(b.blocks_path for b in self.blobs)


def _compute_preprocess_params(h: int, w: int) -> tuple[int, int]:
    min_dim = min(h, w)
    blur_k = odd_int(0.005 * min_dim, minimum=3)
    jitter_r = max(1, min(3, int(round(0.004 * min_dim))))
    return blur_k, jitter_r


def _blur_to_lab(bgr: np.ndarray, blur_k: int) -> np.ndarray:
    blurred = cv2.GaussianBlur(bgr, (blur_k, blur_k), 0)
    return cv2.cvtColor(blurred, cv2.COLOR_BGR2LAB)


def _build_reference_from_arrays(
    bgr: np.ndarray,
    maze_mask: np.ndarray,
    arena_mask: np.ndarray,
    valid_mask: np.ndarray,
    tape_half_w: float,
    captured_with_car: bool,
) -> ReferenceMaze:
    h, w = bgr.shape[:2]
    blur_k, jitter_r = _compute_preprocess_params(h, w)
    lab = _blur_to_lab(bgr, blur_k)
    ek = 2 * jitter_r + 1
    env_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ek, ek))
    lab_lo = cv2.erode(lab, env_kernel)
    lab_hi = cv2.dilate(lab, env_kernel)
    return ReferenceMaze(
        bgr=bgr.copy(),
        gray=cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY),
        lab=lab,
        lab_lo=lab_lo,
        lab_hi=lab_hi,
        maze_mask=maze_mask.copy(),
        arena_mask=arena_mask.copy(),
        valid_mask=valid_mask.copy(),
        tape_half_w=float(tape_half_w),
        captured_with_car=bool(captured_with_car),
        blur_k=blur_k,
        jitter_r=jitter_r,
    )


class ObstacleDetector:
    def __init__(self, enabled: bool | None = None):
        self.ref: ReferenceMaze | None = None
        self._streak: np.ndarray | None = None
        self._last_car_mask_ref: np.ndarray | None = None
        self._last_car_seen_t = 0.0
        self.enabled = (
            bool(getattr(config, "ENABLE_OBSTACLE_DETECTION", True))
            if enabled is None
            else bool(enabled)
        )
        if not self.enabled:
            print("[Obstacle] Detection starts DISABLED (set ENABLE_OBSTACLE_DETECTION=True or press 'o' to enable).")

    def set_enabled(self, enabled: bool) -> bool:
        new_state = bool(enabled)
        if new_state != self.enabled:
            self.enabled = new_state
            if self._streak is not None:
                self._streak.fill(0)
            self._last_car_mask_ref = None
            self._last_car_seen_t = 0.0
            print(f"[Obstacle] Detection {'ENABLED' if self.enabled else 'DISABLED'}.")
        return self.enabled

    def toggle_enabled(self) -> bool:
        return self.set_enabled(not self.enabled)

    def clear_reference(self):
        self.ref = None
        self._streak = None
        self._last_car_mask_ref = None
        self._last_car_seen_t = 0.0
        print("[Ref] Cleared active reference.")

    def capture_reference(self, bgr: np.ndarray, car_info: CarInfo | None) -> ReferenceMaze:
        maze_mask, arena_mask, tape_half_w = detect_black_line(bgr, car_info)
        valid_mask = arena_mask.copy()
        captured_with_car = car_info is not None
        if car_info is not None:
            blur_k, _ = _compute_preprocess_params(bgr.shape[0], bgr.shape[1])
            hull = compute_car_hull_pts(
                car_info,
                pad_px=max(float(blur_k), 4.0),
                base_scale=config.OBSTACLE_CAR_MASK_SCALE,
                use_full_footprint=True,
                margin_m=getattr(config, "OBSTACLE_CAR_MARGIN_M", 0.015),
            )
            cv2.fillConvexPoly(valid_mask, hull, 0)
            print("[Ref] Captured with car in frame — car footprint excluded (move car aside & press 'r' for 100% coverage).")
        else:
            print(f"[Ref] Captured clean empty-maze reference ({bgr.shape[1]}x{bgr.shape[0]}, TapeW={2.0 * tape_half_w:.1f}px).")

        self.ref = _build_reference_from_arrays(
            bgr, maze_mask, arena_mask, valid_mask, tape_half_w, captured_with_car
        )
        self._streak = np.zeros(bgr.shape[:2], dtype=np.uint8)
        self._last_car_mask_ref = None
        self._last_car_seen_t = 0.0
        return self.ref

    def save_reference(self, path: str = config.REF_SAVE_PATH):
        if self.ref is None:
            return
        np.savez_compressed(
            path,
            bgr=self.ref.bgr,
            maze_mask=self.ref.maze_mask,
            arena_mask=self.ref.arena_mask,
            valid_mask=self.ref.valid_mask,
            tape_half_w=np.array([self.ref.tape_half_w], dtype=np.float32),
            captured_with_car=np.array([int(self.ref.captured_with_car)], dtype=np.uint8),
        )
        print(f"[Ref] Saved reference to {path}")

    def load_reference(self, path: str = config.REF_SAVE_PATH) -> ReferenceMaze | None:
        if not os.path.exists(path):
            return None
        with np.load(path) as data:
            bgr = data["bgr"]
            maze_mask = data["maze_mask"]
            arena_mask = data["arena_mask"]
            valid_mask = data["valid_mask"]
            tape_half_w = float(data["tape_half_w"][0])
            captured_with_car = bool(int(data["captured_with_car"][0]))
        self.ref = _build_reference_from_arrays(
            bgr, maze_mask, arena_mask, valid_mask, tape_half_w, captured_with_car
        )
        self._streak = np.zeros(bgr.shape[:2], dtype=np.uint8)
        self._last_car_mask_ref = None
        self._last_car_seen_t = 0.0
        print(f"[Ref] Loaded reference from {path} ({bgr.shape[1]}x{bgr.shape[0]}, TapeW={2.0 * tape_half_w:.1f}px)")
        return self.ref

    @staticmethod
    def find_maze_image_path(folder: str = ".") -> str | None:
        base = Path(folder)
        for name in config.MAZE_IMAGE_CANDIDATES:
            candidate = base / name
            if candidate.is_file():
                return str(candidate)
        return None

    def load_reference_from_image(
        self,
        img_path: str,
        live_shape: tuple[int, int] | None = None,
        src_to_dst_H: np.ndarray | None = None,
    ) -> ReferenceMaze | None:
        raw = cv2.imread(img_path, cv2.IMREAD_COLOR)
        if raw is None or raw.size == 0:
            print(f"[Ref] Could not read maze image: {img_path}")
            return None

        if live_shape is not None and src_to_dst_H is not None:
            lh, lw = live_shape
            bgr = cv2.warpPerspective(
                raw,
                src_to_dst_H,
                (lw, lh),
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=(255, 255, 255),
            )
            ones = np.full(raw.shape[:2], 255, dtype=np.uint8)
            arena_mask = cv2.warpPerspective(
                ones, src_to_dst_H, (lw, lh), flags=cv2.INTER_NEAREST
            )
        else:
            bgr = raw
            arena_mask = np.full(raw.shape[:2], 255, dtype=np.uint8)

        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        _, maze_mask = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY_INV)
        maze_mask = cv2.bitwise_and(maze_mask, arena_mask)
        valid_mask = arena_mask.copy()

        dist = cv2.distanceTransform(maze_mask, cv2.DIST_L2, 5)
        nz = dist[dist > 0]
        tape_half_w = float(np.median(nz)) if nz.size > 0 else 4.0

        self.ref = _build_reference_from_arrays(
            bgr=bgr,
            maze_mask=maze_mask,
            arena_mask=arena_mask,
            valid_mask=valid_mask,
            tape_half_w=tape_half_w,
            captured_with_car=False,
        )
        self._streak = np.zeros(bgr.shape[:2], dtype=np.uint8)
        self._last_car_mask_ref = None
        self._last_car_seen_t = 0.0
        print(
            f"[Ref] Loaded digital maze image '{img_path}' "
            f"({bgr.shape[1]}x{bgr.shape[0]}, TapeW={2.0 * tape_half_w:.1f}px)"
        )
        return self.ref

    def detect(
        self,
        live_bgr: np.ndarray,
        car_info: CarInfo | None,
        H_ref_to_curr: np.ndarray | None,
        cam_status: str,
        build_debug: bool = False,
    ) -> ObstacleResult | None:
        ref = self.ref
        if ref is None:
            return None

        rh, rw = ref.bgr.shape[:2]
        lh, lw = live_bgr.shape[:2]
        empty = np.zeros((rh, rw), dtype=np.uint8)

        if not self.enabled:
            if self._streak is not None and np.any(self._streak):
                self._streak.fill(0)
            self._last_car_mask_ref = None
            self._last_car_seen_t = 0.0
            dbg = None
            if build_debug:
                dbg = np.full((rh, rw, 3), 35, dtype=np.uint8)
                cv2.putText(
                    dbg,
                    "OBSTACLE DETECTION OFF [o]",
                    (16, max(32, rh // 2)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 200, 255),
                    2,
                    cv2.LINE_AA,
                )
            aligned_out = live_bgr.copy() if (lh, lw) == (rh, rw) else ref.bgr.copy()
            return ObstacleResult(
                valid=True,
                aligned_live_bgr=aligned_out,
                path_blob_mask_ref=empty,
                off_path_mask_ref=empty.copy(),
                overlap_mask_ref=empty.copy(),
                blobs=[],
                l_gain=1.0,
                diff_debug_bgr=dbg,
            )

        if (lh, lw) != (rh, rw):
            print(f"[Obstacle] Live frame {lw}x{lh} != ref {rw}x{rh}. Press 'm' (maze img) or 'r' (camera) to update ref.")
            return ObstacleResult(False, ref.bgr.copy(), empty, empty.copy(), empty.copy(), [], 1.0)

        if cam_status == "LOST" or H_ref_to_curr is None:
            return ObstacleResult(False, live_bgr.copy(), empty, empty.copy(), empty.copy(), [], 1.0)

        is_identity = cam_status == "OK" and np.allclose(H_ref_to_curr, np.eye(3), atol=1e-4)
        if is_identity:
            H_curr_to_ref = np.eye(3, dtype=np.float64)
            aligned = live_bgr
            in_bounds = np.full((rh, rw), 255, dtype=np.uint8)
        else:
            try:
                H_curr_to_ref = np.linalg.inv(H_ref_to_curr)
                H_curr_to_ref /= float(H_curr_to_ref[2, 2])
            except np.linalg.LinAlgError:
                return ObstacleResult(False, live_bgr.copy(), empty, empty.copy(), empty.copy(), [], 1.0)

            if not homography_is_valid(H_curr_to_ref, rw, rh):
                return ObstacleResult(False, live_bgr.copy(), empty, empty.copy(), empty.copy(), [], 1.0)

            aligned = cv2.warpPerspective(
                live_bgr, H_curr_to_ref, (rw, rh),
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=(0, 0, 0),
            )
            ones = np.full((lh, lw), 255, dtype=np.uint8)
            in_bounds = cv2.warpPerspective(ones, H_curr_to_ref, (rw, rh), flags=cv2.INTER_NEAREST)
            ek = odd_int(2 * ref.jitter_r + 3, minimum=3)
            in_bounds = cv2.erode(in_bounds, cv2.getStructuringElement(cv2.MORPH_RECT, (ek, ek)))

        now_t = time.monotonic()
        car_mask_ref = np.zeros((rh, rw), dtype=np.uint8)
        if car_info is not None:
            live_car = np.zeros((lh, lw), dtype=np.uint8)
            hull = compute_car_hull_pts(
                car_info,
                pad_px=max(float(ref.blur_k), 4.0),
                base_scale=config.OBSTACLE_CAR_MASK_SCALE,
                use_full_footprint=True,
                margin_m=getattr(config, "OBSTACLE_CAR_MARGIN_M", 0.015),
            )
            cv2.fillConvexPoly(live_car, hull, 255)
            car_mask_ref = (
                live_car
                if is_identity
                else cv2.warpPerspective(live_car, H_curr_to_ref, (rw, rh), flags=cv2.INTER_NEAREST)
            )
            self._last_car_mask_ref = car_mask_ref
            self._last_car_seen_t = now_t
        elif self._last_car_mask_ref is not None and (now_t - self._last_car_seen_t) <= config.CAR_HOLD_S:
            car_mask_ref = self._last_car_mask_ref

        check_mask = (ref.valid_mask > 0) & (in_bounds > 0) & (car_mask_ref == 0)
        live_lab = _blur_to_lab(aligned, ref.blur_k)

        # 2-point affine tone match: map reference L envelope [tape, floor] -> live [tape, floor].
        dilated_tape = cv2.dilate(ref.maze_mask, np.ones((5, 5), dtype=np.uint8))
        floor_sample = check_mask & (dilated_tape == 0)

        erode_r = max(1, min(3, int(round(0.4 * ref.tape_half_w))))
        ek_t = 2 * erode_r + 1
        tape_core = cv2.erode(
            ref.maze_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ek_t, ek_t))
        )
        tape_sample = check_mask & (tape_core > 0)
        if int(np.count_nonzero(tape_sample)) < 50:
            tape_sample = check_mask & (ref.maze_mask > 0)

        has_floor = int(np.count_nonzero(floor_sample)) >= 200
        has_tape = int(np.count_nonzero(tape_sample)) >= 50

        ref_L_ch = ref.lab[:, :, 0]
        live_L = live_lab[:, :, 0]
        ref_lo_L = ref.lab_lo[:, :, 0]
        ref_hi_L = ref.lab_hi[:, :, 0]
        l_gain = 1.0

        if has_floor and has_tape:
            ref_floor = float(np.median(ref_L_ch[floor_sample]))
            live_floor = float(np.median(live_L[floor_sample]))
            ref_tape = float(np.percentile(ref_L_ch[tape_sample], 30))
            live_tape = float(np.percentile(live_L[tape_sample], 30))
            ref_span = ref_floor - ref_tape
            live_span = live_floor - live_tape
            if ref_span >= 40.0 and live_span >= 30.0:
                l_gain = float(np.clip(live_span / ref_span, 0.35, 1.50))
                ref_lo_L = np.clip(
                    live_tape + (ref_lo_L.astype(np.float32) - ref_tape) * l_gain, 0.0, 255.0
                ).astype(np.uint8)
                ref_hi_L = np.clip(
                    live_tape + (ref_hi_L.astype(np.float32) - ref_tape) * l_gain, 0.0, 255.0
                ).astype(np.uint8)
            else:
                l_gain = float(np.clip(live_floor / max(ref_floor, 1.0), 0.35, 1.50))
                ref_lo_L = np.clip(ref_lo_L.astype(np.float32) * l_gain, 0.0, 255.0).astype(np.uint8)
                ref_hi_L = np.clip(ref_hi_L.astype(np.float32) * l_gain, 0.0, 255.0).astype(np.uint8)
        elif has_floor:
            ref_floor = float(np.median(ref_L_ch[floor_sample]))
            live_floor = float(np.median(live_L[floor_sample]))
            l_gain = float(np.clip(live_floor / max(ref_floor, 1.0), 0.35, 1.50))
            ref_lo_L = np.clip(ref_lo_L.astype(np.float32) * l_gain, 0.0, 255.0).astype(np.uint8)
            ref_hi_L = np.clip(ref_hi_L.astype(np.float32) * l_gain, 0.0, 255.0).astype(np.uint8)

        diff_bright = cv2.subtract(live_L, ref_hi_L)
        diff_dark = cv2.subtract(ref_lo_L, live_L)
        diff_a = cv2.max(
            cv2.subtract(ref.lab_lo[:, :, 1], live_lab[:, :, 1]),
            cv2.subtract(live_lab[:, :, 1], ref.lab_hi[:, :, 1]),
        )
        diff_b = cv2.max(
            cv2.subtract(ref.lab_lo[:, :, 2], live_lab[:, :, 2]),
            cv2.subtract(live_lab[:, :, 2], ref.lab_hi[:, :, 2]),
        )
        diff_ab = np.hypot(diff_a.astype(np.float32), diff_b.astype(np.float32))

        ref_lo_f = np.maximum(ref_lo_L.astype(np.float32), 1.0)
        l_ratio = live_L.astype(np.float32) / ref_lo_f

        shadow_ab_max = float(getattr(config, "SHADOW_AB_MAX", 28.0))
        is_blue_shift = live_lab[:, :, 2] < ref.lab_lo[:, :, 2]
        cool_shadow = (
            (ref_lo_L >= 120)
            & (live_L < ref_lo_L)
            & (l_ratio > config.SHADOW_RATIO_MAX)
            & is_blue_shift
            & (diff_ab < shadow_ab_max)
            & (diff_a <= 8)
        )
        ab_hit = (diff_ab >= config.LAB_AB_THRESH) & (~cool_shadow)
        bright_hit = diff_bright >= config.BRIGHT_L_THRESH
        dark_hit = (diff_dark >= config.DARK_L_THRESH) & (l_ratio <= config.SHADOW_RATIO_MAX)

        raw_mask = ((ab_hit | bright_hit | dark_hit) & check_mask).astype(np.uint8) * 255
        min_dim = min(rh, rw)
        ok = odd_int(0.004 * min_dim, minimum=3)
        ck = odd_int(0.008 * min_dim, minimum=5)
        raw_mask = cv2.morphologyEx(raw_mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ok, ok)))
        raw_mask = cv2.morphologyEx(raw_mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ck, ck)))
        raw_mask[~check_mask] = 0

        if self._streak is None or self._streak.shape != (rh, rw):
            self._streak = np.zeros((rh, rw), dtype=np.uint8)
        self._streak = np.where(
            raw_mask > 0,
            np.minimum(self._streak.astype(np.int16) + 1, config.OBSTACLE_CONFIRM_FRAMES + 2),
            np.maximum(self._streak.astype(np.int16) - 1, 0),
        ).astype(np.uint8)
        self._streak[car_mask_ref > 0] = 0

        confirmed = (self._streak >= config.OBSTACLE_CONFIRM_FRAMES).astype(np.uint8) * 255

        tape_w = max(2.0, 2.0 * ref.tape_half_w)
        min_area = max(35, int(round(config.MIN_OBSTACLE_TAPE_RATIO * (tape_w ** 2))))
        min_overlap = max(6, int(round(config.MIN_PATH_OVERLAP_RATIO * tape_w)))

        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(confirmed, connectivity=8)
        path_blob_mask = np.zeros((rh, rw), dtype=np.uint8)
        off_path_mask = np.zeros((rh, rw), dtype=np.uint8)
        blobs: list[ObstacleBlob] = []

        for lbl in range(1, num_labels):
            area = int(stats[lbl, cv2.CC_STAT_AREA])
            if area < min_area:
                continue
            comp = labels == lbl
            overlap_px = int(np.count_nonzero(ref.maze_mask[comp]))
            blocks_path = overlap_px >= min_overlap
            if blocks_path:
                path_blob_mask[comp] = 255
            else:
                off_path_mask[comp] = 255

            blobs.append(
                ObstacleBlob(
                    bbox_ref=(
                        int(stats[lbl, cv2.CC_STAT_LEFT]),
                        int(stats[lbl, cv2.CC_STAT_TOP]),
                        int(stats[lbl, cv2.CC_STAT_WIDTH]),
                        int(stats[lbl, cv2.CC_STAT_HEIGHT]),
                    ),
                    centroid_ref=(float(centroids[lbl][0]), float(centroids[lbl][1])),
                    area_px=area,
                    path_overlap_px=overlap_px,
                    blocks_path=blocks_path,
                )
            )

        overlap_mask = cv2.bitwise_and(path_blob_mask, ref.maze_mask)

        diff_debug_bgr = None
        if build_debug:
            dbg = np.zeros((rh, rw, 3), dtype=np.uint8)
            dbg[:, :, 0] = np.clip(diff_bright.astype(np.float32) * 3.0, 0, 255).astype(np.uint8)
            dbg[:, :, 1] = np.clip(diff_ab * 4.0, 0, 255).astype(np.uint8)
            dbg[:, :, 2] = np.clip((diff_dark * dark_hit).astype(np.float32) * 2.0, 0, 255).astype(np.uint8)
            dbg[~check_mask] = (35, 35, 35)
            diff_debug_bgr = dbg

        return ObstacleResult(
            valid=True,
            aligned_live_bgr=aligned,
            path_blob_mask_ref=path_blob_mask,
            off_path_mask_ref=off_path_mask,
            overlap_mask_ref=overlap_mask,
            blobs=blobs,
            l_gain=l_gain,
            diff_debug_bgr=diff_debug_bgr,
        )
