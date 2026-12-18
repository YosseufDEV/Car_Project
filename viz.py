import math

import cv2
import numpy as np

import config
from camera_tracker import warp_points_homography
from obstacle_detector import ObstacleBlob, ObstacleResult, ReferenceMaze
from vision import CarInfo


def _tint_mask(canvas: np.ndarray, mask: np.ndarray, color_bgr: tuple[int, int, int], alpha: float):
    idx = mask > 0
    if np.any(idx):
        blended = canvas[idx].astype(np.float32) * (1.0 - alpha) + np.array(color_bgr, dtype=np.float32) * alpha
        canvas[idx] = np.clip(blended, 0, 255).astype(np.uint8)


def _draw_car(canvas: np.ndarray, car_info: CarInfo | None):
    if car_info is None:
        return
    cv2.polylines(canvas, [car_info.corners.astype(np.int32)], True, (255, 220, 0), 2)
    gc = (int(round(float(car_info.ground_center[0]))), int(round(float(car_info.ground_center[1]))))
    mc = (int(round(float(car_info.marker_center[0]))), int(round(float(car_info.marker_center[1]))))
    cv2.line(canvas, mc, gc, (255, 0, 255), 2)
    cv2.circle(canvas, gc, 4, (255, 255, 0), -1)
    arrow_len = max(18.0, 1.3 * car_info.radius_px)
    tip = (
        int(round(gc[0] + arrow_len * math.cos(car_info.heading_rad))),
        int(round(gc[1] + arrow_len * math.sin(car_info.heading_rad))),
    )
    cv2.arrowedLine(canvas, gc, tip, (0, 255, 255), 2, tipLength=0.3)


def _draw_blob_box(
    canvas: np.ndarray,
    blob: ObstacleBlob,
    H_map: np.ndarray | None,
):
    x, y, bw, bh = blob.bbox_ref
    corners = np.array(
        [[x, y], [x + bw, y], [x + bw, y + bh], [x, y + bh]],
        dtype=np.float32,
    )
    if H_map is not None:
        corners = warp_points_homography(corners, H_map)

    color = (0, 0, 255) if blob.blocks_path else (0, 165, 255)
    label = f"PATH BLOCKED ({blob.path_overlap_px}px)" if blob.blocks_path else "OFF PATH"
    cv2.polylines(canvas, [corners.astype(np.int32)], True, color, 2)
    tx, ty = int(round(float(corners[0, 0]))), max(16, int(round(float(corners[0, 1]))) - 6)
    cv2.putText(canvas, label, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)


def render_debug_view(
    live_bgr: np.ndarray,
    car_info: CarInfo | None,
    ref: ReferenceMaze | None,
    result: ObstacleResult | None,
    H_ref_to_curr: np.ndarray | None,
    cam_status: str,
    cam_shift_px: float,
    marker_height_m: float,
    view_mode: str,
) -> np.ndarray:
    lh, lw = live_bgr.shape[:2]

    if ref is None or result is None or not result.valid:
        canvas = live_bgr.copy()
        _draw_car(canvas, car_info)
        line1_color = (0, 0, 255) if cam_status == "LOST" else (0, 220, 255)
        if ref is None:
            l1 = f"Ref: NONE  |  Press 'r' on empty maze  |  H:{marker_height_m * 100.0:.1f}cm"
            l2 = "Keys: [r] Capture ref  [c] Clear  [v] View  [ [ / ] ] Height  [q] Quit"
        else:
            l1 = f"Ref: READY  |  Cam: {cam_status}  |  Move camera back into view"
            l2 = "Waiting for valid homography lock against reference..."
    elif view_mode == "DIFF_DEBUG" and result.diff_debug_bgr is not None:
        canvas = result.diff_debug_bgr.copy()
        for blob in result.blobs:
            _draw_blob_box(canvas, blob, None)
        l1 = f"View: DIFF_DEBUG  |  R:Dark  G:Color(ab)  B:Bright  |  Gain:{result.l_gain:.2f}"
        n_blk = sum(1 for b in result.blobs if b.blocks_path)
        l2 = f"Obstacles:{len(result.blobs)}  ON PATH:{n_blk}  |  Cam:{cam_status}({cam_shift_px:.1f}px)"
        line1_color = (0, 255, 255)
    elif view_mode == "REF_ALIGNED":
        canvas = result.aligned_live_bgr.copy()
        _tint_mask(canvas, ref.maze_mask, (0, 180, 0), 0.18)
        _tint_mask(canvas, result.off_path_mask_ref, (0, 165, 255), 0.45)
        _tint_mask(canvas, result.path_blob_mask_ref, (0, 0, 255), 0.45)
        _tint_mask(canvas, result.overlap_mask_ref, (255, 0, 255), 0.75)
        for blob in result.blobs:
            _draw_blob_box(canvas, blob, None)
        n_blk = sum(1 for b in result.blobs if b.blocks_path)
        status_txt = "BLOCKED" if result.path_blocked else "CLEAR"
        line1_color = (0, 0, 255) if result.path_blocked else (0, 255, 0)
        l1 = f"Ref: READY  |  Cam:{cam_status}({cam_shift_px:.1f}px)  |  View: REF_ALIGNED  |  H:{marker_height_m * 100.0:.1f}cm"
        l2 = f"Obstacles:{len(result.blobs)}  ON PATH:{n_blk} ({status_txt})  |  Gain:{result.l_gain:.2f}"
    else:
        # LIVE view: warp reference masks into moving live camera frame
        canvas = live_bgr.copy()
        if H_ref_to_curr is not None:
            ref_maze_live = cv2.warpPerspective(ref.maze_mask, H_ref_to_curr, (lw, lh), flags=cv2.INTER_NEAREST)
            off_live = cv2.warpPerspective(result.off_path_mask_ref, H_ref_to_curr, (lw, lh), flags=cv2.INTER_NEAREST)
            path_live = cv2.warpPerspective(result.path_blob_mask_ref, H_ref_to_curr, (lw, lh), flags=cv2.INTER_NEAREST)
            overlap_live = cv2.warpPerspective(result.overlap_mask_ref, H_ref_to_curr, (lw, lh), flags=cv2.INTER_NEAREST)
            _tint_mask(canvas, ref_maze_live, (0, 180, 0), 0.22)
            _tint_mask(canvas, off_live, (0, 165, 255), 0.45)
            _tint_mask(canvas, path_live, (0, 0, 255), 0.45)
            _tint_mask(canvas, overlap_live, (255, 0, 255), 0.75)
            for blob in result.blobs:
                _draw_blob_box(canvas, blob, H_ref_to_curr)
        _draw_car(canvas, car_info)
        n_blk = sum(1 for b in result.blobs if b.blocks_path)
        status_txt = "BLOCKED" if result.path_blocked else "CLEAR"
        line1_color = (0, 0, 255) if result.path_blocked else (0, 255, 0)
        l1 = f"Ref: READY  |  Cam:{cam_status}({cam_shift_px:.1f}px)  |  View: LIVE  |  H:{marker_height_m * 100.0:.1f}cm"
        l2 = f"Obstacles:{len(result.blobs)}  ON PATH:{n_blk} ({status_txt})  |  Gain:{result.l_gain:.2f}  |  [r][c][v][q]"

    # Compact semi-transparent HUD banner
    bar_h = 52
    overlay = canvas.copy()
    cv2.rectangle(overlay, (0, 0), (canvas.shape[1], bar_h), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.55, canvas, 0.45, 0, canvas)
    cv2.putText(canvas, l1, (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.52, line1_color, 1, cv2.LINE_AA)
    cv2.putText(canvas, l2, (10, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (235, 235, 235), 1, cv2.LINE_AA)

    if canvas.shape[1] > config.DISPLAY_MAX_WIDTH:
        scale = config.DISPLAY_MAX_WIDTH / float(canvas.shape[1])
        canvas = cv2.resize(
            canvas,
            (config.DISPLAY_MAX_WIDTH, int(round(canvas.shape[0] * scale))),
            interpolation=cv2.INTER_AREA,
        )
    return canvas
