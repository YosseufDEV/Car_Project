import argparse
import time

import cv2

import config
from camera_tracker import CameraTracker
from net_server import SharedState, start_server
from obstacle_detector import ObstacleDetector
from vision import detect_car_from_aruco, get_arena_mask_from_bgr
from viz import render_debug_view

VIEW_MODES = ("LIVE", "REF_ALIGNED", "DIFF_DEBUG")
WIN_NAME = "Maze Bot - Obstacle Detection (Ref Diff)"


def parse_args():
    parser = argparse.ArgumentParser(description="Reference-image obstacle detector for Webots maze bot")
    parser.add_argument("--ref", default=config.REF_SAVE_PATH, help="Path to reference .npz file")
    parser.add_argument("--no-load-ref", action="store_true", help="Ignore existing saved reference on startup")
    parser.add_argument("--port", type=int, default=config.PORT, help="TCP port for Webots client")
    return parser.parse_args()


def main():
    args = parse_args()
    state = SharedState()
    start_server(state, config.HOST, args.port)

    tracker = CameraTracker()
    detector = ObstacleDetector()
    vision_state: dict = {"locked_dict": None, "arena_normal": None, "camera_moving": False}

    marker_height_m = config.MARKER_HEIGHT_M
    view_idx = 0

    if not args.no_load_ref:
        loaded = detector.load_reference(args.ref)
        if loaded is not None:
            tracker.set_reference(loaded.gray, loaded.arena_mask, None)

    cv2.namedWindow(WIN_NAME, cv2.WINDOW_AUTOSIZE)
    print("[Main] Keys: [r] capture empty-maze ref | [c] clear ref | [v] cycle view | [[]/[]] height | [q] quit")

    last_frame_id = -1
    last_frame = None
    last_car = None
    last_result = None
    last_H = None
    cam_status = "NO_REF"
    cam_shift_px = 0.0

    try:
        while True:
            with state.lock:
                fid = state.frame_id
                frame = state.latest_frame.copy() if (state.latest_frame is not None and fid != last_frame_id) else None
                state.target_speeds = (0.0, 0.0)

            if frame is not None:
                last_frame_id = fid
                last_frame = frame
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                last_car = detect_car_from_aruco(frame, gray, vision_state, marker_height_m)

                if detector.ref is not None:
                    curr_arena = get_arena_mask_from_bgr(frame, last_car)
                    last_H, cam_shift_px, cam_status = tracker.update(gray, curr_arena, last_car)
                    vision_state["camera_moving"] = cam_status in ("TRK", "FAR", "LOST")
                    last_result = detector.detect(
                        frame,
                        last_car,
                        last_H,
                        cam_status,
                        build_debug=(VIEW_MODES[view_idx] == "DIFF_DEBUG"),
                    )
                else:
                    cam_status = "NO_REF"
                    cam_shift_px = 0.0
                    last_H = None
                    last_result = None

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
                cv2.imshow(WIN_NAME, canvas)
            else:
                time.sleep(0.01)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            elif key == ord("r") and last_frame is not None:
                ref = detector.capture_reference(last_frame, last_car)
                tracker.set_reference(ref.gray, ref.arena_mask, last_car)
                detector.save_reference(args.ref)
                last_result = None
                last_H = tracker.H_ref_to_curr.copy()
                cam_status = "OK"
            elif key == ord("c"):
                detector.clear_reference()
                tracker.reset()
                last_result = None
                last_H = None
                cam_status = "NO_REF"
            elif key == ord("v"):
                view_idx = (view_idx + 1) % len(VIEW_MODES)
                print(f"[Main] View mode -> {VIEW_MODES[view_idx]}")
            elif key == ord("["):
                marker_height_m = max(0.0, marker_height_m - 0.002)
                print(f"[Main] MARKER_HEIGHT_M -> {marker_height_m:.3f} m")
            elif key == ord("]"):
                marker_height_m = min(0.30, marker_height_m + 0.002)
                print(f"[Main] MARKER_HEIGHT_M -> {marker_height_m:.3f} m")
    except KeyboardInterrupt:
        pass
    finally:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
