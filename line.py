import json
import heapq
import math
from dataclasses import asdict, dataclass
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np


@dataclass
class LineSegmentMetrics:
    segment_id: int
    start: Tuple[float, float]                  # (x1, y1) segment start in pixels
    end: Tuple[float, float]                    # (x2, y2) segment end in pixels
    center_px: Tuple[float, float]              # (xc, yc) arc-length midpoint of this segment
    arc_length_px: float                        # Segment length in pixels
    mean_signed_curvature: float                # Signed curvature kappa (1/px): + right, - left
    abs_curvature: float                        # |kappa| (1/px)
    radius_of_curvature_px: Optional[float]     # R = 1/|kappa| in pixels (None if straight)
    bend_direction: str                         # "RIGHT", "LEFT", or "STRAIGHT"


@dataclass
class WholeLineOutput:
    detected: bool
    start: Optional[Tuple[float, float]]                    # First endpoint of the whole line
    end: Optional[Tuple[float, float]]                      # Second endpoint of the whole line
    center_px: Optional[Tuple[float, float]]                # Arc-length midpoint (s = L/2) of whole line
    centroid_px: Optional[Tuple[float, float]]              # Geometric centroid of all centerline points
    total_arc_length_px: float                              # Total length of the entire curve
    mean_signed_curvature: float                            # Average signed curvature across whole line
    mean_abs_curvature: float                               # Average curvature magnitude across whole line
    max_abs_curvature: float                                # Peak curvature magnitude (sharpest bend)
    min_radius_of_curvature_px: Optional[float]             # Tightest turn radius in pixels
    center_curvature: float                                 # Signed curvature evaluated at center_px
    waypoints: List[Tuple[float, float]]                    # Ordered centerline points end-to-end
    segments: List[LineSegmentMetrics]                      # Ordered sub-segments with center & curvature

    def to_dict(self) -> Dict:
        return asdict(self)


class WholeLineCurvatureDetector:
    def __init__(
        self,
        aruco_dict_type: int = cv2.aruco.DICT_4X4_50,
        target_marker_id: int = 0,
        car_mask_scale: float = 2.2,
        camera_tilt_y_offset_scale: float = 0.45,
        resample_step_px: float = 5.0,
        segment_length_px: float = 65.0,
        straight_curvature_thresh: float = 0.0025,
    ):
        self.target_marker_id = target_marker_id
        self.car_mask_scale = car_mask_scale
        self.camera_tilt_y_offset_scale = camera_tilt_y_offset_scale
        self.resample_step_px = resample_step_px
        self.segment_length_px = segment_length_px
        self.straight_curvature_thresh = straight_curvature_thresh

        aruco_dict = cv2.aruco.getPredefinedDictionary(aruco_dict_type)
        aruco_params = cv2.aruco.DetectorParameters()
        self.detector = cv2.aruco.ArucoDetector(aruco_dict, aruco_params)

    def _detect_car_mask_circle(
        self, gray: np.ndarray
    ) -> Optional[Tuple[Tuple[int, int], int]]:
        corners_list, ids, _ = self.detector.detectMarkers(gray)
        if ids is None:
            return None

        matches = np.where(ids.flatten() == self.target_marker_id)[0]
        if len(matches) == 0:
            return None

        c = corners_list[matches[0]][0]
        center = np.mean(c, axis=0)
        marker_size = float(np.linalg.norm(c[1] - c[0]))

        mask_cx = int(round(center[0]))
        mask_cy = int(round(center[1] + marker_size * self.camera_tilt_y_offset_scale))
        mask_radius = int(round(marker_size * self.car_mask_scale))
        return (mask_cx, mask_cy), mask_radius

    def segment_black_line(
        self, frame: np.ndarray, car_mask: Optional[Tuple[Tuple[int, int], int]]
    ) -> np.ndarray:
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        sat = hsv[:, :, 1]
        val = hsv[:, :, 2]

        # 1. Isolate the white paper sheet
        white_candidates = ((val > 140) & (sat < 65)).astype(np.uint8) * 255
        white_candidates = cv2.morphologyEx(
            white_candidates, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8)
        )

        contours, _ = cv2.findContours(
            white_candidates, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        paper_mask = np.zeros_like(gray)
        if contours:
            largest_paper = max(contours, key=cv2.contourArea)
            cv2.drawContours(paper_mask, [largest_paper], -1, 255, thickness=cv2.FILLED)
            paper_mask = cv2.erode(paper_mask, np.ones((15, 15), np.uint8), iterations=1)
        else:
            paper_mask[:] = 255

        # 2. Extract dark, low-saturation black line pixels inside the paper
        dark_neutral = ((gray < 105) & (sat < 65)).astype(np.uint8) * 255
        binary = cv2.bitwise_and(dark_neutral, paper_mask)
        binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        # Close internal pinholes so thinning produces a single clean centerline
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))

        # 3. Mask out the car
        if car_mask is not None:
            cv2.circle(binary, car_mask[0], car_mask[1], 0, thickness=-1)

        # 4. Keep the largest connected line component
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary)
        clean_binary = np.zeros_like(binary)
        if num_labels > 1:
            areas = stats[1:, cv2.CC_STAT_AREA]
            best_label = int(np.argmax(areas)) + 1
            if stats[best_label, cv2.CC_STAT_AREA] >= 150:
                clean_binary[labels == best_label] = 255

        return clean_binary

    @staticmethod
    def _zhang_suen_thinning(binary: np.ndarray) -> np.ndarray:
        """
        Reduces the thick black tape to a 1-pixel-wide topological skeleton
        using Zhang-Suen thinning in pure NumPy/OpenCV.
        """
        ys, xs = np.where(binary > 0)
        if len(xs) == 0:
            return np.zeros_like(binary)

        x_min, x_max = int(xs.min()), int(xs.max())
        y_min, y_max = int(ys.min()), int(ys.max())

        # Pad by 2 pixels so neighborhood slicing never hits array boundaries
        crop = (binary[y_min : y_max + 1, x_min : x_max + 1] > 0).astype(np.uint8)
        img = np.pad(crop, 2, mode="constant", constant_values=0)

        while True:
            changed = False
            for step in (0, 1):
                p2 = img[:-2, 1:-1]
                p3 = img[:-2, 2:]
                p4 = img[1:-1, 2:]
                p5 = img[2:, 2:]
                p6 = img[2:, 1:-1]
                p7 = img[2:, :-2]
                p8 = img[1:-1, :-2]
                p9 = img[:-2, :-2]

                neighbors = p2 + p3 + p4 + p5 + p6 + p7 + p8 + p9
                transitions = (
                    ((p2 == 0) & (p3 == 1)).astype(np.uint8)
                    + ((p3 == 0) & (p4 == 1)).astype(np.uint8)
                    + ((p4 == 0) & (p5 == 1)).astype(np.uint8)
                    + ((p5 == 0) & (p6 == 1)).astype(np.uint8)
                    + ((p6 == 0) & (p7 == 1)).astype(np.uint8)
                    + ((p7 == 0) & (p8 == 1)).astype(np.uint8)
                    + ((p8 == 0) & (p9 == 1)).astype(np.uint8)
                    + ((p9 == 0) & (p2 == 1)).astype(np.uint8)
                )

                if step == 0:
                    cond3 = (p2 * p4 * p6) == 0
                    cond4 = (p4 * p6 * p8) == 0
                else:
                    cond3 = (p2 * p4 * p8) == 0
                    cond4 = (p2 * p6 * p8) == 0

                mask = (
                    (img[1:-1, 1:-1] == 1)
                    & (neighbors >= 2)
                    & (neighbors <= 6)
                    & (transitions == 1)
                    & cond3
                    & cond4
                )

                if np.any(mask):
                    img[1:-1, 1:-1][mask] = 0
                    changed = True

            if not changed:
                break

        skeleton = np.zeros_like(binary)
        skeleton[y_min : y_max + 1, x_min : x_max + 1] = img[2:-2, 2:-2] * 255
        return skeleton

    def trace_whole_centerline(self, binary_line: np.ndarray) -> Optional[np.ndarray]:
        """
        Thins the binary line to a 1-pixel skeleton and extracts the exact
        end-to-end centerline path using two-pass Dijkstra graph diameter.
        """
        skeleton = self._zhang_suen_thinning(binary_line)
        ys, xs = np.where(skeleton > 0)
        n = len(xs)
        if n < 10:
            return None

        coord_to_idx = {(int(xs[i]), int(ys[i])): i for i in range(n)}
        adj: List[List[Tuple[int, float]]] = [[] for _ in range(n)]

        offsets = [
            (-1, -1, math.sqrt(2.0)),
            (0, -1, 1.0),
            (1, -1, math.sqrt(2.0)),
            (-1, 0, 1.0),
            (1, 0, 1.0),
            (-1, 1, math.sqrt(2.0)),
            (0, 1, 1.0),
            (1, 1, math.sqrt(2.0)),
        ]

        for i in range(n):
            x, y = int(xs[i]), int(ys[i])
            for dx, dy, w in offsets:
                nb = coord_to_idx.get((x + dx, y + dy))
                if nb is not None:
                    adj[i].append((nb, w))

        def dijkstra(source: int) -> Tuple[int, List[int]]:
            dist = [float("inf")] * n
            parent = [-1] * n
            dist[source] = 0.0
            heap: List[Tuple[float, int]] = [(0.0, source)]

            while heap:
                d, u = heapq.heappop(heap)
                if d > dist[u]:
                    continue
                for v, w in adj[u]:
                    nd = d + w
                    if nd < dist[v]:
                        dist[v] = nd
                        parent[v] = u
                        heapq.heappush(heap, (nd, v))

            farthest = source
            max_d = -1.0
            for idx, d in enumerate(dist):
                if d < float("inf") and d > max_d:
                    max_d = d
                    farthest = idx
            return farthest, parent

        # Pass 1: find one true endpoint of the curve
        end_a, _ = dijkstra(0)
        # Pass 2: walk shortest skeleton path to the opposite true endpoint
        end_b, parent = dijkstra(end_a)

        path_indices: List[int] = []
        curr = end_b
        while curr != -1:
            path_indices.append(curr)
            curr = parent[curr]
        path_indices.reverse()

        if len(path_indices) < 6:
            return None

        return np.array([[xs[i], ys[i]] for i in path_indices], dtype=np.float32)

    def _resample_and_smooth(self, raw_pts: np.ndarray) -> Tuple[np.ndarray, float]:
        diffs = np.diff(raw_pts, axis=0)
        seg_lens = np.linalg.norm(diffs, axis=1)
        cum_s = np.concatenate(([0.0], np.cumsum(seg_lens)))
        total_len = float(cum_s[-1])

        num_samples = max(6, int(round(total_len / self.resample_step_px)) + 1)
        s_uniform = np.linspace(0.0, total_len, num_samples)

        x_uni = np.interp(s_uniform, cum_s, raw_pts[:, 0])
        y_uni = np.interp(s_uniform, cum_s, raw_pts[:, 1])

        # 13-tap Gaussian smoothing (sigma ~ 2.5 samples = ~12.5 px) to eliminate pixel quantization
        half_win = 6
        if num_samples >= 2 * half_win + 3:
            t = np.arange(-half_win, half_win + 1, dtype=np.float32)
            kernel = np.exp(-0.5 * (t / 2.5) ** 2)
            kernel /= np.sum(kernel)

            x_pad = np.pad(x_uni, half_win, mode="edge")
            y_pad = np.pad(y_uni, half_win, mode="edge")
            x_smooth = np.convolve(x_pad, kernel, mode="valid")
            y_smooth = np.convolve(y_pad, kernel, mode="valid")

            # Keep true endpoints pinned
            x_smooth[0], y_smooth[0] = x_uni[0], y_uni[0]
            x_smooth[-1], y_smooth[-1] = x_uni[-1], y_uni[-1]
        else:
            x_smooth, y_smooth = x_uni, y_uni

        ds = total_len / max(num_samples - 1, 1)
        return np.column_stack((x_smooth, y_smooth)), ds

    @staticmethod
    def _compute_curvature_profile(pts: np.ndarray, ds: float) -> np.ndarray:
        """
        Computes signed curvature kappa = (x'y'' - y'x'') / (x'^2 + y'^2)^(3/2)
        along uniformly sampled arc-length points.
        """
        x = pts[:, 0]
        y = pts[:, 1]

        dx = np.gradient(x, ds)
        dy = np.gradient(y, ds)
        ddx = np.gradient(dx, ds)
        ddy = np.gradient(dy, ds)

        denom = np.power(dx * dx + dy * dy, 1.5)
        kappa = np.where(denom > 1e-8, (dx * ddy - dy * ddx) / denom, 0.0)
        return kappa

    def analyze_whole_line(self, frame: np.ndarray) -> Tuple[WholeLineOutput, np.ndarray]:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        car_mask = self._detect_car_mask_circle(gray)
        binary_line = self.segment_black_line(frame, car_mask)

        raw_pts = self.trace_whole_centerline(binary_line)
        if raw_pts is None:
            empty = WholeLineOutput(
                detected=False,
                start=None,
                end=None,
                center_px=None,
                centroid_px=None,
                total_arc_length_px=0.0,
                mean_signed_curvature=0.0,
                mean_abs_curvature=0.0,
                max_abs_curvature=0.0,
                min_radius_of_curvature_px=None,
                center_curvature=0.0,
                waypoints=[],
                segments=[],
            )
            return empty, self.render_output_image(frame, empty, car_mask)

        pts, ds = self._resample_and_smooth(raw_pts)
        kappa = self._compute_curvature_profile(pts, ds)

        step_lens = np.linalg.norm(np.diff(pts, axis=0), axis=1)
        cum_s = np.concatenate(([0.0], np.cumsum(step_lens)))
        total_len = float(cum_s[-1])

        mid_s = total_len / 2.0
        center_x = float(np.interp(mid_s, cum_s, pts[:, 0]))
        center_y = float(np.interp(mid_s, cum_s, pts[:, 1]))
        center_kappa = float(np.interp(mid_s, cum_s, kappa))
        centroid = np.mean(pts, axis=0)

        abs_kappa = np.abs(kappa)
        mean_signed_k = float(np.mean(kappa))
        mean_abs_k = float(np.mean(abs_kappa))
        max_abs_k = float(np.max(abs_kappa))
        min_radius = (
            round(1.0 / max_abs_k, 2)
            if max_abs_k > self.straight_curvature_thresh
            else None
        )

        num_segments = max(1, int(round(total_len / self.segment_length_px)))
        seg_edges = np.linspace(0.0, total_len, num_segments + 1)
        segments: List[LineSegmentMetrics] = []

        for seg_idx in range(num_segments):
            s0, s1 = float(seg_edges[seg_idx]), float(seg_edges[seg_idx + 1])
            s_mid = 0.5 * (s0 + s1)

            p_start = (
                round(float(np.interp(s0, cum_s, pts[:, 0])), 2),
                round(float(np.interp(s0, cum_s, pts[:, 1])), 2),
            )
            p_end = (
                round(float(np.interp(s1, cum_s, pts[:, 0])), 2),
                round(float(np.interp(s1, cum_s, pts[:, 1])), 2),
            )
            p_center = (
                round(float(np.interp(s_mid, cum_s, pts[:, 0])), 2),
                round(float(np.interp(s_mid, cum_s, pts[:, 1])), 2),
            )

            in_seg = (cum_s >= s0) & (cum_s <= s1)
            seg_k = (
                kappa[in_seg]
                if np.any(in_seg)
                else np.array([np.interp(s_mid, cum_s, kappa)])
            )

            seg_mean_k = float(np.mean(seg_k))
            seg_abs_k = float(np.mean(np.abs(seg_k)))
            seg_radius = (
                round(1.0 / seg_abs_k, 2)
                if seg_abs_k > self.straight_curvature_thresh
                else None
            )

            if abs(seg_mean_k) <= self.straight_curvature_thresh:
                bend_dir = "STRAIGHT"
            elif seg_mean_k > 0:
                bend_dir = "RIGHT"
            else:
                bend_dir = "LEFT"

            segments.append(
                LineSegmentMetrics(
                    segment_id=seg_idx + 1,
                    start=p_start,
                    end=p_end,
                    center_px=p_center,
                    arc_length_px=round(s1 - s0, 2),
                    mean_signed_curvature=round(seg_mean_k, 5),
                    abs_curvature=round(seg_abs_k, 5),
                    radius_of_curvature_px=seg_radius,
                    bend_direction=bend_dir,
                )
            )

        waypoints_rounded = [(round(float(p[0]), 2), round(float(p[1]), 2)) for p in pts]

        output = WholeLineOutput(
            detected=True,
            start=waypoints_rounded[0],
            end=waypoints_rounded[-1],
            center_px=(round(center_x, 2), round(center_y, 2)),
            centroid_px=(round(float(centroid[0]), 2), round(float(centroid[1]), 2)),
            total_arc_length_px=round(total_len, 2),
            mean_signed_curvature=round(mean_signed_k, 5),
            mean_abs_curvature=round(mean_abs_k, 5),
            max_abs_curvature=round(max_abs_k, 5),
            min_radius_of_curvature_px=min_radius,
            center_curvature=round(center_kappa, 5),
            waypoints=waypoints_rounded,
            segments=segments,
        )

        annotated = self.render_output_image(frame, output, car_mask, pts, kappa)
        return output, annotated

    def render_output_image(
        self,
        frame: np.ndarray,
        output: WholeLineOutput,
        car_mask: Optional[Tuple[Tuple[int, int], int]] = None,
        pts: Optional[np.ndarray] = None,
        kappa: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        canvas = frame.copy()

        if car_mask is not None:
            cv2.circle(canvas, car_mask[0], car_mask[1], (180, 180, 180), 1)

        if output.detected and pts is not None and kappa is not None:
            max_k = max(float(np.max(np.abs(kappa))), 0.02)
            for i in range(len(pts) - 1):
                norm_k = min(abs(float(kappa[i])) / max_k, 1.0)
                color = (0, int(round(230 * (1.0 - norm_k))), int(round(255 * norm_k)))
                p1 = tuple(np.round(pts[i]).astype(int))
                p2 = tuple(np.round(pts[i + 1]).astype(int))
                cv2.line(canvas, p1, p2, color, 4, cv2.LINE_AA)

            for seg in output.segments:
                c_int = tuple(np.round(seg.center_px).astype(int))
                cv2.circle(canvas, c_int, 4, (255, 255, 0), -1)
                cv2.putText(
                    canvas,
                    f"C{seg.segment_id}",
                    (c_int[0] + 6, c_int[1] - 4),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.42,
                    (255, 255, 0),
                    1,
                    cv2.LINE_AA,
                )

            s_int = tuple(np.round(output.start).astype(int))
            e_int = tuple(np.round(output.end).astype(int))
            mid_int = tuple(np.round(output.center_px).astype(int))

            cv2.circle(canvas, s_int, 6, (255, 180, 0), -1)
            cv2.putText(
                canvas, "Start", (s_int[0] + 8, s_int[1]),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 180, 0), 2,
            )

            cv2.circle(canvas, e_int, 6, (255, 0, 255), -1)
            cv2.putText(
                canvas, "End", (e_int[0] + 8, e_int[1]),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 255), 2,
            )

            cv2.circle(canvas, mid_int, 7, (0, 255, 255), -1)
            cv2.circle(canvas, mid_int, 10, (0, 0, 0), 1)
            cv2.putText(
                canvas,
                "Line Center",
                (mid_int[0] + 10, mid_int[1] + 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.52,
                (0, 255, 255),
                2,
            )

        if output.detected:
            r_str = (
                f"{output.min_radius_of_curvature_px:.1f} px"
                if output.min_radius_of_curvature_px is not None
                else "inf (straight)"
            )
            lines = [
                f"Whole Line Len   : {output.total_arc_length_px:.1f} px ({len(output.segments)} segments)",
                f"Line Center      : {output.center_px} px (kappa: {output.center_curvature:+.5f} 1/px)",
                f"Mean / Max Curv  : {output.mean_abs_curvature:.5f} / {output.max_abs_curvature:.5f} 1/px",
                f"Min Turn Radius  : {r_str}",
            ]
        else:
            lines = ["Whole Line       : NOT DETECTED"]

        overlay = canvas.copy()
        cv2.rectangle(overlay, (10, 10), (540, 122), (20, 20, 20), -1)
        cv2.addWeighted(overlay, 0.75, canvas, 0.25, 0, canvas)

        for idx, text in enumerate(lines):
            y_pos = 32 + idx * 24
            color = (0, 255, 255) if idx == 1 else (255, 255, 255)
            cv2.putText(
                canvas, text, (20, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.50, color, 1, cv2.LINE_AA
            )

        return canvas


def run_whole_line_analysis(
    input_image_path: str,
    output_image_path: str = "whole_line_curvature.png",
    show_window: bool = True,
) -> WholeLineOutput:
    frame = cv2.imread(input_image_path)
    if frame is None:
        raise FileNotFoundError(f"Could not read input image: {input_image_path}")

    detector = WholeLineCurvatureDetector(
        aruco_dict_type=cv2.aruco.DICT_4X4_50,
        target_marker_id=0,
        segment_length_px=65.0,
    )

    result, output_image = detector.analyze_whole_line(frame)

    cv2.imwrite(output_image_path, output_image)
    print(f"Saved whole-line output image to: {output_image_path}")

    report = result.to_dict()
    report["waypoint_count"] = len(report.pop("waypoints"))
    print(json.dumps(report, indent=2))

    if show_window:
        cv2.imshow("Whole Line Curvature & Segment Centers", output_image)
        cv2.waitKey(0)
        cv2.destroyAllWindows()

    return result


if __name__ == "__main__":
    run_whole_line_analysis(
        input_image_path="track_frame.jpg",
        output_image_path="whole_line_curvature.png",
        show_window=True,
    )
