import math

import cv2
import numpy as np

import config
from vision import CarInfo, compute_car_hull_pts, odd_int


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
    return math.sqrt(max(abs(j00 * j11 - j01 * j10), 1e-6))


def homography_is_valid(H: np.ndarray | None, w: int, h: int) -> bool:
    if H is None or H.shape != (3, 3) or not np.all(np.isfinite(H)) or abs(float(H[2, 2])) < 1e-8:
        return False
    Hn = H.astype(np.float64) / float(H[2, 2])
    corners = np.array(
        [[0.0, 0.0], [w - 1.0, 0.0], [w - 1.0, h - 1.0], [0.0, h - 1.0]],
        dtype=np.float64,
    )
    hom = (Hn @ np.hstack([corners, np.ones((4, 1), dtype=np.float64)]).T).T
    if np.any(hom[:, 2] <= 1e-3):
        return False
    pts = hom[:, :2] / hom[:, 2:3]
    if not np.all(np.isfinite(pts)):
        return False
    for i in range(4):
        a = pts[(i + 1) % 4] - pts[i]
        b = pts[(i + 2) % 4] - pts[(i + 1) % 4]
        if float(a[0] * b[1] - a[1] * b[0]) <= 0.0:
            return False
    for pt in np.vstack([corners, [[0.5 * w, 0.5 * h]]]):
        s = compute_homography_local_scale(Hn, pt)
        if s < config.HOMOGRAPHY_SCALE_MIN or s > config.HOMOGRAPHY_SCALE_MAX:
            return False
    return True


def build_background_feature_mask(
    shape: tuple[int, int],
    arena_mask: np.ndarray | None,
    car_info: CarInfo | None,
) -> np.ndarray:
    h, w = shape
    if arena_mask is not None and cv2.countNonZero(arena_mask) > 0:
        bg_mask = arena_mask.copy()
    else:
        bg_mask = np.full((h, w), 255, dtype=np.uint8)

    if car_info is not None:
        hull = compute_car_hull_pts(
            car_info,
            pad_px=max(2.0, 0.25 * float(car_info.radius_px)),
            base_scale=1.20,
        )
        cv2.fillConvexPoly(bg_mask, hull, 0)
        gc = car_info.ground_center
        shadow_r = max(1, int(math.ceil(2.3 * float(car_info.radius_px))))
        cv2.circle(bg_mask, (int(round(float(gc[0]))), int(round(float(gc[1])))), shadow_r, 0, -1)
    return bg_mask


class CameraTracker:
    """
    Tracks camera pan, zoom, shake, and tilt relative to a FROZEN empty-maze reference.
    Because the reference is never overwritten, obstacles placed mid-run never get baked in.
    """

    def __init__(self):
        self.orb = cv2.ORB_create(nfeatures=config.ORB_NFEATURES)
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
    def _extract_corners(gray: np.ndarray, bg_mask: np.ndarray, car_info: CarInfo | None):
        h, w = gray.shape
        min_dim = float(min(h, w))
        min_dist = max(4, int(round(0.012 * min_dim)))
        block_sz = odd_int(0.008 * min_dim, minimum=3)
        pts = cv2.goodFeaturesToTrack(
            gray,
            maxCorners=250,
            qualityLevel=0.01,
            minDistance=min_dist,
            mask=bg_mask,
            blockSize=block_sz,
        )
        if pts is None or len(pts) < config.MIN_LK_INLIERS + 4:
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

    def _compute_orb(self, gray: np.ndarray, bg_mask: np.ndarray, car_info: CarInfo | None):
        kp, des = self.orb.detectAndCompute(gray, bg_mask)
        if des is None or len(kp) < config.MIN_ORB_INLIERS:
            kp, des = self.orb.detectAndCompute(gray, build_background_feature_mask(gray.shape, None, car_info))
        return kp, des

    def set_reference(
        self,
        ref_gray: np.ndarray,
        arena_mask: np.ndarray | None,
        car_info: CarInfo | None,
    ):
        bg_mask = build_background_feature_mask(ref_gray.shape, arena_mask, car_info)
        pts = self._extract_corners(ref_gray, bg_mask, car_info)
        kp, des = self._compute_orb(ref_gray, bg_mask, car_info)
        self.ref_gray = ref_gray.copy()
        self.ref_pts = pts.reshape(-1, 2).astype(np.float32) if pts is not None else None
        self.ref_orb_kp = kp
        self.ref_orb_des = des
        self.prev_gray = ref_gray.copy()
        self.prev_pts = pts
        self.H_ref_to_curr = np.eye(3, dtype=np.float64)
        self.initialized = True

    @staticmethod
    def _corner_shift_px(H: np.ndarray, w: int, h: int) -> float:
        corners = np.array(
            [[0.0, 0.0], [w - 1.0, 0.0], [w - 1.0, h - 1.0], [0.0, h - 1.0]],
            dtype=np.float32,
        )
        return float(np.max(np.linalg.norm(warp_points_homography(corners, H) - corners, axis=1)))

    def _lk_homography(
        self,
        src_gray: np.ndarray,
        dst_gray: np.ndarray,
        src_pts: np.ndarray,
        bg_mask: np.ndarray,
        init_dst_pts: np.ndarray | None = None,
    ) -> np.ndarray | None:
        h, w = dst_gray.shape
        min_dim = float(min(h, w))
        lk_win = odd_int(0.032 * min_dim, minimum=15)
        fb_thresh = max(1.0, 0.002 * min_dim)
        reproj_thresh = max(2.0, 0.005 * min_dim)
        src_f = src_pts.reshape(-1, 1, 2).astype(np.float32)

        if init_dst_pts is not None:
            init_f = init_dst_pts.reshape(-1, 1, 2).astype(np.float32)
            fwd, st_f, _ = cv2.calcOpticalFlowPyrLK(
                src_gray, dst_gray, src_f, init_f.copy(),
                winSize=(lk_win, lk_win), maxLevel=3,
                criteria=self.lk_criteria, flags=cv2.OPTFLOW_USE_INITIAL_FLOW,
            )
            back, st_b, _ = cv2.calcOpticalFlowPyrLK(
                dst_gray, src_gray, fwd, src_f.copy(),
                winSize=(lk_win, lk_win), maxLevel=3,
                criteria=self.lk_criteria, flags=cv2.OPTFLOW_USE_INITIAL_FLOW,
            )
        else:
            fwd, st_f, _ = cv2.calcOpticalFlowPyrLK(
                src_gray, dst_gray, src_f, None,
                winSize=(lk_win, lk_win), maxLevel=3, criteria=self.lk_criteria,
            )
            back, st_b, _ = cv2.calcOpticalFlowPyrLK(
                dst_gray, src_gray, fwd, None,
                winSize=(lk_win, lk_win), maxLevel=3, criteria=self.lk_criteria,
            )

        if fwd is None or back is None:
            return None

        src_xy = src_f.reshape(-1, 2)
        dst_xy = fwd.reshape(-1, 2)
        fb_err = np.linalg.norm(src_xy - back.reshape(-1, 2), axis=1)
        valid = (
            (st_f.reshape(-1) == 1)
            & (st_b.reshape(-1) == 1)
            & (fb_err <= fb_thresh)
            & (dst_xy[:, 0] >= 0.0) & (dst_xy[:, 0] < float(w))
            & (dst_xy[:, 1] >= 0.0) & (dst_xy[:, 1] < float(h))
        )
        if not np.any(valid):
            return None

        xs = np.clip(np.round(dst_xy[valid, 0]).astype(np.int32), 0, w - 1)
        ys = np.clip(np.round(dst_xy[valid, 1]).astype(np.int32), 0, h - 1)
        bg_ok = bg_mask[ys, xs] > 0
        src_good = src_xy[valid][bg_ok]
        dst_good = dst_xy[valid][bg_ok]
        if len(src_good) < config.MIN_LK_INLIERS:
            return None

        H, inliers = cv2.findHomography(src_good, dst_good, cv2.RANSAC, reproj_thresh)
        if H is None or inliers is None:
            return None
        inlier_cnt = int(inliers.sum())
        if (
            inlier_cnt < config.MIN_LK_INLIERS
            or float(inlier_cnt) / float(len(src_good)) < config.HOMOGRAPHY_INLIER_RATIO_LK
            or not homography_is_valid(H, w, h)
        ):
            return None
        return H.astype(np.float64) / float(H[2, 2])

    def _orb_homography(
        self,
        curr_gray: np.ndarray,
        bg_mask: np.ndarray,
        car_info: CarInfo | None,
    ) -> np.ndarray | None:
        if self.ref_orb_des is None or self.ref_orb_kp is None:
            return None
        curr_kp, curr_des = self._compute_orb(curr_gray, bg_mask, car_info)
        if curr_des is None or len(curr_kp) < config.MIN_ORB_INLIERS:
            return None

        raw_matches = self.bf.knnMatch(self.ref_orb_des, curr_des, k=2)
        good = [
            m[0] for m in raw_matches
            if len(m) == 2 and m[0].distance < config.ORB_RATIO_TEST * m[1].distance
        ]
        if len(good) < config.MIN_ORB_INLIERS:
            return None

        h, w = curr_gray.shape
        src_pts = np.float32([self.ref_orb_kp[m.queryIdx].pt for m in good])
        dst_pts = np.float32([curr_kp[m.trainIdx].pt for m in good])
        H, inliers = cv2.findHomography(
            src_pts, dst_pts, cv2.RANSAC, max(2.0, 0.005 * float(min(h, w)))
        )
        if H is None or inliers is None:
            return None
        inlier_cnt = int(inliers.sum())
        if (
            inlier_cnt < config.MIN_ORB_INLIERS
            or float(inlier_cnt) / float(len(good)) < config.HOMOGRAPHY_INLIER_RATIO_ORB
            or not homography_is_valid(H, w, h)
        ):
            return None
        return H.astype(np.float64) / float(H[2, 2])

    def _refine_from_reference(
        self,
        curr_gray: np.ndarray,
        bg_mask: np.ndarray,
        pred_H: np.ndarray,
    ) -> np.ndarray | None:
        if self.ref_gray is None or self.ref_pts is None or len(self.ref_pts) < config.MIN_LK_INLIERS:
            return None
        h, w = curr_gray.shape
        pred = warp_points_homography(self.ref_pts, pred_H)
        in_b = (
            (pred[:, 0] >= 0.0) & (pred[:, 0] < float(w))
            & (pred[:, 1] >= 0.0) & (pred[:, 1] < float(h))
        )
        if int(np.sum(in_b)) < config.MIN_LK_INLIERS:
            return None
        xs = np.clip(np.round(pred[in_b, 0]).astype(np.int32), 0, w - 1)
        ys = np.clip(np.round(pred[in_b, 1]).astype(np.int32), 0, h - 1)
        idxs = np.where(in_b)[0][bg_mask[ys, xs] > 0]
        if idxs.size < config.MIN_LK_INLIERS:
            return None
        return self._lk_homography(
            self.ref_gray, curr_gray, self.ref_pts[idxs], bg_mask, init_dst_pts=pred[idxs]
        )

    def update(
        self,
        curr_gray: np.ndarray,
        arena_mask: np.ndarray | None,
        car_info: CarInfo | None,
    ):
        if not self.initialized:
            return None, 0.0, "NO_REF"

        h, w = curr_gray.shape
        if (
            self.ref_gray is None
            or self.ref_gray.shape != (h, w)
            or self.prev_gray is None
            or self.prev_gray.shape != (h, w)
        ):
            self.prev_gray = curr_gray.copy()
            self.prev_pts = self._extract_corners(
                curr_gray, build_background_feature_mask((h, w), arena_mask, car_info), car_info
            )
            return None, 0.0, "LOST"

        deadband_px = max(0.35, 0.0005 * float(min(h, w)))
        bg_mask = build_background_feature_mask((h, w), arena_mask, car_info)
        H_old_ref = self.H_ref_to_curr.copy()

        H_step = (
            self._lk_homography(self.prev_gray, curr_gray, self.prev_pts, bg_mask)
            if (self.prev_gray is not None and self.prev_pts is not None and len(self.prev_pts) >= config.MIN_LK_INLIERS)
            else None
        )

        H_new_ref = None
        used_orb = False
        if H_step is not None:
            pred_ref = H_step @ H_old_ref
            if homography_is_valid(pred_ref, w, h):
                pred_ref /= float(pred_ref[2, 2])
                H_fit = self._refine_from_reference(curr_gray, bg_mask, pred_ref)
                H_new_ref = H_fit if H_fit is not None else pred_ref

        if H_new_ref is None:
            H_orb = self._orb_homography(curr_gray, bg_mask, car_info)
            if H_orb is not None:
                H_new_ref = H_orb
                used_orb = True
                try:
                    H_step_orb = H_new_ref @ np.linalg.inv(H_old_ref)
                    H_step = H_step_orb / float(H_step_orb[2, 2]) if homography_is_valid(H_step_orb, w, h) else None
                except np.linalg.LinAlgError:
                    H_step = None

        self.prev_gray = curr_gray.copy()
        self.prev_pts = self._extract_corners(curr_gray, bg_mask, car_info)

        if H_new_ref is None:
            return None, 0.0, "LOST"

        shift_step_px = self._corner_shift_px(H_step, w, h) if H_step is not None else 0.0
        try:
            shift_delta_px = self._corner_shift_px(H_new_ref @ np.linalg.inv(H_old_ref), w, h)
        except np.linalg.LinAlgError:
            shift_delta_px = shift_step_px
        cam_shift_px = max(shift_step_px, shift_delta_px)

        self.H_ref_to_curr = H_new_ref
        if cam_shift_px < deadband_px and not used_orb:
            return self.H_ref_to_curr.copy(), cam_shift_px, "OK"

        status = "TRK"
        if self.ref_pts is not None and len(self.ref_pts) > 0:
            wr = warp_points_homography(self.ref_pts, self.H_ref_to_curr)
            in_view = (
                (wr[:, 0] >= 0.0) & (wr[:, 0] < float(w))
                & (wr[:, 1] >= 0.0) & (wr[:, 1] < float(h))
            )
            overlap = float(np.sum(in_view)) / float(len(self.ref_pts))
            sc = compute_homography_local_scale(
                self.H_ref_to_curr, np.array([0.5 * w, 0.5 * h], dtype=np.float32)
            )
            if (
                overlap < config.FAR_VIEW_MIN_OVERLAP
                or sc > config.FAR_VIEW_MAX_SCALE
                or sc < (1.0 / config.FAR_VIEW_MAX_SCALE)
            ):
                status = "FAR"

        return self.H_ref_to_curr.copy(), cam_shift_px, status
