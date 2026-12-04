"""Bottle cap observations; camera/board transforms and lengths use centimetres.

No hardware access. A detection box is a search region, never a metric grasp point.
"""
import cv2
import numpy as np


class BottleError(RuntimeError):
    def __init__(self, stage, code, reason, **details):
        self.stage, self.code, self.details, self.reason = stage, code, details, reason
        super().__init__(f'【{stage}】{reason}；错误编号={code}；详情={details}')

    def as_dict(self):
        return dict(stage=self.stage, code=self.code, message=self.reason, details=self.details)


def cap_candidates(image, bounds):
    """Find cap edge contours inside the YOLO ROI, independent of cap colour.

    Image thresholds select features, not execution gates. Retain ranked alternatives.
    """
    h, w = image.shape[:2]
    x1, y1, x2, y2 = np.asarray(bounds, float)
    pad = .12 * max(x2-x1, y2-y1)
    x1, y1 = np.maximum([0, 0], np.floor([x1-pad, y1-pad])).astype(int)
    x2, y2 = np.minimum([w, h], np.ceil([x2+pad, y2+pad])).astype(int)
    roi = image[y1:y2, x1:x2]
    if roi.size == 0:
        raise BottleError('瓶盖拟合', 'empty_roi', '检测框在图像外', bounds=list(bounds))
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    smooth=cv2.GaussianBlur(gray,(3,3),0)
    enhanced=cv2.createCLAHE(clipLimit=2.,tileGridSize=(4,4)).apply(smooth)
    # Gradients locate boundaries; neither a hue nor a bright/white interior
    # determines whether this is a bottle. Identity belongs to YOLO alone.
    masks=[cv2.Canny(sample,low,high) for sample in (smooth,enhanced)
           for low,high in ((15,45),(40,120),(80,200))]
    candidates = []
    for mask in masks:
        contours, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
        for contour in contours:
            if len(contour) < 5 or abs(cv2.contourArea(contour)) < 20:
                continue
            ellipse = cv2.fitEllipse(contour)
            (cx, cy), (a, b), angle = ellipse
            if min(a, b) < 4 or max(a, b) > 2*max(roi.shape[:2]):
                continue
            points = contour.reshape(-1, 2).astype(float) + [x1, y1]
            # No requirement that all four sides of the cap be visible.
            if not (bounds[0] <= cx+x1 <= bounds[2] and bounds[1] <= cy+y1 <= bounds[3]):
                continue
            q = (contour.reshape(-1, 2)-[cx, cy])
            theta = np.radians(angle)
            rotation = np.array([[np.cos(theta), np.sin(theta)], [-np.sin(theta), np.cos(theta)]])
            local = q @ rotation.T / np.array([a/2, b/2])
            residual = float(np.median(abs(np.linalg.norm(local, axis=1)-1)))
            inside = np.all((points >= np.asarray(bounds[:2])) & (points <= np.asarray(bounds[2:])), axis=1)
            oversized = max(0., max(a,b)/max(bounds[2]-bounds[0],bounds[3]-bounds[1])-1.)
            expected_cap_span = (32/38)*min(bounds[2]-bounds[0],bounds[3]-bounds[1])
            size_rank = abs(np.log(max(a,b)/max(1.,expected_cap_span)))
            # Penalize the board/label contours surrounding the bottle. This is
            # ranking evidence, not an extra grasp acceptance threshold.
            score = (residual + .1*cy/max(1, roi.shape[0]) - .03*np.log(max(1, a*b))
                     + 2*(1-float(inside.mean())) + 2*oversized + .8*size_rank)
            candidates.append(dict(points_px=points.tolist(), center_px=[cx+x1, cy+y1],
                                   axes_px=[a, b], angle_deg=angle, image_score=score))
    candidates.sort(key=lambda c: c['image_score'])
    if not candidates:
        raise BottleError('瓶盖拟合', 'no_cap_contour',
                          '已找到药瓶，但瓶盖轮廓不足以拟合；检查反光、模糊或夹爪遮挡', bounds=list(bounds))
    return candidates


def rays_at_height(pixels, K, D, T_board_camera, height_cm):
    """Board +Z points down, matching the existing grasp coordinate convention."""
    uv = cv2.undistortPoints(np.asarray(pixels, float).reshape(-1, 1, 2), K, D).reshape(-1, 2)
    rays = np.column_stack((uv, np.ones(len(uv)))) @ T_board_camera[:3, :3].T
    origin = T_board_camera[:3, 3]
    valid = abs(rays[:, 2]) > 1e-9
    scale = np.zeros(len(rays))
    scale[valid] = (-height_cm-origin[2])/rays[valid, 2]
    valid &= scale > 0
    return origin+rays[valid]*scale[valid, None]


def fit_known_circle(points, radius, seed=None):
    """Robust known-radius fit in the cap plane (not image ellipse centre)."""
    xy = np.asarray(points, float)[:, :2]
    if len(xy) < 3:
        raise BottleError('空间定位', 'ray_plane_failed', '瓶盖像素射线无法与盖顶平面形成有效交点')
    A = np.column_stack((2*xy, np.ones(len(xy))))
    c = np.linalg.lstsq(A, np.sum(xy*xy, axis=1), rcond=None)[0][:2]
    starts = [c] if seed is None else [c, np.asarray(seed, float)[:2]]
    fits = []
    for center in starts:
        center = center.copy()
        for _ in range(30):
            delta = center-xy
            distance = np.maximum(np.linalg.norm(delta, axis=1), 1e-9)
            residual = distance-radius
            scale = max(.02, float(np.median(abs(residual))))
            weights = np.minimum(1., scale/np.maximum(abs(residual), 1e-9))
            J = delta/distance[:, None]
            step = np.linalg.lstsq(J*weights[:, None], -residual*weights, rcond=None)[0]
            center += step
            if np.linalg.norm(step) < 1e-6:
                break
        error = float(np.median(abs(np.linalg.norm(xy-center, axis=1)-radius)))
        fits.append((error, center))
    return min(fits, key=lambda p:p[0])


def locate_bottle(image, bounds, K, D, T_board_camera, profile, previous_xy=None):
    choices = []
    rejected = []
    for candidate in cap_candidates(image, bounds):
        points = rays_at_height(candidate['points_px'], K, D, T_board_camera, profile['height_cm'])
        try:
            error, center = fit_known_circle(points, profile['cap_diameter_cm']/2, previous_xy)
        except (BottleError, np.linalg.LinAlgError) as exc:
            rejected.append(str(exc)); continue
        prior = 0 if previous_xy is None else np.linalg.norm(center-np.asarray(previous_xy)[:2])
        score = error + .03*candidate['image_score'] + .15*prior
        choices.append((float(score), dict(candidate, axis_board_xy_cm=center.tolist(),
                                          radial_residual_cm=error, score=float(score))))
    if not choices:
        raise BottleError('空间定位', 'no_metric_cap', '所有瓶盖轮廓均无法恢复空间位置', rejected=rejected)
    choices.sort(key=lambda p:p[0])
    best = choices[0][1]
    # Tied scores are ranked, never an automatic rejection.
    return dict(selected=best, candidates=[v for _,v in choices],
                cap_height_cm=profile['height_cm'], pose_source='cap_plane_known_radius')
