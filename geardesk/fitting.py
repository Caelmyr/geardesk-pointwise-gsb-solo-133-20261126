from dataclasses import dataclass
from math import atan2, cos, degrees, sin

import numpy as np

from .errors import EvidenceError
from .geometry import Point
from .sampling import robust_sigma


@dataclass(frozen=True)
class CircleFit:
    center: Point
    radius: float
    errors: np.ndarray
    included: np.ndarray
    coordinates: np.ndarray

    @property
    def coverage(self):
        radians = np.sort(np.arctan2(self.errors_y, self.errors_x))
        gaps = np.diff(np.r_[radians, radians[0] + 2 * np.pi])
        return float(360 - np.degrees(np.max(gaps)))

    @property
    def errors_x(self):
        return self.coordinates[self.included, 0] - self.center.x

    @property
    def errors_y(self):
        return self.coordinates[self.included, 1] - self.center.y


def _circle_start(points):
    center = np.mean(points, axis=0)
    physical = points - center
    system = np.column_stack((2 * physical, np.ones(len(points))))
    rhs = np.sum(physical * physical, axis=1)
    fitted, _, rank, _ = np.linalg.lstsq(system, rhs, rcond=None)
    if rank < 3:
        raise EvidenceError("The visible edge does not support a stable circle.")
    radius = np.sqrt(max(0, fitted[2] + fitted[0] ** 2 + fitted[1] ** 2))
    if radius <= .5:
        raise EvidenceError("The measured circle is smaller than the image can support.")
    return np.r_[center + fitted[:2], radius]


def _refine_circle(parameters, points):
    delta = points - parameters[:2]
    distances = np.linalg.norm(delta, axis=1)
    distances = np.maximum(distances, .0001)
    residual = distances - parameters[2]
    jacobian = np.column_stack((-delta / distances[:, None], -np.ones(len(points))))
    update, _, rank, _ = np.linalg.lstsq(jacobian, residual, rcond=None)
    if rank < 3:
        raise EvidenceError("The measured points do not constrain a circle center.")
    return parameters - update


def fit_circle(points, reject=3.5, passes=4, minimum=8):
    source = np.asarray(points, dtype=float)
    valid = np.all(np.isfinite(source), axis=1)
    if np.count_nonzero(valid) < minimum:
        raise EvidenceError(f"At least {minimum} supported edge positions are needed.")
    parameters = _circle_start(source[valid])
    used = valid.copy()
    for _ in range(passes):
        refined = _refine_circle(parameters, source[used])
        if refined[2] <= .5 or not np.all(np.isfinite(refined)):
            raise EvidenceError("The fitted center moved outside a measurable circle.")
        parameters = refined
        errors = np.linalg.norm(source - parameters[:2], axis=1) - parameters[2]
        filtered = errors[used]
        threshold = max(.62, robust_sigma(filtered) * reject)
        selected = valid & (np.abs(errors - np.median(filtered)) <= threshold)
        if np.count_nonzero(selected) < minimum:
            break
        used = selected
    return CircleFit(
        Point(float(parameters[0]), float(parameters[1])), float(parameters[2]),
        np.linalg.norm(source - parameters[:2], axis=1) - parameters[2],
        used, source,
    )


def contour_points(center, angles, distances):
    theta = np.radians(angles)
    return np.column_stack((center.x + distances * np.cos(theta), center.y + distances * np.sin(theta)))


@dataclass(frozen=True)
class LineFit:
    center: Point
    direction: float
    along: np.ndarray
    residuals: np.ndarray
    included: np.ndarray

    def point(self, coordinate):
        return self.center.moved(coordinate * cos(self.direction), coordinate * sin(self.direction))

    @property
    def degrees(self):
        return degrees(self.direction) % 180


def fit_line(points, reject=3.8):
    source = np.asarray(points, dtype=float)
    valid = np.isfinite(source).all(axis=1)
    if np.count_nonzero(valid) < 5:
        raise EvidenceError("The edge requires five supported points for a line fit.")
    use = valid.copy()
    direction = np.asarray([1., 0.])
    for _ in range(4):
        center = np.mean(source[use], axis=0)
        centered = source - center
        _, singular, vectors = np.linalg.svd(centered[use], full_matrices=False)
        if singular[0] < .5:
            raise EvidenceError("The supported points span less than one pixel.")
        direction = vectors[0]
        if direction[0] < 0:
            direction = -direction
        residuals = centered @ np.asarray([-direction[1], direction[0]])
        limit = max(.4, reject * robust_sigma(residuals[use]))
        selected = valid & (np.abs(residuals) <= limit)
        if np.count_nonzero(selected) < 5 or np.array_equal(use, selected):
            break
        use = selected
    return LineFit(
        Point(float(center[0]), float(center[1])),
        atan2(float(direction[1]), float(direction[0])), centered @ direction, residuals, use,
    )


def polynomial_detrend(along, values, degree=1):
    valid = np.isfinite(along) & np.isfinite(values)
    if np.count_nonzero(valid) < max(6, degree + 2):
        raise EvidenceError("The profile has insufficient supported points to establish its datum.")
    mid = float(np.mean(along[valid]))
    scale = max(float(np.std(along[valid])), 0.0001)
    common = (along - mid) / scale
    coefficients = np.polynomial.polynomial.polyfit(common[valid], values[valid], degree)
    estimated = np.polynomial.polynomial.polyval(common, coefficients)
    estimated[~valid] = np.nan
    return estimated, values - estimated
