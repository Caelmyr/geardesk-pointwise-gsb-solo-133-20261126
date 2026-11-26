from dataclasses import dataclass
from math import atan2, cos, degrees, sin

import numpy as np

from .errors import EvidenceError
from .fitting import contour_points
from .geometry import Point
from .outline import bore_trace
from .results import Result, dot, line, scalar, trace
from .sampling import digest, formatted_series, robust_sigma


@dataclass(frozen=True)
class ViewedCircle:
    center: Point
    major: float
    minor: float
    direction: float
    residual: np.ndarray
    included: np.ndarray

    @property
    def ratio(self):
        return self.minor / self.major

    @property
    def tilt(self):
        return float(np.degrees(np.arccos(np.clip(self.ratio, 0, 1))))

    def points(self, theta):
        phase = np.asarray(theta)
        lead = self.major * np.cos(phase)
        follow = self.minor * np.sin(phase)
        x = self.center.x + lead * cos(self.direction) - follow * sin(self.direction)
        y = self.center.y + lead * sin(self.direction) + follow * cos(self.direction)
        return np.column_stack((x, y))

    def project(self, points):
        dx, dy = points[:, 0] - self.center.x, points[:, 1] - self.center.y
        along = dx * cos(self.direction) + dy * sin(self.direction)
        across = -dx * sin(self.direction) + dy * cos(self.direction)
        return along, across


def _ellipse(points, selected):
    center = np.mean(points[selected], axis=0)
    centered = points[selected] - center
    size = max(1.0, float(np.sqrt(np.mean(np.sum(centered ** 2, axis=1)))))
    xy = (points[selected] - center) / size
    x, y = xy[:, 0], xy[:, 1]
    design = np.column_stack((x ** 2, 2 * x * y, y ** 2, x, y))
    coefficients, _, rank, singular = np.linalg.lstsq(design, np.ones(len(x)), rcond=None)
    if rank < 5 or singular[-1] / singular[0] < .024:
        raise EvidenceError("A wider arc is required to distinguish tilt from position.")
    xx, xy, yy, dx, dy = coefficients
    quadratic = np.asarray([[xx, xy], [xy, yy]])
    values, vectors = np.linalg.eigh(quadratic)
    if values[0] <= 0:
        raise EvidenceError("The selected arc does not constrain an ellipse.")
    recentered = np.linalg.solve(2 * quadratic, -np.asarray([dx, dy]))
    scale = 1 + recentered @ quadratic @ recentered
    radii = size * np.sqrt(scale / values)
    direction = atan2(vectors[1, 0], vectors[0, 0])
    anchor = Point(*(center + size * recentered))
    return anchor, float(radii[0]), float(radii[1]), direction


def apparent_ellipse(points):
    finite = np.isfinite(points).all(axis=1)
    if np.count_nonzero(finite) < 28:
        raise EvidenceError("A camera squareness check requires at least 28 measured bore-edge positions.")
    selected = finite.copy()
    for attempt in range(4):
        center, major, minor, direction = _ellipse(points, selected)
        if minor / major < .32:
            raise EvidenceError("The visible opening is too foreshortened for this optical check.")
        face = ViewedCircle(center, major, minor, direction, None, selected)
        sx, sy = face.project(points)
        errors = np.sqrt((sx / major) ** 2 + (sy / minor) ** 2) - 1
        error_px = errors * np.sqrt(minor * major)
        confidence = max(.55, robust_sigma(error_px[selected]) * 3.5)
        next_mask = finite & (np.abs(error_px) <= confidence)
        if np.count_nonzero(next_mask) < 28 or np.array_equal(selected, next_mask) or attempt == 3:
            break
        selected = next_mask
    return ViewedCircle(center, major, minor, direction, error_px, selected)


def square_report(picture, setup, options):
    radial, radii, _ = bore_trace(picture, setup, options)
    points = contour_points(radial.center, radial.angles, radii)
    face = apparent_ellipse(points)
    output = Result("square", "Camera squareness", setup.box)
    limit = options.number("tilt_limit", 10, 1, 50)
    heading = degrees(face.direction) % 180
    output.metric("Apparent tilt", scalar(face.tilt, 3), "°", "amber" if face.tilt > limit else "mint")
    output.metric("Major diameter", scalar(face.major * 2), "px")
    output.metric("Minor diameter", scalar(face.minor * 2), "px")
    output.metric("Major direction", scalar(heading, 3), "°")
    output.metric("Fit error", digest(face.residual[face.included])["rms"], "px")
    output.overlays.append(line(face.points(np.linspace(0, 2 * np.pi, 144)), "Observed ellipse", "mint"))
    for angles, label, tone in (([0, 180], "Major axis", "amber"), ([90, 270], "Minor axis", "violet")):
        locations = face.points(np.radians(angles))
        output.overlays.append(line(locations, label, tone))
        for i, (x, y) in enumerate(locations, start=1):
            output.rows.append({"Evidence": f"{label} {i}", "Original X": scalar(x), "Original Y": scalar(y)})
    output.overlays.append(dot(face.center.x, face.center.y, "Optical center"))
    output.traces.append(trace("Shape residual", formatted_series(radial.angles, face.residual), "amber", "px"))
    output.note("Apparent tilt assumes the reference opening really is round. It is an optical setup check.")
    return output


def corrected_span_report(picture, setup, options):
    radial, radii, _ = bore_trace(picture, setup, options)
    face = apparent_ellipse(contour_points(radial.center, radial.angles, radii))
    a, b = setup.section()
    original = np.asarray([[a.x, a.y], [b.x, b.y]])
    along, cross = face.project(original)
    physical_span = float(np.hypot(along[1] - along[0], (cross[1] - cross[0]) / face.ratio))
    screen_span = a.distance(b)
    ruler_a, ruler_b = setup.scale.start, setup.scale.end
    x, y = face.project(np.asarray([[ruler_a.x, ruler_a.y], [ruler_b.x, ruler_b.y]]))
    rig_span = float(np.hypot(x[1] - x[0], (y[1] - y[0]) / face.ratio))
    if setup.scale.millimeters > 0 and rig_span < 2:
        raise EvidenceError("Provide two separate reference marks to calibrate the corrected plane.")
    mm = physical_span * setup.scale.millimeters / rig_span if setup.scale.millimeters else None
    result = Result("flatspan", "Face-plane span", setup.box)
    result.metric("Corrected span", scalar(physical_span), "px")
    result.metric("Corrected span", scalar(mm), "mm")
    result.metric("Direct span", scalar(screen_span), "px")
    result.metric("Tilt adjustment", scalar((physical_span / screen_span - 1) * 100, 3), "%")
    result.metric("Apparent tilt", scalar(face.tilt, 3), "°")
    for arrangement, points, direct, corrected in (
        ("Part span", original, screen_span, physical_span),
        ("Scale span", np.asarray([[ruler_a.x, ruler_a.y], [ruler_b.x, ruler_b.y]]), setup.scale.pixels, rig_span),
    ):
        result.overlays.append(line(points, arrangement, "mint" if arrangement == "Part span" else "violet"))
        result.rows.append({
            "Measure": arrangement, "Screen px": scalar(direct), "Face plane px": scalar(corrected),
            "A x": scalar(points[0, 0]), "A y": scalar(points[0, 1]),
            "B x": scalar(points[1, 0]), "B y": scalar(points[1, 1]),
        })
    result.overlays.append(line(face.points(np.linspace(0, 2 * np.pi, 100)), "Bore projection", "ghost"))
    result.note("Use marks in the same plane as the round reference. Strong perspective needs a recaptured photograph.")
    return result
