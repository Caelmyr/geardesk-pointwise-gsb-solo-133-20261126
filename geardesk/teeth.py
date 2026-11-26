from dataclasses import dataclass

import numpy as np

from .errors import EvidenceError
from .fitting import contour_points, fit_line
from .results import Result, dot, line, scalar, trace
from .sampling import angle_distance, arc, digest, formatted_series, outline_chunks, polar_point, sampled_outline, smooth_supported
from .outline import wrap_components


@dataclass(frozen=True)
class Tooth:
    index: int
    angle: float
    outer: float
    start: float
    stop: float
    support: float
    samples: tuple

    @property
    def span(self):
        return self.stop - self.start


def crossing(ring, heights, index, upper, target):
    other = (index + (1 if upper else -1)) % len(heights)
    current = heights[index]
    adjacent = heights[other]
    phase = ring.angles[index]
    if not np.isfinite(adjacent) or adjacent == current:
        return float(phase), False
    ratio = np.clip((target - current) / (adjacent - current), 0, 1)
    return float(phase + ratio * ring.step * (1 if upper else -1)), True


def inspect_teeth(picture, setup, options, center=None, inner=None, outer=None):
    ring, radii, strengths = sampled_outline(picture, setup, options, center, inner, outer)
    smoothed = smooth_supported(radii, options.number("smoothing", .85, 0, 6), True)
    supported = smoothed[np.isfinite(smoothed)]
    if len(supported) < 20:
        raise EvidenceError("The gear needs at least twenty supported outline samples.")
    lower, upper = np.percentile(supported, [22, 89])
    if upper - lower < .9:
        raise EvidenceError("This outline does not show distinct tooth tips and roots.")
    fraction = options.number("pitch_fraction", .50, .1, .9)
    level = float(lower + fraction * (upper - lower))
    segments = wrap_components(np.isfinite(smoothed) & (smoothed >= level))
    items = []
    for cells in segments:
        if len(cells) < 2 or len(cells) * ring.step > 62:
            continue
        a, a_ok = crossing(ring, smoothed, cells[0], False, level)
        b, b_ok = crossing(ring, smoothed, cells[-1], True, level)
        width = (b - a) % 360
        if width > 64:
            continue
        position = (a + width / 2) % 360
        definitive = (np.count_nonzero(np.isfinite(strengths[cells])) + int(a_ok) + int(b_ok)) / (len(cells) + 2)
        items.append((position, float(np.max(radii[cells])), a, a + width, definitive, tuple(int(i) for i in cells)))
    items.sort(key=lambda item: (item[0] - setup.phase) % 360)
    if len(items) < 3:
        raise EvidenceError("At least three complete teeth must be visible at the selected pitch line.")
    return ring, radii, level, [Tooth(i + 1, *attrs) for i, attrs in enumerate(items)]


def angular_spacings(items):
    centers = np.asarray([item.angle for item in items])
    return (np.roll(centers, -1) - centers) % 360


def tooth_tag(result, center, item, tone="mint"):
    tip = polar_point(center, item.angle, item.outer)
    result.overlays.append(dot(tip.x, tip.y, f"T{item.index:02d}", tone))
    return tip


def pitch_report(picture, setup, options):
    ring, radii, level, items = inspect_teeth(picture, setup, options)
    pitches = angular_spacings(items)
    nominal_count = options.integer("tooth_count", 0, 0, 480)
    nominal = 360 / (nominal_count or len(items))
    result = Result("pitch", "Circular pitch survey", setup.box)
    result.metric("Visible teeth", len(items))
    result.metric("Nominal interval", scalar(nominal, 3), "°")
    result.metric("Median subdivision", scalar(np.median(pitches), 3), "°")
    result.metric("Largest measured interval", scalar(np.max(pitches), 3), "°")
    result.metric("Pitch line", scalar(level), "px")
    result.overlays.append(arc(ring.center, 0, 360, level, "Pitch line", "ghost"))
    result.traces.append(trace("Outside shoulder", formatted_series(ring.angles, radii), unit="px"))
    result.traces.append(trace("Next observed tooth", formatted_series([item.angle for item in items], pitches), "amber", "°"))
    limit = options.number("pitch_limit", .18, .02, .8) * nominal
    for item, difference in zip(items, pitches):
        error = float(difference - nominal)
        missing = abs(error) > limit
        position = tooth_tag(result, ring.center, item, "amber" if missing else "mint")
        result.rows.append({
            "Tooth": f"T{item.index:02d}", "Center °": scalar(item.angle, 3), "Next interval °": scalar(difference, 3),
            "Pitch departure °": scalar(error, 3), "Arc length mm": scalar(setup.scale.physical(np.radians(difference) * level)),
            "Status": "Review" if missing else "Within tolerance",
            "Original X": scalar(position.x), "Original Y": scalar(position.y),
        })
    if nominal_count and nominal_count != len(items):
        result.note("Visible teeth and the supplied tooth count differ. Inspect the flagged intervals.", "warning")
    result.payload = {"teeth": [item.__dict__ for item in items], "pitch_radius": scalar(level)}
    return result


def choose_tooth(items, options):
    number = options.integer("tooth", 1, 1, 500)
    if number > len(items):
        raise EvidenceError(f"Only {len(items)} teeth are visible with this image setup.")
    return items[number - 1]


def thickness_report(picture, setup, options):
    ring, radii, level, items = inspect_teeth(picture, setup, options)
    nominal = options.number("nominal_width", 0, 0, 1000)
    allowance = options.number("width_tolerance", 1, .01, 200)
    result = Result("thickness", "Tooth thickness at pitch", setup.box)
    report_widths = []
    result.overlays.append(arc(ring.center, 0, 360, level, "Pitch circle", "ghost"))
    for item in items:
        chord = 2 * level * np.sin(np.radians(item.span / 2))
        expected = setup.scale.physical(chord) if setup.scale.mm_per_pixel else chord
        reliable = item.support >= 1 - 1e-8
        report_widths.append(chord if reliable else np.nan)
        status = "One flank unavailable" if not reliable else (
            "Review" if nominal and abs(expected - nominal) > allowance else "Measured"
        )
        tone = "mint" if status == "Measured" else "amber"
        a = polar_point(ring.center, item.start, level)
        b = polar_point(ring.center, item.stop, level)
        result.overlays.append(line([(a.x, a.y), (b.x, b.y)], f"T{item.index:02d}", tone))
        result.rows.append({
            "Tooth": f"T{item.index:02d}", "Start °": scalar(item.start % 360), "End °": scalar(item.stop % 360),
            "Chord px": scalar(chord) if reliable else None,
            "Chord mm": scalar(setup.scale.physical(chord)) if reliable else None, "Status": status,
        })
    result.metric("Complete flanks", int(np.count_nonzero(np.isfinite(report_widths))))
    result.metric("Median chord", digest(report_widths)["median"], "px")
    result.metric("Minimum chord", digest(report_widths)["min"], "px")
    result.traces.append(trace("Chord by tooth", formatted_series([item.angle for item in items], report_widths), "violet", "px"))
    return result


def flank_samples(ring, heights, item, level, side):
    sign = 1 if side == "exit" else -1
    boundary = item.stop if side == "exit" else item.start
    angles = sign * angle_distance(ring.angles, boundary)
    segment = max(4, min(12, item.span * .92))
    indices = (angles >= -segment) & (angles <= segment) & np.isfinite(heights)
    span = np.max(heights[indices]) - np.min(heights[indices]) if indices.any() else 0
    if span < 2:
        raise EvidenceError("The selected tooth does not have a visible sloped flank.")
    useful = indices & (np.abs(heights - level) <= span * .36)
    if np.count_nonzero(useful) < 5:
        useful = indices
    coords = contour_points(ring.center, ring.angles[useful], heights[useful])
    return boundary, coords


def flank_report(picture, setup, options):
    ring, radii, level, items = inspect_teeth(picture, setup, options)
    item = choose_tooth(items, options)
    result = Result("flanks", "Tooth flank directions", setup.box)
    tooth_tag(result, ring.center, item, "amber")
    result.overlays.append(arc(ring.center, 0, 360, level, "Reference pitch", "ghost"))
    for side in ("entry", "exit"):
        radial, points = flank_samples(ring, radii, item, level, side)
        fitted = fit_line(points)
        tangent = abs((fitted.degrees - (radial + 90) + 90) % 180 - 90)
        useful = fitted.along[fitted.included]
        low, high = fitted.point(float(np.min(useful))), fitted.point(float(np.max(useful)))
        tone = "mint" if side == "entry" else "violet"
        result.overlays.append(line([(low.x, low.y), (high.x, high.y)], side.title(), tone))
        result.metric(f"{side.title()} to tangent", scalar(tangent, 3), "°", tone)
        for index in range(len(points)):
            original = points[index]
            result.rows.append({
                "Flank": side.title(), "Original X": scalar(original[0]), "Original Y": scalar(original[1]),
                "Active": bool(fitted.included[index]), "Residual px": scalar(fitted.residuals[index]),
            })
    result.note("The direction comes from the visible flank near the inspection pitch line.")
    return result


def local_root(picture, setup, options):
    ring, radii, level, items = inspect_teeth(picture, setup, options)
    first = choose_tooth(items, options)
    following = items[first.index % len(items)]
    angular_span = (following.start - first.stop) % 360
    if angular_span < ring.step * 6 or angular_span > 50:
        raise EvidenceError("The chosen valley does not have two supported adjacent tooth shoulders.")
    relative = (ring.angles - first.stop) % 360
    active = (relative > angular_span * .16) & (relative < angular_span * .84) & np.isfinite(radii)
    if np.count_nonzero(active) < 8:
        raise EvidenceError("At least eight supported pixels are needed near this tooth root.")
    fitted = fit_circle_local(ring, radii, active)
    local = np.flatnonzero(active)
    return ring, radii, first, following, fitted, local


def fit_circle_local(ring, radii, active):
    from .fitting import fit_circle

    points = contour_points(ring.center, ring.angles[active], radii[active])
    return fit_circle(points, reject=4.6, passes=5)


def root_report(picture, setup, options):
    ring, radii, first, second, fit, cells = local_root(picture, setup, options)
    values = radii[cells]
    valley = int(cells[np.argmin(values)])
    valley_pt = polar_point(ring.center, float(ring.angles[valley]), float(radii[valley]))
    result = Result("root", "Tooth-root curve", setup.box)
    result.metric("Between teeth", f"T{first.index:02d} / T{second.index:02d}")
    result.metric("Local curve radius", scalar(fit.radius), "px")
    result.metric("Local curve radius", scalar(setup.scale.physical(fit.radius)), "mm")
    result.metric("Curve residual", digest(fit.errors[fit.included])["rms"], "px")
    result.overlays.append(dot(valley_pt.x, valley_pt.y, "Root trough", "amber"))
    result.overlays.extend(outline_chunks(ring.center, ring.angles[cells], values))
    result.traces.append(trace("Local departure", formatted_series(ring.angles[cells], fit.errors), "violet", "px"))
    for index, cell in enumerate(cells):
        mark = polar_point(ring.center, float(ring.angles[cell]), float(radii[cell]))
        result.rows.append({
            "Angle °": scalar(ring.angles[cell]), "Original X": scalar(mark.x), "Original Y": scalar(mark.y),
            "Residual px": scalar(fit.errors[index]), "Retained": bool(fit.included[index]),
        })
    if fit.coverage < 30:
        result.note("The local curve fit is poorly constrained by a shallow visible arc.", "warning")
    return result
