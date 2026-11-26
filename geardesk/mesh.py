from math import cos, radians, sin

import numpy as np

from .errors import EvidenceError
from .geometry import Point
from .results import Result, dot, line, scalar, trace
from .sampling import angle_distance, angle_of, arc, digest, formatted_series, polar_point, sampled_outline, straight_samples, supported_mean
from .teeth import inspect_teeth


def measured_axis(setup):
    distance = setup.center.distance(setup.mate)
    if distance < 5:
        raise EvidenceError("Choose separate centers for the pinion and the mating gear.")
    return angle_of(setup.center, setup.mate), distance


def wheel_pair(picture, setup, options):
    first = inspect_teeth(picture, setup, options)
    second = inspect_teeth(
        picture, setup, options, setup.mate,
        options.number("mate_inner", setup.radius_mate * .72, 2, setup.radius_mate - 1),
        options.number("mate_outer", setup.radius_mate * 1.10, setup.radius_mate, 12000),
    )
    return first, second


def gear_pair_report(picture, setup, options):
    axis, distance = measured_axis(setup)
    first, second = wheel_pair(picture, setup, options)
    result = Result("pair", "Gear pair fit", setup.box)
    press = options.number("center_tolerance", 3, .02, 300)
    for title, center, data, heading, tone in (
        ("Driver", setup.center, first, axis, "mint"),
        ("Mate", setup.mate, second, (axis + 180) % 360, "violet"),
    ):
        ring, _, radius, teeth = data
        gear = min(teeth, key=lambda tooth: abs(angle_distance(tooth.angle, heading)))
        mark = polar_point(ring.center, gear.angle, gear.outer)
        result.overlays.append(arc(center, 0, 360, radius, title, tone))
        result.overlays.append(dot(mark.x, mark.y, f"{title} T{gear.index:02d}", tone))
        result.rows.append({
            "Wheel": title, "Visible teeth": len(teeth), "Pitch diameter px": scalar(2 * radius),
            "Pitch diameter mm": scalar(setup.scale.physical(2 * radius)), "Center angle °": scalar(heading),
            "Module estimate px": scalar(2 * radius / len(teeth)), "Axis-facing tooth": gear.index,
        })
    imbalance = distance - first[2] - second[2]
    result.metric("Center distance", scalar(distance), "px")
    result.metric("Center distance", scalar(setup.scale.physical(distance)), "mm")
    result.metric("Pitch circle spacing", scalar(imbalance), "px", "amber" if abs(imbalance) > press else "mint")
    result.metric("Pitch spacing", "Check assembly" if abs(imbalance) > press else "Within tolerance")
    result.metric("Tooth ratio", scalar(len(second[3]) / len(first[3]), 3))
    result.overlays.append(line([(setup.center.x, setup.center.y), (setup.mate.x, setup.mate.y)], "Shaft axis", "amber"))
    return result


def axial_profile(ring, distances, angle, span):
    indexes = np.flatnonzero(np.isfinite(distances) & (np.abs(angle_distance(ring.angles, angle)) <= span))
    if indexes.size < 3:
        raise EvidenceError("The visible edge has insufficient support at the selected contact angle.")
    degrees = angle_distance(ring.angles[indexes], angle)
    order = np.argsort(degrees)
    return degrees[order], distances[indexes][order]


def clearance_report(picture, setup, options):
    axis, center_distance = measured_axis(setup)
    span = options.number("clearance_arc", 13, 3, 35)
    count = options.integer("slices", 17, 5, 71)
    minimum = options.number("min_clearance", 1, 0, 1200)
    first, first_radius, _ = sampled_outline(picture, setup, options)
    mate, mate_radius, _ = sampled_outline(
        picture, setup, options, setup.mate, setup.radius_mate * .67,
        min(18000, setup.radius_mate * 1.18),
    )
    x1, y1 = axial_profile(first, first_radius, axis, span * 1.35)
    x2, y2 = axial_profile(mate, mate_radius, (axis + 180) % 360, span * 1.35)
    result = Result("clearance", "Mesh clearance", setup.box)
    traces_x, traces_y = [], []
    samples = np.linspace(-span, span, count)
    for angle in samples:
        a, b = angle, -angle
        available = x1[0] <= a <= x1[-1] and x2[0] <= b <= x2[-1]
        if not available:
            traces_x.append(angle)
            traces_y.append(None)
            continue
        i = int(np.argmin(np.abs(x1 - a)))
        j = int(np.argmin(np.abs(x2 - b)))
        if abs(x1[i] - a) > 2 * first.step or abs(x2[j] - b) > 2 * mate.step:
            traces_x.append(angle)
            traces_y.append(None)
            continue
        near, far = float(y1[i]), float(y2[j])
        gap = center_distance - near * cos(radians(x1[i])) - far * cos(radians(x2[j]))
        point_a = polar_point(setup.center, axis + float(x1[i]), near)
        point_b = polar_point(setup.mate, axis + 180 + float(x2[j]), far)
        traces_x.append(angle)
        traces_y.append(gap)
        style = "amber" if gap < minimum else "mint"
        result.overlays.append(line([(point_a.x, point_a.y), (point_b.x, point_b.y)], tone=style))
        result.rows.append({
            "Sweep °": scalar(angle), "Axial gap px": scalar(gap), "Axial gap mm": scalar(setup.scale.physical(gap)),
            "Driver X": scalar(point_a.x), "Driver Y": scalar(point_a.y), "Mate X": scalar(point_b.x), "Mate Y": scalar(point_b.y),
            "Check": "Under limit" if gap < minimum else "Clear",
        })
    available = [v for v in traces_y if v is not None]
    if not available:
        raise EvidenceError("No offset has source evidence from both meshing faces.")
    result.metric("Smallest axial gap", digest(available)["min"], "px")
    result.metric("Sweep support", len(available), f"/ {count}")
    result.metric("Below clearance", sum(value < minimum for value in available))
    result.traces.append(trace("Gap across search sector", formatted_series(traces_x, traces_y), "amber", "px"))
    return result


def pair_axis_report(picture, setup, options):
    angle, distance = measured_axis(setup)
    used = options.integer("profile_width", 3, 0, 30)
    a = Point(setup.center.x, setup.center.y)
    b = Point(setup.mate.x, setup.mate.y)
    position, _, _, values, valid = straight_samples(picture, setup.box, a, b, used)
    average, support = supported_mean(values, valid)
    supported = average[np.isfinite(average)]
    result = Result("axis", "Shaft alignment", setup.box)
    result.metric("Axis angle", scalar(angle, 3), "°")
    result.metric("Departure from scale marks", scalar(angle_distance(angle, setup.scale.direction), 3), "°")
    result.metric("Center distance", scalar(distance), "px")
    result.metric("Center distance", scalar(setup.scale.physical(distance)), "mm")
    result.metric("Supported axis samples", int(np.count_nonzero(support)))
    result.overlays.extend([dot(a.x, a.y, "Driver"), dot(b.x, b.y, "Mate", "violet"), line([(a.x, a.y), (b.x, b.y)], "Axis")])
    result.overlays.append(line([
        (setup.scale.start.x, setup.scale.start.y), (setup.scale.end.x, setup.scale.end.y),
    ], "Scale reference", "amber"))
    result.traces.append(trace("Shaft-line intensity", formatted_series(position, average), "mint", "luma"))
    stride = max(1, len(position) // 64)
    for i in range(0, len(position), stride):
        along = position[i]
        bx = a.x + cos(radians(angle)) * along
        by = a.y + sin(radians(angle)) * along
        result.rows.append({
            "Distance px": scalar(along), "Distance mm": scalar(setup.scale.physical(along)),
            "Original X": scalar(bx), "Original Y": scalar(by), "Samples": int(support[i]), "Mean luma": scalar(average[i]),
        })
    if supported.size < len(average) * .8:
        result.note("Part of the axis falls outside the selected original or contains transparent pixels.", "warning")
    return result
