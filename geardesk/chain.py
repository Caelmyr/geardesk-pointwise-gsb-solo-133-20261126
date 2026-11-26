from dataclasses import dataclass
from math import atan2, degrees

import numpy as np

from .errors import EvidenceError
from .fitting import fit_line
from .geometry import Point
from .plate import seat_measurements
from .results import Result, dot, line, scalar, trace
from .sampling import arc, digest, formatted_series


@dataclass(frozen=True)
class Roller:
    index: int
    point: Point
    radius: float
    distance: float
    lateral: float


def roller_path(picture, setup, options):
    baseline_a, baseline_b = setup.section(minimum=20)
    candidates = seat_measurements(picture, setup, options)
    span = baseline_a.distance(baseline_b)
    direction = np.asarray([baseline_b.x - baseline_a.x, baseline_b.y - baseline_a.y]) / span
    normal = np.asarray([-direction[1], direction[0]])
    band = options.number("roller_band", 29, 4, 500)
    station = []
    for seat in candidates:
        relative = np.asarray([seat.center.x - baseline_a.x, seat.center.y - baseline_a.y])
        parallel = float(relative @ direction)
        lateral = float(relative @ normal)
        if -band / 2 <= parallel <= span + band / 2 and abs(lateral) <= band:
            station.append((parallel, lateral, seat))
    station.sort(key=lambda item: item[0])
    if len(station) < 3:
        raise EvidenceError("At least three roller centers must be visible within the guide width.")
    centers = np.asarray([[entry[2].center.x, entry[2].center.y] for entry in station])
    fit = fit_line(centers, reject=6)
    return [Roller(index + 1, entry[2].center, entry[2].radius, entry[0], entry[1]) for index, entry in enumerate(station)], fit


def consecutive(rollers, nominal, ratio):
    spans = []
    for first, second in zip(rollers[:-1], rollers[1:]):
        distance = first.point.distance(second.point)
        accepted = abs(distance - nominal) <= nominal * ratio
        spans.append((first, second, distance, accepted))
    return spans


def chain_report(picture, setup, options):
    chain, fit = roller_path(picture, setup, options)
    pitches = [a.point.distance(b.point) for a, b in zip(chain[:-1], chain[1:])]
    median = np.median(pitches)
    nominal = options.number("link_px", median, 1, 3500)
    max_step = options.number("pitch_gap", .23, .03, .95)
    warning = options.number("elongation_limit", .02, .002, .55)
    intervals = consecutive(chain, nominal, max_step)
    observed = [entry[2] for entry in intervals if entry[3]]
    result = Result("chain", "Chain pitch and elongation", setup.box)
    result.metric("Visible rollers", len(chain))
    result.metric("Usable joints", len(observed))
    result.metric("Nominal pitch", scalar(nominal), "px")
    result.metric("Average elongation", scalar((np.mean(observed) / nominal - 1) * 100) if observed else None, "%")
    result.metric("Guide departure", scalar(np.max(np.abs(fit.residuals))), "px")
    positions, values = [], []
    for first, second, distance, accepted in intervals:
        error = distance / nominal - 1 if accepted else None
        tone = "ghost" if not accepted else "amber" if error >= warning else "mint"
        name = f"L{first.index:02d}"
        positions.append(first.index)
        values.append(error * 100 if error is not None else None)
        result.overlays.append(line([
            (first.point.x, first.point.y), (second.point.x, second.point.y),
        ], name if len(chain) < 50 else "", tone))
        result.rows.append({
            "Joint": name, "Spacing px": scalar(distance), "Pitch measured mm": scalar(setup.scale.physical(distance)),
            "Extension %": scalar(error * 100) if error is not None else None,
            "A x": scalar(first.point.x), "A y": scalar(first.point.y), "B x": scalar(second.point.x), "B y": scalar(second.point.y),
            "Status": "Gap / reject" if not accepted else "Over limit" if error >= warning else "Measured",
        })
    for roller in chain:
        result.overlays.append(dot(roller.point.x, roller.point.y, f"R{roller.index:02d}" if len(chain) < 50 else "", "violet"))
    result.traces.append(trace("Individual link extension", formatted_series(positions, values), "amber", "%"))
    result.payload = {"guides": [roller.point.dump() for roller in chain], "nominal_px": scalar(nominal)}
    return result


def roller_report(picture, setup, options):
    chain, _ = roller_path(picture, setup, options)
    maximum = options.number("roller_tolerance", 2.5, .02, 220)
    nominal = options.number("roller_diameter", np.median([roller.radius * 2 for roller in chain]), 1, 2000)
    result = Result("rollers", "Roller diameter and offset", setup.box)
    volume = []
    result.metric("Measured rollers", len(chain))
    result.metric("Reference diameter", scalar(nominal), "px")
    for roller in chain:
        value = roller.radius * 2
        offset = value - nominal
        volume.append(offset)
        state = "Inspect" if abs(offset) > maximum else "Within band"
        name = f"R{roller.index:02d}"
        result.overlays.append(arc(roller.point, 0, 360, roller.radius, name, "amber" if state == "Inspect" else "mint"))
        result.rows.append({
            "Roller": name, "Diameter px": scalar(value), "Diameter mm": scalar(setup.scale.physical(value)),
            "Datum distance px": scalar(roller.distance), "Track offset px": scalar(roller.lateral),
            "Diameter error px": scalar(offset), "Status": state,
        })
    result.metric("Largest diameter error", scalar(np.max(np.abs(volume))), "px")
    result.traces.append(trace("Diameter variation", formatted_series([item.distance for item in chain], volume), "violet", "px"))
    return result


def roller_at(picture, setup, options, point):
    chain, _ = roller_path(picture, setup, options)
    closest = min(chain, key=lambda roller: roller.point.distance(point))
    if closest.point.distance(point) > max(closest.radius * 1.25, 8):
        return {"Roller": None, "Position": None}
    return {
        "Roller": f"R{closest.index:02d}",
        "Position": closest.point.dump(),
        "Diameter px": scalar(2 * closest.radius),
        "Local offset px": scalar(closest.lateral),
        "Physical position mm": scalar(setup.scale.physical(closest.distance)),
    }


def chain_alignment_report(picture, setup, options):
    chain, fitted = roller_path(picture, setup, options)
    point_a, point_b = setup.section(minimum=20)
    angle = degrees(atan2(point_b.y - point_a.y, point_b.x - point_a.x)) % 180
    error = (fitted.degrees - angle + 90) % 180 - 90
    normal = np.asarray([-np.sin(fitted.direction), np.cos(fitted.direction)])
    accepted = fitted.along[fitted.included]
    first, last = fitted.point(np.min(accepted)), fitted.point(np.max(accepted))
    span = first.distance(last)
    limit = options.number("side_tolerance", 2.5, .15, 250)
    result = Result("chainline", "Chainline alignment", setup.box)
    result.metric("Track direction", scalar(fitted.degrees, 3), "°")
    result.metric("Angle to shop datum", scalar(error, 3), "°")
    result.metric("Covered span", scalar(span), "px")
    result.metric("Covered span", scalar(setup.scale.physical(span)), "mm")
    result.metric("Lateral RMS", digest(fitted.residuals)["rms"], "px")
    result.overlays.append(line([(first.x, first.y), (last.x, last.y)], "Fitted chainline"))
    result.overlays.append(line([(point_a.x, point_a.y), (point_b.x, point_b.y)], "Shop datum", "ghost"))
    for i, roller in enumerate(chain):
        residual = fitted.residuals[i]
        match = roller.point.moved(-residual * normal[0], -residual * normal[1])
        status = abs(residual) > limit
        result.overlays.append(line([(roller.point.x, roller.point.y), (match.x, match.y)], "", "amber" if status else "mint"))
        result.rows.append({
            "Roller": roller.index, "Departure px": scalar(residual),
            "Departure mm": scalar(setup.scale.physical(residual)), "Angle reference °": scalar(angle),
            "Original X": scalar(roller.point.x), "Original Y": scalar(roller.point.y),
        })
    result.traces.append(trace("Lateral residual", formatted_series([r.distance for r in chain], fitted.residuals), "amber", "px"))
    return result
