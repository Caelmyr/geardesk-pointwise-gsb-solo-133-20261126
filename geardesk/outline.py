import numpy as np

from .errors import EvidenceError
from .fitting import contour_points, fit_circle
from .results import Result, dot, line, scalar, trace
from .sampling import (
    angle_distance, arc, digest, formatted_series, outline_chunks, polar_point, profile_peaks,
    radial_ring, sampled_outline, smooth_supported,
)


def contour_metrics(result, samples, setup):
    valid = np.isfinite(samples)
    if not valid.any():
        raise EvidenceError("No supported material edge was found in this search band.")
    widths = digest(samples)
    result.metric("Edge support", scalar(np.mean(valid) * 100, 2), "%")
    result.metric("Median radius", widths["median"], "px")
    result.metric("Median radius", scalar(setup.scale.physical(widths["median"])), "mm")
    result.metric("Smallest radius", widths["min"], "px")
    result.metric("Largest radius", widths["max"], "px")


def outline_report(picture, setup, options):
    ring, lengths, scores = sampled_outline(picture, setup, options)
    result = Result("outline", "Outside contour", setup.box)
    contour_metrics(result, lengths, setup)
    result.overlays.extend(outline_chunks(ring.center, ring.angles, lengths))
    result.overlays.append(arc(ring.center, 0, 360, setup.inner, "Search start", "ghost"))
    result.overlays.append(arc(ring.center, 0, 360, setup.outer, "Search end", "ghost"))
    result.traces.append(trace("Outside radius", formatted_series(ring.angles, lengths), unit="px"))
    result.traces.append(trace("Edge response", formatted_series(ring.angles, scores), "violet", "luma"))
    for angle, radius, score in zip(ring.angles[::6], lengths[::6], scores[::6]):
        point = polar_point(ring.center, float(angle), float(radius)) if np.isfinite(radius) else None
        result.rows.append({
            "Angle °": scalar(angle, 2), "Radius px": scalar(radius), "Radius mm": scalar(setup.scale.physical(radius)),
            "Original X": scalar(point.x) if point else None, "Original Y": scalar(point.y) if point else None,
            "Response": scalar(score),
        })
    result.payload = {"center": ring.center.dump(), "angles": ring.angles.tolist(), "radius": [scalar(r) for r in lengths]}
    return result


def contour_at(picture, setup, options, point):
    ring, lengths, strengths = sampled_outline(picture, setup, options)
    phase = np.degrees(np.arctan2(point.y - ring.center.y, point.x - ring.center.x)) % 360
    chosen = int(np.argmin(np.abs(angle_distance(ring.angles, phase))))
    measured = lengths[chosen]
    source = polar_point(ring.center, float(ring.angles[chosen]), float(measured)) if np.isfinite(measured) else None
    return {
        "Index angle °": scalar(ring.angles[chosen], 3),
        "Radius px": scalar(measured),
        "Radius mm": scalar(setup.scale.physical(measured)),
        "Edge X": scalar(source.x) if source else None,
        "Edge Y": scalar(source.y) if source else None,
        "Edge response": scalar(strengths[chosen]),
    }


def bore_trace(picture, setup, options):
    approx = options.number("bore_radius", max(6, setup.inner * .42), 4, 6000)
    allowance = options.number("bore_search", max(5, approx * .35), 2, 2500)
    steps = options.integer("samples", 360, 72, 1080)
    sensitivity = options.number("min_edge", .10, .02, .7)
    edge = options.choice("bore_tone", "dark", ("dark", "bright"))
    ring = radial_ring(
        picture, setup.box, setup.center, max(1, approx - allowance),
        approx + allowance, steps, setup.phase,
    )
    radii, strength = ring.edges(edge, sensitivity)
    return ring, radii, strength


def bore_report(picture, setup, options):
    ring, samples, scores = bore_trace(picture, setup, options)
    points = contour_points(ring.center, ring.angles, samples)
    shape = fit_circle(points, options.number("reject", 3.8, 1.5, 8))
    local = shape.errors[shape.included]
    result = Result("bore", "Bore fit", setup.box)
    result.metric("Inside diameter", scalar(shape.radius * 2), "px")
    result.metric("Inside diameter", scalar(setup.scale.physical(shape.radius * 2)), "mm")
    result.metric("Center X", scalar(shape.center.x, 3), "px")
    result.metric("Center Y", scalar(shape.center.y, 3), "px")
    result.metric("Supported arc", scalar(shape.coverage, 2), "°")
    result.metric("Fit RMS", scalar(np.sqrt(np.mean(local ** 2))), "px")
    result.overlays.extend([
        dot(shape.center.x, shape.center.y, "Fitted bore center"),
        arc(shape.center, 0, 360, shape.radius, "Bore fit"),
        dot(ring.center.x, ring.center.y, "Search center", "amber"),
    ])
    result.overlays.extend(outline_chunks(ring.center, ring.angles, np.where(shape.included, np.nan, samples), "violet"))
    result.traces.append(trace("Bore residual", formatted_series(ring.angles, shape.errors), unit="px"))
    for index in range(0, len(ring.angles), 8):
        angle = ring.angles[index]
        result.rows.append({
            "Angle °": scalar(angle, 2), "Observed px": scalar(samples[index]),
            "Residual px": scalar(shape.errors[index]), "Response": scalar(scores[index]),
            "Used": bool(shape.included[index]),
        })
    if shape.coverage < 185:
        result.note("The bore only covers a short arc. Confirm the diameter with a wider view.", "warning")
    result.payload = {"center": shape.center.dump(), "radius": scalar(shape.radius), "coverage": scalar(shape.coverage)}
    return result


def wrap_components(mask):
    source = np.asarray(mask, dtype=bool)
    count = len(source)
    if not source.any():
        return []
    if source.all():
        return [np.arange(count)]
    cut = int(np.flatnonzero(~source)[0])
    order = np.roll(np.arange(count), -cut)
    cells = source[order]
    changes = np.flatnonzero(np.diff(np.r_[False, cells, False].astype(int)))
    return [order[a:b] for a, b in zip(changes[::2], changes[1::2])]


def keyway_report(picture, setup, options):
    ring, radii, _ = bore_trace(picture, setup, options)
    shape = fit_circle(contour_points(ring.center, ring.angles, radii), 2.5)
    minimum = options.number("depth", 3, .5, 450)
    maximum_gap = options.number("max_gap", 65, 5, 120)
    candidates = wrap_components(np.isfinite(shape.errors) & (shape.errors >= minimum))
    result = Result("keyway", "Keyseat openings", setup.box)
    result.overlays.append(arc(shape.center, 0, 360, shape.radius, "Bore baseline", "ghost"))
    for cells in candidates:
        angular_width = len(cells) * ring.step
        if not 3 <= angular_width <= maximum_gap:
            continue
        first = float(ring.angles[cells[0]])
        end = first + angular_width
        direction = (first + angular_width / 2) % 360
        chord = 2 * shape.radius * np.sin(np.radians(angular_width / 2))
        peak = float(np.max(shape.errors[cells]))
        result.overlays.append(arc(ring.center, first, end, shape.radius + peak, f"{direction:.1f}°", "amber"))
        peak_index = cells[np.argmax(shape.errors[cells])]
        mark = polar_point(ring.center, float(ring.angles[peak_index]), float(radii[peak_index]))
        result.overlays.append(dot(mark.x, mark.y, "Deepest", "violet"))
        result.rows.append({
            "Entry °": scalar(first, 2), "Opening °": scalar(angular_width, 2), "Center °": scalar(direction, 2),
            "Mouth px": scalar(chord), "Mouth mm": scalar(setup.scale.physical(chord)),
            "Depth px": scalar(peak), "Depth mm": scalar(setup.scale.physical(peak)),
            "Original X": scalar(mark.x), "Original Y": scalar(mark.y),
        })
    result.metric("Openings", len(result.rows))
    result.metric("Bore reference", scalar(shape.radius * 2), "px")
    result.traces.append(trace("Bore deviation", formatted_series(ring.angles, shape.errors), "amber", "px"))
    if not result.rows:
        result.note("The supported bore edge has no opening above the selected depth.", "warning")
    return result


def runout_model(points, hub):
    delta = points - np.asarray([hub.x, hub.y])
    radii = np.linalg.norm(delta, axis=1)
    angles = np.arctan2(delta[:, 1], delta[:, 0])
    valid = np.isfinite(radii)
    if np.count_nonzero(valid) < 18:
        raise EvidenceError("At least eighteen original edge points are required for a runout reading.")
    system = np.column_stack((np.ones(np.count_nonzero(valid)), np.cos(angles[valid]), np.sin(angles[valid])))
    coefficients, _, rank, singular = np.linalg.lstsq(system, radii[valid], rcond=None)
    if rank < 3 or singular[-1] / singular[0] < .06:
        raise EvidenceError("This arc is too short to resolve the runout about the selected shaft datum.")
    carrier, a, b = coefficients
    expected = carrier + a * np.cos(angles) + b * np.sin(angles)
    return radii, angles, radii - expected, (float(carrier), float(a), float(b))


def runout_report(picture, setup, options):
    ring, values, _ = sampled_outline(picture, setup, options)
    tooth_mode = options.choice("datum", "all edges", ("all edges", "tooth tips"))
    if tooth_mode == "tooth tips":
        peak_indexes = profile_peaks(smooth_supported(values, 1.6, True), 6, 1.2, True)
        keep = np.zeros(len(values), dtype=bool)
        keep[peak_indexes] = True
        readings = np.where(keep, values, np.nan)
    else:
        readings = values
    source = contour_points(ring.center, ring.angles, readings)
    observed, angles, residual, coefficients = runout_model(source, setup.center)
    average, horizontal, vertical = coefficients
    amplitude = np.hypot(horizontal, vertical)
    peak_angle = np.degrees(np.arctan2(vertical, horizontal)) % 360
    phase = np.degrees(angles) % 360
    result = Result("runout", "Radial runout", setup.box)
    result.metric("Peak to peak", scalar(2 * amplitude), "px")
    result.metric("Peak to peak", scalar(setup.scale.physical(2 * amplitude)), "mm")
    result.metric("High position", scalar(peak_angle, 2), "°")
    result.metric("Edge samples", int(np.count_nonzero(np.isfinite(observed))))
    result.metric("Residual RMS", digest(residual)["rms"], "px")
    result.traces.append(trace("Observed relative to mean", formatted_series(phase, observed - average), unit="px"))
    result.traces.append(trace("Unmodelled residual", formatted_series(phase, residual), "violet", "px"))
    result.overlays.append(arc(setup.center, 0, 360, average, "Mean radius", "ghost"))
    marker = polar_point(setup.center, float(peak_angle), average + amplitude)
    result.overlays.append(line([(setup.center.x, setup.center.y), (marker.x, marker.y)], "High point", "amber"))
    available_indices = np.flatnonzero(np.isfinite(observed))
    stride = max(1, len(available_indices) // 80)
    for index in available_indices[::stride]:
        result.rows.append({
            "Angle °": scalar(phase[index], 3), "Radius px": scalar(observed[index]),
            "Residual px": scalar(residual[index]), "Original X": scalar(source[index, 0]), "Original Y": scalar(source[index, 1]),
        })
    result.payload = {
        "datum": tooth_mode, "center": ring.center.dump(), "high": marker.dump(),
        "angles": [scalar(v) for v in phase], "radii": [scalar(v) for v in observed],
    }
    if len(available_indices) < len(values) * .45 and tooth_mode == "all edges":
        result.note("The harmonic estimate comes from a limited part of the selected circumference.", "warning")
    return result


def runout_at(picture, setup, options, point):
    computed = runout_report(picture, setup, options)
    values = computed.payload["radii"]
    angles = computed.payload["angles"]
    query = np.degrees(np.arctan2(point.y - setup.center.y, point.x - setup.center.x)) % 360
    valid = np.asarray([v is not None for v in values])
    candidates = np.asarray([a if a is not None else 0 for a in angles])
    others = np.where(valid, np.abs(angle_distance(candidates, query)), np.inf)
    match = int(np.argmin(others))
    max_gap = options.number("probe_angle", 12, 1, 45)
    accepted = bool(others[match] <= max_gap)
    source = polar_point(setup.center, float(angles[match]), float(values[match])) if accepted else None
    return {
        "Requested °": scalar(query, 3), "Evidence °": angles[match] if accepted else None,
        "Radius px": values[match] if accepted else None,
        "Source X": scalar(source.x) if source else None, "Source Y": scalar(source.y) if source else None,
    }


def rim_report(picture, setup, options):
    ring, radii, _ = sampled_outline(picture, setup, options)
    points = contour_points(ring.center, ring.angles, radii)
    shape = fit_circle(points, options.number("reject", 3.2, 1.5, 8))
    eccentricity = ring.center.distance(shape.center)
    result = Result("rim", "Rim roundness", setup.box)
    result.metric("Fitted diameter", scalar(shape.radius * 2), "px")
    result.metric("Fitted diameter", scalar(setup.scale.physical(shape.radius * 2)), "mm")
    result.metric("Center offset", scalar(eccentricity), "px")
    result.metric("Supported arc", scalar(shape.coverage, 2), "°")
    result.metric("Roundness span", scalar(np.ptp(shape.errors[shape.included])), "px")
    result.overlays.append(arc(shape.center, 0, 360, shape.radius, "Fitted rim"))
    result.overlays.append(dot(shape.center.x, shape.center.y, "Rim center"))
    result.overlays.append(dot(ring.center.x, ring.center.y, "Shaft center", "amber"))
    result.traces.append(trace("Roundness residual", formatted_series(ring.angles, shape.errors), "mint", "px"))
    # Show the high and low accepted measurements and the strongest rejected evidence.
    valid = np.flatnonzero(shape.included)
    extremes = [valid[np.argmin(shape.errors[valid])], valid[np.argmax(shape.errors[valid])]]
    discarded = np.flatnonzero(~shape.included & np.isfinite(shape.errors))
    notable = discarded[np.argsort(np.abs(shape.errors[discarded]))[::-1][:8]]
    for index in dict.fromkeys([*extremes, *notable]):
        x, y = points[index]
        kept = bool(shape.included[index])
        result.overlays.append(dot(x, y, "Extreme" if kept else "Rejected", "mint" if kept else "violet"))
        result.rows.append({
            "Angle °": scalar(ring.angles[index], 2), "Residual px": scalar(shape.errors[index]),
            "Original X": scalar(x), "Original Y": scalar(y), "Used in fit": kept,
        })
    return result
