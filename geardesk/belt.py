from dataclasses import dataclass

import numpy as np

from .errors import EvidenceError
from .fitting import polynomial_detrend
from .geometry import Point, runs
from .results import Result, dot, line, scalar, trace
from .sampling import digest, formatted_series, profile_peaks, smooth_supported
from .sections import line_edge


@dataclass(frozen=True)
class BeltPitch:
    along: float
    height: float
    point: Point
    response: float
    extent: float


def toothed_track(picture, setup, options):
    track = line_edge(picture, setup, options)
    valid = np.isfinite(track.offset)
    if np.count_nonzero(valid) < 30:
        raise EvidenceError("The guide must follow at least thirty visible pixels of toothed belt edge.")
    expected = options.number("belt_pitch", 28, 4, 1400)
    contrast = options.number("belt_tooth_depth", 3, .5, 150)
    sign = 1 if options.choice("tooth_side", "outward", ("outward", "inward")) == "outward" else -1
    trend, deviations = polynomial_detrend(track.stations, track.offset, 1)
    filtered = smooth_supported(deviations * sign, options.number("belt_smooth", 1.1, 0, 6))
    inside_spacing = max(3, round(expected / ((track.stations[1] - track.stations[0]) * 2)))
    found = profile_peaks(filtered, inside_spacing, contrast)
    if len(found) < 3:
        raise EvidenceError("Three complete belt teeth must be visible along the selected edge.")
    finish = []
    for index in found:
        phase = float(track.stations[index])
        radius = int(min(inside_spacing, index, len(track.stations) - index - 1))
        if radius == 0:
            continue
        window = slice(index - radius, index + radius + 1)
        baseline = np.nanpercentile(filtered[window], 15)
        peak = float(filtered[index])
        if peak <= baseline or np.count_nonzero(valid[window]) < (radius * 2 + 1) * .70:
            continue
        weight = valid[window] & (filtered[window] >= baseline + (peak - baseline) * .5)
        half = radius
        first = half
        last = half
        while first > 0 and weight[first - 1]:
            first -= 1
        while last < len(weight) - 1 and weight[last + 1]:
            last += 1
        width = track.stations[index - radius + last] - track.stations[index - radius + first]
        x, y = track.points[index]
        finish.append(BeltPitch(phase, peak - baseline, Point(x, y), float(track.strength[index]), float(width)))
    if len(finish) < 3:
        raise EvidenceError("Some detected tips lack two supported flanks. Extend the guide along the edge.")
    return track, finish, expected, trend


def belt_pitch_report(picture, setup, options):
    track, teeth, expected, trend = toothed_track(picture, setup, options)
    limit = options.number("belt_tolerance", .12, .01, .65)
    offsets = []
    alongs = []
    result = Result("belt", "Timing belt pitch", setup.box)
    for i, (first, second) in enumerate(zip(teeth[:-1], teeth[1:]), start=1):
        separation = second.along - first.along
        error = separation / expected - 1
        over = abs(error) > limit
        tone = "amber" if over else "mint"
        offsets.append(error * 100)
        alongs.append(first.along)
        result.overlays.append(line([(first.point.x, first.point.y), (second.point.x, second.point.y)], f"B{i:02d}", tone))
        result.rows.append({
            "Interval": i, "Distance px": scalar(separation), "Distance mm": scalar(setup.scale.physical(separation)),
            "Difference %": scalar(error * 100), "Start position px": scalar(first.along),
            "A original x": scalar(first.point.x), "A original y": scalar(first.point.y),
            "B original x": scalar(second.point.x), "B original y": scalar(second.point.y),
            "Finding": "Check interval" if over else "Measured",
        })
    result.metric("Visible teeth", len(teeth))
    result.metric("Median measured pitch", scalar(np.median(np.diff([item.along for item in teeth]))), "px")
    result.metric("Outlying intervals", sum(abs(k) > limit * 100 for k in offsets))
    result.traces.append(trace("Pitch difference", formatted_series(alongs, offsets), "amber", "%"))
    result.traces.append(trace("Edge profile", formatted_series(track.stations, track.offset - trend), "mint", "px"))
    return result


def belt_depth_report(picture, setup, options):
    _, teeth, expected, _ = toothed_track(picture, setup, options)
    depth = options.number("nominal_depth", np.median([item.height for item in teeth]), .25, 300)
    tolerance = options.number("height_loss", 1.7, .05, 150)
    result = Result("beltwear", "Timing tooth wear", setup.box)
    low, spread = [], []
    for i, tooth in enumerate(teeth, start=1):
        loss = depth - tooth.height
        worn = loss > tolerance
        low.append(loss)
        spread.append(tooth.extent / expected * 100)
        result.overlays.append(dot(tooth.point.x, tooth.point.y, f"{i}", "amber" if worn else "mint"))
        result.rows.append({
            "Tooth": i, "Crest height px": scalar(tooth.height), "Height loss px": scalar(loss),
            "Height loss mm": scalar(setup.scale.physical(loss)), "Crest width px": scalar(tooth.extent),
            "Edge response": scalar(tooth.response), "Finding": "Low tooth" if worn else "Measured",
            "Original X": scalar(tooth.point.x), "Original Y": scalar(tooth.point.y),
        })
    result.metric("Reference height", scalar(depth), "px")
    result.metric("Low teeth", sum(value > tolerance for value in low))
    result.metric("Maximum measured loss", digest(low)["max"], "px")
    result.traces.append(trace("Height loss", formatted_series([tooth.along for tooth in teeth], low), "amber", "px"))
    result.traces.append(trace("Crest width as pitch share", formatted_series([tooth.along for tooth in teeth], spread), "violet", "%"))
    return result


def belt_backing_report(picture, setup, options):
    outer = line_edge(picture, setup, options, reversed_polarity=True)
    supported = np.isfinite(outer.offset)
    if np.count_nonzero(supported) < 20:
        raise EvidenceError("Align the guide with the belt backing so at least twenty stations have an edge.")
    _, residual = polynomial_detrend(outer.stations, outer.offset, options.integer("backing_model", 1, 0, 2))
    limit = options.number("backing_limit", 2.5, .1, 100)
    minimum = options.integer("backing_length", 7, 3, 180)
    incomplete = runs(~supported)
    sections = runs(supported & (np.abs(residual) > limit))
    result = Result("backing", "Belt backing straightness", setup.box)
    result.metric("Visible backing", scalar(np.mean(supported) * 100, 2), "%")
    result.metric("Maximum departure", scalar(np.nanmax(np.abs(residual))), "px")
    result.metric("RMS departure", digest(residual)["rms"], "px")
    result.metric("Evidence gaps", len([gap for gap in incomplete if gap.length >= minimum]))
    for section in sections:
        if section.length < minimum:
            continue
        i = section.start + int(np.argmax(np.abs(residual[section.selection])))
        first, last = outer.points[section.start], outer.points[section.stop - 1]
        result.overlays.append(line([first, last], "Backing departure", "amber"))
        result.rows.append({
            "From px": scalar(outer.stations[section.start]), "Through px": scalar(outer.stations[section.stop - 1]),
            "Worst departure px": scalar(residual[i]), "Worst departure mm": scalar(setup.scale.physical(residual[i])),
            "Original X": scalar(outer.points[i, 0]), "Original Y": scalar(outer.points[i, 1]),
        })
    result.traces.append(trace("Backing deviation", formatted_series(outer.stations, residual), "amber", "px"))
    return result
