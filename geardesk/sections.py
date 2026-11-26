from dataclasses import dataclass

import numpy as np
from scipy import ndimage

from .errors import EvidenceError
from .fitting import fit_line, polynomial_detrend
from .geometry import runs
from .results import Result, dot, line, scalar, trace
from .sampling import digest, formatted_series, robust_sigma, straight_samples, supported_mean


def cross_section_report(picture, setup, options):
    start, end = setup.section()
    half = options.integer("profile_width", 3, 0, 40)
    positions, xs, ys, intensity, valid = straight_samples(picture, setup.box, start, end, half)
    mean, support = supported_mean(intensity, valid)
    low = options.number("low_luma", .15, 0, 1)
    high = options.number("high_luma", .90, low, 1)
    supported = mean[np.isfinite(mean)]
    if supported.size < 4:
        raise EvidenceError("The cross-section has fewer than four supported pixels.")
    # The profile pixels and brightness always come from the original image.
    # Only the pixel -> millimetre mapping changes with an adopted ruler.
    from .ruler import adopted_calibration

    calibration = adopted_calibration(setup)
    if calibration is not None:
        distance_mm = calibration.along_mm(positions, xs[half], ys[half])
        line_mm = calibration.physical(positions[-1])
    else:
        distance_mm = setup.scale.physical(positions)
        line_mm = setup.scale.physical(positions[-1])
    result = Result("section", "Cross-section intensity", setup.box)
    result.metric("Line length", scalar(positions[-1]), "px")
    result.metric("Line length", scalar(line_mm), "mm")
    if calibration is not None:
        result.metric("Ruler scale", scalar(calibration.mm_per_pixel, 7),
                      "mm/px · " + calibration.mode)
        coverage = calibration.coverage(xs[half], ys[half])
        result.metric("Millimetre-mapped samples", scalar(coverage * 100, 1), "%")
        if calibration.bounded:
            result.note(
                "Local true-mark support limits Distance mm to divisions "
                f"{calibration.k_min:g}–{calibration.k_max:g}; elsewhere Distance px "
                "is retained and Distance mm is blank. Brightness is sampled from the original.",
                "warn")
        else:
            result.note("Full-ruler scale converts the whole section; brightness is sampled "
                        "from the original image.")
    result.metric("Supported length", scalar(np.mean(support > 0) * 100, 2), "%")
    result.metric("Dark samples", int(np.count_nonzero(supported < low)))
    result.metric("Bright samples", int(np.count_nonzero(supported > high)))
    result.overlays.append(line([(start.x, start.y), (end.x, end.y)], "Cross-section"))
    result.traces.append(trace("Mean luma", formatted_series(positions, mean), unit="luma"))
    if calibration is not None and calibration.bounded:
        result.traces.append(trace(
            "Mean luma vs local mm",
            [[scalar(x, 4), scalar(y)] for x, y in zip(distance_mm, mean)],
            "violet", "luma"))
    result.traces.append(trace("Pixel support", formatted_series(positions, support), "violet", "px"))
    for gap in runs(support == 0):
        if gap.length < 3:
            continue
        left, right = gap.start, gap.stop - 1
        coords = [(xs[half, i], ys[half, i]) for i in (left, right)]
        result.overlays.append(line(coords, "Unavailable", "amber"))
    stride = max(1, len(positions) // 100)
    for i in range(0, len(positions), stride):
        result.rows.append({
            "Distance px": scalar(positions[i]), "Distance mm": scalar(distance_mm[i]),
            "Original X": scalar(xs[half, i]), "Original Y": scalar(ys[half, i]),
            "Mean luma": scalar(mean[i]), "Opaque pixels": int(support[i]),
        })
    return result


@dataclass(frozen=True)
class EdgeTrack:
    stations: np.ndarray
    points: np.ndarray
    offset: np.ndarray
    strength: np.ndarray

    def used(self, mask):
        return self.points[mask & np.isfinite(self.offset)]



def line_edge(picture, setup, options, *, reversed_polarity=False):
    start, end = setup.section(minimum=12)
    half = options.integer("half_band", 20, 4, 180)
    stations, x, y, intensity, supported = straight_samples(picture, setup.box, start, end, half)
    response = np.diff(intensity, axis=0)
    mode = options.choice("wall_direction", "dark to bright", ("dark to bright", "bright to dark"))
    sign = 1 if mode == "dark to bright" else -1
    sign = -sign if reversed_polarity else sign
    valid = supported[:-1] & supported[1:]
    strength = np.where(valid, response * sign, -np.inf)
    winners = np.argmax(strength, axis=0)
    index = np.arange(len(stations))
    highest = strength[winners, index]
    gate = options.number("wall_strength", .10, .01, .8)
    confirmed = np.isfinite(highest) & (highest >= gate)
    offset = winners + .5 - half
    denom = abs(np.diff(intensity, axis=0)[winners, index])
    interpolated = np.divide(.50 - intensity[winners, index], denom, out=np.full(len(stations), .5), where=denom > .1)
    fraction = np.clip(interpolated, .14, .86)
    cx = x[winners, index] * (1 - fraction) + x[winners + 1, index] * fraction
    cy = y[winners, index] * (1 - fraction) + y[winners + 1, index] * fraction
    pixels = np.column_stack((np.where(confirmed, cx, np.nan), np.where(confirmed, cy, np.nan)))
    return EdgeTrack(stations, pixels, np.where(confirmed, offset, np.nan), np.where(confirmed, highest, np.nan))


def edge_overlays(track, tone):
    output = []
    active = np.isfinite(track.offset)
    for interval in runs(active):
        if interval.length >= 2:
            source = track.points[interval.selection]
            stride = max(1, len(source) // 260)
            output.append(line(source[::stride], tone=tone))
    return output


def profile_report(picture, setup, options):
    track = line_edge(picture, setup, options)
    usable = np.isfinite(track.offset)
    if np.count_nonzero(usable) < 8:
        raise EvidenceError("The cross-section guide does not follow a visible side edge.")
    fitted = fit_line(track.points)
    _, departures = polynomial_detrend(track.stations, track.offset, options.integer("trend_order", 1, 0, 2))
    report = Result("deflection", "Side profile and deflection", setup.box)
    report.metric("Peak departure", scalar(np.nanmax(np.abs(departures))), "px")
    report.metric("Peak departure", scalar(setup.scale.physical(np.nanmax(np.abs(departures)))), "mm")
    report.metric("Fit direction", scalar(fitted.degrees, 3), "°")
    report.metric("Visible length", scalar(np.mean(usable) * 100, 2), "%")
    report.traces.append(trace("Wall position", formatted_series(track.stations, track.offset), unit="px"))
    report.traces.append(trace("Departure from profile", formatted_series(track.stations, departures), "amber", "px"))
    report.overlays.extend(edge_overlays(track, "violet"))
    included = fitted.along[fitted.included]
    low = fitted.point(np.min(included))
    high = fitted.point(np.max(included))
    report.overlays.append(line([(low.x, low.y), (high.x, high.y)], "Datum", "mint"))
    suspect = np.nanargmax(np.abs(departures))
    sx, sy = track.points[suspect]
    report.overlays.append(dot(sx, sy, "Max. departure", "amber"))
    stride = max(1, len(departures) // 75)
    for i in sorted(set(range(0, len(departures), stride)) | {int(suspect)}):
        report.rows.append({
            "Distance px": scalar(track.stations[i]), "Offset px": scalar(track.offset[i]),
            "Departure px": scalar(departures[i]),
            "Original X": scalar(track.points[i, 0]), "Original Y": scalar(track.points[i, 1]),
            "Response": scalar(track.strength[i]),
        })
    return report


def tracked_width_report(picture, setup, options):
    top = line_edge(picture, setup, options)
    bottom = line_edge(picture, setup, options, reversed_polarity=True)
    floor = options.number("minimum_width", 3, .5, 350)
    ceiling = options.number("maximum_width", 38, floor, 360)
    minimum_run = options.integer("minimum_run", 4, 1, 220)
    width = bottom.offset - top.offset
    usable = np.isfinite(width) & (width > .2)
    if not usable.any():
        raise EvidenceError("No stations show both side walls in the expected order.")
    read = np.where(usable, width, np.nan)
    median = np.nanmedian(read)
    problem = usable & ((read < floor) | (read > ceiling))
    report = Result("face", "Working face width", setup.box)
    report.metric("Median face width", scalar(median), "px")
    report.metric("Median face width", scalar(setup.scale.physical(median)), "mm")
    report.metric("Usable stations", int(np.count_nonzero(usable)))
    report.metric("Unverified stations", int(np.count_nonzero(~usable)))
    report.traces.append(trace("Wall separation", formatted_series(top.stations, read), "mint", "px"))
    report.overlays.extend(edge_overlays(top, "mint"))
    report.overlays.extend(edge_overlays(bottom, "violet"))
    for segment in runs(problem):
        if segment.length < minimum_run:
            continue
        window = segment.selection
        details = read[window]
        ends = [segment.start, segment.stop - 1]
        early = float(top.stations[ends[0]])
        late = float(top.stations[ends[1]])
        start, stop = top.used(np.arange(len(read)) == ends[0])[0], bottom.used(np.arange(len(read)) == ends[1])[0]
        report.overlays.append(line([start, stop], f"{early:.0f}–{late:.0f}", "amber"))
        report.rows.append({
            "From px": scalar(early), "To px": scalar(late),
            "Min px": scalar(np.min(details)), "Max px": scalar(np.max(details)),
            "Finding": "Below width" if np.median(details) < floor else "Above width",
        })
    if not report.rows:
        report.note("No out-of-limit interval meets the minimum run length.")
    return report


def bevel_profile(picture, setup, options):
    start, end = setup.section(minimum=9)
    line_width = options.integer("profile_width", 2, 0, 18)
    along, x, y, image, valid = straight_samples(picture, setup.box, start, end, line_width)
    mean, support = supported_mean(image, valid)
    support_ok = np.isfinite(mean)
    if np.count_nonzero(support_ok) < 8:
        raise EvidenceError("The section has too few opaque samples to measure the bevel.")
    opaque = mean[support_ok]
    low, high = np.percentile(opaque, [8, 92])
    if high - low < .04:
        raise EvidenceError("No reliable intensity step was found along the chosen section.")
    mid = (high + low) / 2
    smoothed = ndimage.median_filter(np.where(support_ok, mean, mid), size=3)
    derivative = np.gradient(smoothed, along)
    direction = options.choice("bevelling", "rising", ("rising", "falling"))
    magnitude = derivative if direction == "rising" else -derivative
    floor = max(options.number("bevel_strength", .02, .005, .8), robust_sigma(magnitude[support_ok]) * 3)
    live = (magnitude >= floor) & support_ok
    regions = sorted(runs(live), key=lambda r: -np.max(magnitude[r.selection]))
    if not regions:
        raise EvidenceError("No bevel transition meets the selected edge level.")
    output = Result("bevel", "Bevel transitions", setup.box)
    output.overlays.append(line([(start.x, start.y), (end.x, end.y)], "Section", "ghost"))
    output.metric("Supported edge groups", len(regions))
    output.metric("Luma step", scalar(high - low), "luma")
    for region in regions[:18]:
        cells = np.arange(region.start, region.stop)
        pivot = int(cells[np.argmax(magnitude[cells])])
        spread = max(0, along[region.stop - 1] - along[region.start])
        px, py = x[line_width, pivot], y[line_width, pivot]
        output.overlays.append(dot(px, py, f"{along[pivot]:.1f}", "amber"))
        output.rows.append({
            "Position px": scalar(along[pivot]), "Original X": scalar(px), "Original Y": scalar(py),
            "Transition width px": scalar(spread), "Transition width mm": scalar(setup.scale.physical(spread)),
            "Response": scalar(magnitude[pivot]), "Luma": scalar(mean[pivot]),
        })
    output.traces.append(trace("Section luma", formatted_series(along, mean), unit="luma"))
    output.traces.append(trace("Signed transition", formatted_series(along, np.where(support > 0, magnitude, np.nan)), "violet", "luma/px"))
    return output


def calibration_report(picture, setup, options):
    ruler_config = getattr(setup, "ruler", None)
    if ruler_config is not None and ruler_config.zero is not None:
        from .ruler import ruler_caliper_report

        base = manual_calibration_report(picture, setup, options, required=False)
        return ruler_caliper_report(picture, setup, options, base)
    return manual_calibration_report(picture, setup, options, required=True)


def manual_calibration_report(picture, setup, options, required=True):
    scale = setup.scale
    start, end = setup.section()
    if required and not scale.mm_per_pixel:
        raise EvidenceError("Enter the known distance between the scale points first.")
    length = start.distance(end)
    angle = np.degrees(np.arctan2(end.y - start.y, end.x - start.x))
    uncertainty = options.number("endpoint_uncertainty", .5, 0, 10)
    result = Result("caliper", "Optical caliper", setup.box)
    result.metric("Measured span", scalar(scale.physical(length)), "mm")
    result.metric("Screen length", scalar(length), "px")
    result.metric("Reference scale", scalar(scale.mm_per_pixel, 7), "mm/px")
    result.metric("Line angle", scalar(angle, 2), "°")
    if scale.mm_per_pixel:
        minimum = max(0, length - 2 * uncertainty) * scale.millimeters / (scale.pixels + 2 * uncertainty)
        if scale.pixels <= 2 * uncertainty:
            maximum = None
        else:
            maximum = (length + 2 * uncertainty) * scale.millimeters / (scale.pixels - 2 * uncertainty)
        result.metric("Placement range", f"{scalar(minimum, 3)} – {scalar(maximum, 3)}" if maximum is not None else "Unbounded", "mm")
    else:
        result.metric("Placement range", "Set reference distance", "")
    for a, b, name, tone in ((start, end, "Measuring span", "mint"), (scale.start, scale.end, "Known scale", "violet")):
        result.overlays.append(line([(a.x, a.y), (b.x, b.y)], name, tone))
        for index, point in enumerate([a, b], start=1):
            sample = picture.point_sample(point, 1)
            result.rows.append({
                "Placement": f"{name} {index}", "Original X": point.x, "Original Y": point.y,
                "Opaque support": sample["support"], "Luma": sample["luma"],
            })
    result.note("Placement range covers endpoint placement only. Photograph perspective requires a separate setup check.")
    return result
