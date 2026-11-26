from dataclasses import dataclass

import numpy as np

from .errors import EvidenceError
from .geometry import Point, runs
from .results import Result, dot, line, scalar, trace
from .sampling import digest, formatted_series, robust_sigma, straight_samples, supported_mean
from .sections import line_edge


@dataclass(frozen=True)
class Cut:
    station: float
    center: Point
    left: Point
    right: Point
    width: float
    floor: float
    reference: float
    visible: float


def _between(a, b, fraction):
    return Point(a.x + (b.x - a.x) * fraction, a.y + (b.y - a.y) * fraction)


def groove_samples(picture, setup, options):
    a, b = setup.section(minimum=25)
    delta = b.distance(a)
    nx, ny = -(b.y - a.y) / delta, (b.x - a.x) / delta
    amount = options.integer("groove_stations", 15, 3, 80)
    reach = options.number("groove_reach", 28, 5, 200)
    required = options.number("groove_contrast", .16, .02, .80)
    inspected = []
    polarity = options.choice("groove_tone", "dark", ("dark", "bright"))
    sign = 1 if polarity == "dark" else -1
    minimum = options.number("groove_width_floor", 3, 1, reach * 2)
    for fraction in np.linspace(.03, .97, amount):
        center = _between(a, b, fraction)
        left = center.moved(-nx * reach, -ny * reach)
        right = center.moved(nx * reach, ny * reach)
        positions, x, y, gray, supported = straight_samples(picture, setup.box, left, right, 1)
        average, counts = supported_mean(gray, supported)
        expected = len(positions)
        if np.count_nonzero(counts) < expected * .65:
            inspected.append((fraction * delta, center, None))
            continue
        shoulder_boxes = np.r_[average[:max(2, expected // 6)], average[-max(2, expected // 6):]]
        shoulder = shoulder_boxes[np.isfinite(shoulder_boxes)]
        if len(shoulder) < 4:
            inspected.append((fraction * delta, center, None))
            continue
        base = float(np.median(shoulder))
        floor = max(required, robust_sigma(shoulder) * 3.3)
        darkness = (base - average) * sign
        marks = runs(np.isfinite(average) & (darkness >= floor))
        middle = expected // 2
        candidates = [span for span in marks if span.start <= middle < span.stop and span.length > minimum]
        if not candidates:
            inspected.append((fraction * delta, center, None))
            continue
        kept = candidates[0]
        if kept.start == 0 or kept.stop >= expected or not np.isfinite(average[[kept.start - 1, kept.stop]]).all():
            inspected.append((fraction * delta, center, None))
            continue
        first = kept.start
        last = kept.stop - 1
        # Cross both walls at half a sample so widths remain comparable
        # between neighboring stations with different raster phases.
        edge_a = _between(Point(x[1, first], y[1, first]), Point(x[1, first - 1], y[1, first - 1]), .5)
        edge_b = _between(Point(x[1, last], y[1, last]), Point(x[1, last + 1], y[1, last + 1]), .5)
        width = edge_a.distance(edge_b)
        measured = Cut(fraction * delta, center, edge_a, edge_b, width,
                       float(np.median(average[kept.selection])), base, np.count_nonzero(counts) / expected)
        inspected.append((fraction * delta, center, measured))
    return inspected


def groove_report(picture, setup, options):
    attempted = groove_samples(picture, setup, options)
    actual = [cut for _, _, cut in attempted if cut is not None]
    if len(actual) < 2:
        raise EvidenceError("Place the guide down the middle of a visible groove.")
    tolerance = options.number("groove_tolerance", 2, .05, 120)
    estimate = float(np.median([cut.width for cut in actual]))
    output = Result("groove", "Guide groove width", setup.box)
    output.metric("Measured stations", len(actual), f"/ {len(attempted)}")
    output.metric("Median opening", scalar(estimate), "px")
    output.metric("Median opening", scalar(setup.scale.physical(estimate)), "mm")
    output.metric("Width span", scalar(np.ptp([cut.width for cut in actual])), "px")
    output.metric("Median wall contrast", scalar(np.median([abs(cut.reference - cut.floor) for cut in actual])), "luma")
    values = []
    for station, position, cut in attempted:
        if cut is None:
            output.overlays.append(dot(position.x, position.y, "Unverified", "ghost"))
            output.rows.append({"Station px": scalar(station), "Width px": None, "Original X": scalar(position.x),
                                "Original Y": scalar(position.y), "Finding": "Unverified"})
            values.append(None)
            continue
        warning = abs(cut.width - estimate) > tolerance
        output.overlays.append(line([(cut.left.x, cut.left.y), (cut.right.x, cut.right.y)],
                                    "", "amber" if warning else "mint"))
        output.rows.append({
            "Station px": scalar(station), "Width px": scalar(cut.width), "Width mm": scalar(setup.scale.physical(cut.width)),
            "Original X": scalar(cut.center.x), "Original Y": scalar(cut.center.y), "Floor luma": scalar(cut.floor),
            "Shoulder luma": scalar(cut.reference), "Valid %": scalar(cut.visible * 100), "Finding": "Review" if warning else "Measured",
        })
        values.append(cut.width)
    output.traces.append(trace("Width along groove", formatted_series([item[0] for item in attempted], values), "mint", "px"))
    return output


def lip_report(picture, setup, options):
    a, b = setup.section(minimum=25)
    track = line_edge(picture, setup, options)
    direction = (b.x - a.x) / a.distance(b), (b.y - a.y) / a.distance(b)
    normal = np.asarray([-direction[1], direction[0]])
    datums = track.points - np.asarray([a.x, a.y])
    values = datums @ normal
    count = len(values)
    datum_fraction = options.number("lip_ends", .17, .05, .4)
    finite = np.isfinite(values)
    end_length = max(4, round(count * datum_fraction))
    if np.count_nonzero(finite[:end_length]) < 3 or np.count_nonzero(finite[-end_length:]) < 3:
        raise EvidenceError("Both end patches must show a supported reference surface.")
    left = np.nanmedian(values[:end_length])
    right = np.nanmedian(values[-end_length:])
    ideal = left + (right - left) * track.stations / track.stations[-1]
    difference = values - ideal
    central = (track.stations >= track.stations[-1] * datum_fraction) & (track.stations <= track.stations[-1] * (1 - datum_fraction))
    if not (central & finite).any():
        raise EvidenceError("The center workpiece has no supported edge along the reference guide.")
    raised = options.choice("lip_polarity", "raised", ("raised", "lowered"))
    departure = difference if raised == "raised" else -difference
    gate = options.number("lip_threshold", 2, .1, 170)
    minimum = options.integer("lip_run", 5, 2, 110)
    output = Result("lip", "Fixture lip and seating step", setup.box)
    output.metric("Start datum offset", scalar(left), "px")
    output.metric("End datum offset", scalar(right), "px")
    output.metric("Largest seating step", digest(departure[central])["max"], "px")
    output.metric("Center support", scalar(np.mean(finite[central]) * 100, 2), "%")
    first = a.moved(normal[0] * left, normal[1] * left)
    second = b.moved(normal[0] * right, normal[1] * right)
    output.overlays.append(line([(first.x, first.y), (second.x, second.y)], "End-patch reference"))
    for interval in runs((departure >= gate) & central):
        if interval.length < minimum:
            continue
        index = interval.start + int(np.nanargmax(departure[interval.selection]))
        raw = track.points[index]
        foot = raw - normal * difference[index]
        output.overlays.append(line([foot, raw], "Seating step", "amber"))
        output.rows.append({
            "Start px": scalar(track.stations[interval.start]), "Through px": scalar(track.stations[interval.stop - 1]),
            "Step px": scalar(departure[index]), "Step mm": scalar(setup.scale.physical(departure[index])),
            "Original X": scalar(raw[0]), "Original Y": scalar(raw[1]), "Response": scalar(track.strength[index]),
        })
    output.metric("Extended step intervals", len(output.rows))
    output.traces.append(trace("Step relative to fixture", formatted_series(track.stations, departure), "amber", "px"))
    return output
