from dataclasses import dataclass

import numpy as np
from scipy import ndimage

from .errors import EvidenceError
from .fitting import fit_circle
from .geometry import Point
from .regions import identify_regions
from .results import Result, dot, line, rectangle, scalar, trace
from .sampling import angle_distance, angle_of, arc, digest, formatted_series, polar_point


@dataclass(frozen=True)
class Seat:
    center: Point
    radius: float
    residual: float
    pixel_area: int
    bounds: object
    estimated: bool


def seat_measurements(picture, setup, options, box=None):
    box = box or setup.box
    values = picture.gray[box.slices]
    visible = picture.valid[box.slices]
    if box.area > 2_200_000:
        raise EvidenceError("Select a smaller seating plate for hole extraction.")
    low = options.number("hole_level", .25, .025, .85)
    opposite = options.choice("holes", "dark", ("dark", "bright"))
    strength = (1 - values) if opposite == "dark" else values
    good = visible & (strength >= (1 - low if opposite == "dark" else low))
    minimum = options.integer("hole_area", 32, 8, 12000)
    diameter_low = options.number("hole_min_diameter", 4, 2, 3000)
    diameter_high = options.number("hole_max_diameter", 68, diameter_low, 3500)
    labels, regions, _ = identify_regions(good, strength, box, minimum, 150, connectivity=4)
    output = []
    for item in regions:
        b = item.box
        if b.x == box.x or b.y == box.y or b.right == box.right or b.bottom == box.bottom:
            continue
        if item.stretch > 1.9 or item.compactness < .52:
            continue
        approximate_diameter = 2 * np.sqrt(item.area / np.pi)
        if not diameter_low <= approximate_diameter <= diameter_high:
            continue
        seat = b.translated(-box.x, -box.y)
        component = labels[seat.slices] == item.label
        contour = component & ~ndimage.binary_erosion(component, structure=np.ones((3, 3)))
        y, x = np.where(contour)
        sample = np.column_stack((b.x + x, b.y + y))
        if len(sample) > 1800:
            sample = sample[np.linspace(0, len(sample) - 1, 1800).astype(int)]
        try:
            fit = fit_circle(sample)
            radius, residue = fit.radius + .45, digest(fit.errors[fit.included])["rms"]
            output.append(Seat(fit.center, radius, residue, item.area, b, False))
        except EvidenceError:
            output.append(Seat(item.center, approximate_diameter / 2, None, item.area, b, True))
    return output


def order_seats(seats, center, datum):
    return sorted(seats, key=lambda seat: (angle_of(center, seat.center) - datum) % 360)


def hole_report(picture, setup, options):
    seats = order_seats(seat_measurements(picture, setup, options), setup.center, setup.phase)
    if not seats:
        raise EvidenceError("This crop contains no complete seat at the selected diameter and contrast.")
    result = Result("seats", "Fastener and dowel holes", setup.box)
    result.metric("Complete openings", len(seats))
    result.metric("Median diameter", scalar(np.median([seat.radius * 2 for seat in seats])), "px")
    result.metric("Fit available", sum(not seat.estimated for seat in seats))
    for index, seat in enumerate(seats, start=1):
        name = f"H{index:02d}"
        tone = "violet" if seat.estimated else "mint"
        result.overlays.extend([arc(seat.center, 0, 360, seat.radius, name, tone), dot(seat.center.x, seat.center.y, tone=tone)])
        distance = setup.center.distance(seat.center)
        result.rows.append({
            "Seat": name, "Original X": scalar(seat.center.x), "Original Y": scalar(seat.center.y),
            "Diameter px": scalar(seat.radius * 2), "Diameter mm": scalar(setup.scale.physical(seat.radius * 2)),
            "Distance from datum px": scalar(distance), "Circle residual px": scalar(seat.residual),
            "Original opening area px²": seat.pixel_area,
            "Method": "Area estimate" if seat.estimated else "Edge fit",
        })
    return result


def bolt_pattern(picture, setup, options):
    minimum = options.number("pattern_start", setup.inner, 1, 14000)
    maximum = options.number("pattern_end", setup.outer, minimum + 1, 18000)
    candidates = seat_measurements(picture, setup, options)
    seats = [seat for seat in candidates if minimum <= setup.center.distance(seat.center) <= maximum]
    if len(seats) < 3:
        raise EvidenceError("A bolt-circle fit requires at least three detected openings in the radius range.")
    return order_seats(seats, setup.center, setup.phase)


def fit_pattern(seats, setup):
    points = np.asarray([[seat.center.x, seat.center.y] for seat in seats])
    fit = fit_circle(points, 4, 3, minimum=3)
    center_x, center_y = fit.center.x - setup.center.x, fit.center.y - setup.center.y
    return fit, center_x, center_y


def bolt_report(picture, setup, options):
    seats = bolt_pattern(picture, setup, options)
    fit, dx, dy = fit_pattern(seats, setup)
    reference_count = options.integer("hole_count", len(seats), 3, 360)
    ideal = 360 / reference_count
    reference = angle_of(fit.center, seats[0].center)
    result = Result("bolt", "Bolt pattern", setup.box)
    result.metric("Pitch-circle diameter", scalar(2 * fit.radius), "px")
    result.metric("Pitch-circle diameter", scalar(setup.scale.physical(2 * fit.radius)), "mm")
    result.metric("Offset from shaft", scalar(np.hypot(dx, dy)), "px")
    result.metric("Supported seats", len(seats), f"/ {reference_count}")
    result.metric("Observed coverage", scalar(fit.coverage, 3), "°")
    result.overlays.extend([
        arc(fit.center, 0, 360, fit.radius, "Fitted bolt circle"),
        dot(fit.center.x, fit.center.y, "Pattern center"),
        dot(setup.center.x, setup.center.y, "Shaft", "violet"),
    ])
    offsets = []
    for index, seat in enumerate(seats, start=1):
        heading = angle_of(fit.center, seat.center)
        bucket = round(((heading - reference) % 360) / ideal)
        nominal = (reference + bucket * ideal) % 360
        angular_error = float(angle_distance(heading, nominal))
        radial_error = fit.center.distance(seat.center) - fit.radius
        status = abs(angular_error) > ideal * .12 or abs(radial_error) > 2.5
        mark = polar_point(fit.center, nominal, fit.radius)
        tone = "amber" if status else "mint"
        offsets.append((heading, radial_error))
        result.overlays.append(line([(mark.x, mark.y), (seat.center.x, seat.center.y)], f"H{index:02d}", tone))
        result.rows.append({
            "Opening": index, "Slot": bucket % reference_count + 1, "Azimuth °": scalar(heading),
            "Angular error °": scalar(angular_error), "Radial error px": scalar(radial_error),
            "Original X": scalar(seat.center.x), "Original Y": scalar(seat.center.y),
        })
    result.traces.append(trace("Radial departure", formatted_series(*zip(*offsets)), "violet", "px"))
    if fit.coverage < 170:
        result.note("The selected holes cover less than half of the estimated circle.", "warning")
    return result


def bearing_report(picture, setup, options):
    seats = seat_measurements(picture, setup, options)
    if not seats:
        raise EvidenceError("No complete bore is visible in the housing crop.")
    use = sorted(seats, key=lambda seat: setup.center.distance(seat.center))[:2]
    result = Result("bearing", "Bearing seat fit", setup.box)
    tolerance = options.number("seat_tolerance", 1.5, .01, 50)
    width = options.number("shaft_diameter", 40, .2, 2000)
    for index, seat in enumerate(use, start=1):
        diameter = 2 * seat.radius
        clearance = diameter - width
        radial = setup.center.distance(seat.center)
        measured = "Interference" if clearance < -tolerance else "Too loose" if clearance > tolerance else "Within fit band"
        tone = "mint" if measured == "Within fit band" else "amber"
        result.overlays.append(rectangle(seat.bounds, f"Seat {index}", tone))
        result.overlays.append(arc(seat.center, 0, 360, width / 2, "Shaft", "violet"))
        result.overlays.append(arc(seat.center, 0, 360, seat.radius, "Measured seat", tone))
        result.rows.append({
            "Seat": index, "Relative fit": measured, "Opening diameter px": scalar(diameter),
            "Diametral clearance px": scalar(clearance), "Diametral clearance mm": scalar(setup.scale.physical(clearance)),
            "Center shift px": scalar(radial), "Original X": scalar(seat.center.x), "Original Y": scalar(seat.center.y),
        })
    result.metric("Opening diameter", result.rows[0]["Opening diameter px"], "px")
    result.metric("Closest seat", result.rows[0]["Relative fit"])
    result.metric("Clearance", result.rows[0]["Diametral clearance px"], "px")
    return result
