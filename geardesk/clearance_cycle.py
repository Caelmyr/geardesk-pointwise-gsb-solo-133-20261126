from dataclasses import dataclass
from math import cos, radians, sin

import numpy as np

from .errors import EvidenceError
from .mesh import measured_axis
from .results import Result, dot, line, scalar, trace
from .sampling import formatted_series, polar_point, sampled_outline


@dataclass(frozen=True)
class Boundary:
    angles: np.ndarray
    distances: np.ndarray
    step: float

    def interpolate(self, target):
        angles = self.angles
        index = (np.searchsorted(angles, target, side="right") - 1) % len(angles)
        next_index = (index + 1) % len(angles)
        lower, upper = self.distances[index], self.distances[next_index]
        if not np.isfinite(lower + upper):
            return None
        fraction = ((target - angles[index]) % 360) / self.step
        return float(lower * (1 - fraction) + upper * fraction)


def _series(picture, setup, options):
    first, own, _ = sampled_outline(picture, setup, options)
    next_ring, other, _ = sampled_outline(
        picture, setup, options, setup.mate,
        options.number("mate_inner", setup.radius_mate * .68, 2, setup.radius_mate - 1),
        options.number("mate_outer", setup.radius_mate * 1.14, setup.radius_mate, 12000),
    )
    a, b = np.argsort(first.angles), np.argsort(next_ring.angles)
    return Boundary(first.angles[a], own[a], first.step), Boundary(next_ring.angles[b], other[b], next_ring.step)


def angle_sweep(picture, setup, options):
    driver, driven = _series(picture, setup, options)
    orientation, distance = measured_axis(setup)
    pinion_count = options.integer("driver_teeth", 24, 6, 240)
    driven_count = options.integer("mate_teeth", 18, 6, 240)
    from_angle = options.number("phase_from", 0, -360, 360)
    through = options.number("phase_length", 360 / pinion_count, 1, 90)
    current = options.integer("phase_steps", 36, 8, 144)
    sweep = np.linspace(from_angle, from_angle + through, current)
    remainder = []
    for rotation in sweep:
        mate_motion = rotation * pinion_count / driven_count
        point_a = (orientation - rotation) % 360
        point_b = (orientation + 180 + mate_motion) % 360
        a = driver.interpolate(point_a)
        b = driven.interpolate(point_b)
        if a is None or b is None:
            remainder.append((float(rotation), point_a, point_b, a, b, None))
        else:
            remainder.append((float(rotation), point_a, point_b, a, b, distance - a - b))
    return orientation, distance, remainder


def phase_report(picture, setup, options):
    axis, distance, evidence = angle_sweep(picture, setup, options)
    supported = [row for row in evidence if row[-1] is not None]
    if not supported:
        raise EvidenceError("The surveyed rotation never shows a jointly supported axial reading.")
    threshold = options.number("cycle_clearance", 1, 0, 180)
    output = Result("phasecycle", "Axial clearance through one mesh cycle", setup.box)
    worst = min(supported, key=lambda item: item[-1])
    best = max(supported, key=lambda item: item[-1])
    bad = sum(row[-1] < threshold for row in supported)
    output.metric("Minimum projected gap", scalar(worst[-1]), "px", "amber" if worst[-1] < threshold else "mint")
    output.metric("Minimum projected gap", scalar(setup.scale.physical(worst[-1])), "mm")
    output.metric("Largest projected gap", scalar(best[-1]), "px")
    output.metric("Measured positions", len(supported), f"/ {len(evidence)}")
    output.metric("Below clearance", bad)
    output.metric("Minimum at angle", scalar(worst[0], 3), "°")
    own_gap = []
    position = []
    for heading, angle_a, angle_b, a, b, clearance in evidence:
        position.append(heading)
        own_gap.append(clearance)
        output.rows.append({
            "Driver motion °": scalar(heading), "Driver source °": scalar(angle_a), "Mating source °": scalar(angle_b),
            "Driver radius px": scalar(a), "Mating radius px": scalar(b), "Projected gap px": scalar(clearance),
            "Projected gap mm": scalar(setup.scale.physical(clearance)),
            "Finding": "No joint evidence" if clearance is None else "Review" if clearance < threshold else "Measured",
        })
    for label, measurement, tone in (("Minimum", worst, "amber"), ("Maximum", best, "violet")):
        _, angle_a, angle_b, a, b, clearance = measurement
        pa = polar_point(setup.center, angle_a, a)
        pb = polar_point(setup.mate, angle_b, b)
        output.overlays.extend([dot(pa.x, pa.y, f"{label} driver", tone), dot(pb.x, pb.y, f"{label} mate", tone)])
    output.overlays.append(line([(setup.center.x, setup.center.y), (setup.mate.x, setup.mate.y)], "Shaft axis", "ghost"))
    output.traces.append(trace("Projected gap", formatted_series(position, own_gap), "amber", "px"))
    output.note("This sweep compares the two tooth envelopes on the shaft axis. Verify any flagged angle on the fixture.")
    return output


def clearance_shell(picture, setup, options):
    axis, distance = measured_axis(setup)
    first, other = _series(picture, setup, options)
    intervals = options.integer("shell_samples", 46, 8, 100)
    width = options.number("shell_width", 22, 4, 48)
    factory = options.number("shell_min", 2, 0, 125)
    output = Result("shell", "Mating side envelopes", setup.box)
    output.overlays.append(line([(setup.center.x, setup.center.y), (setup.mate.x, setup.mate.y)], "Assembly datum", "ghost"))
    row_phase, measured_gaps = [], []
    for shift in np.linspace(-width, width, intervals):
        a_angle = (axis + shift) % 360
        radius = first.interpolate(a_angle)
        if radius is None:
            continue
        tangent = sin(radians(shift)) * radius
        target = -float(shift)
        for _ in range(6):
            mate_r = other.interpolate((axis + 180 + target) % 360)
            if mate_r is None or abs(tangent) > mate_r:
                break
            proposal = -float(np.degrees(np.arcsin(tangent / mate_r)))
            if abs(target - proposal) <= .05:
                target = proposal
                break
            target = proposal
        b_angle = (axis + 180 + target) % 360
        match = other.interpolate(b_angle)
        if match is None or abs(sin(radians(target)) * match + tangent) > .70:
            continue
        projected = distance - radius * cos(radians(shift)) - match * cos(radians(target))
        initial = polar_point(setup.center, a_angle, radius)
        ending = polar_point(setup.mate, b_angle, match)
        rejected = projected < factory
        row_phase.append(tangent)
        measured_gaps.append(projected)
        output.overlays.append(line([(initial.x, initial.y), (ending.x, ending.y)], tone="amber" if rejected else "mint"))
        output.rows.append({
            "Lateral position px": scalar(tangent), "Gap px": scalar(projected),
            "Gap mm": scalar(setup.scale.physical(projected)), "Driver X": scalar(initial.x),
            "Driver Y": scalar(initial.y), "Mate X": scalar(ending.x), "Mate Y": scalar(ending.y),
            "Finding": "Review" if rejected else "Measured",
        })
    if not measured_gaps:
        raise EvidenceError("The two radial traces have no matching side positions in the chosen window.")
    sorted_measurements = sorted(zip(row_phase, measured_gaps))
    output.metric("Measured side positions", len(measured_gaps), f"/ {intervals}")
    output.metric("Smallest side separation", scalar(min(measured_gaps)), "px")
    output.metric("Smallest side separation", scalar(setup.scale.physical(min(measured_gaps))), "mm")
    output.metric("Below allowance", sum(value < factory for value in measured_gaps))
    output.traces.append(trace("Axial gap by lateral position", formatted_series(*zip(*sorted_measurements)), "amber", "px"))
    return output
