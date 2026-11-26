from dataclasses import dataclass
from math import atan2, degrees

import numpy as np

from .errors import EvidenceError
from .geometry import Box, Point
from .results import Result, dot, line, scalar, trace
from .sampling import digest, formatted_series, robust_sigma


@dataclass(frozen=True)
class Shift:
    centers: tuple
    x: int
    y: int
    score: float
    support: int
    runner_gap: float


def patch_offset(image, repeat, center, expected, patch_radius, search):
    x0, y0 = round(center.x) - patch_radius, round(center.y) - patch_radius
    x1, y1 = round(expected.x) - patch_radius, round(expected.y) - patch_radius
    side = 2 * patch_radius + 1
    origin = Box(x0, y0, side, side)
    if origin.clamp_to(image.width, image.height) != origin:
        return None
    initial = image.gray[origin.slices]
    base_mask = image.valid[origin.slices]
    limit = side * side * .78
    if np.count_nonzero(base_mask) < limit or robust_sigma(initial[base_mask]) < .012:
        return None
    candidates = []
    for dy in range(-search, search + 1):
        for dx in range(-search, search + 1):
            second_box = Box(x1 + dx, y1 + dy, side, side)
            if second_box.clamp_to(repeat.width, repeat.height) != second_box:
                continue
            valid = base_mask & repeat.valid[second_box.slices]
            area = np.count_nonzero(valid)
            if area < limit:
                continue
            a = initial[valid]
            b = repeat.gray[second_box.slices][valid]
            da, db = a - np.mean(a), b - np.mean(b)
            den = np.linalg.norm(da) * np.linalg.norm(db)
            if den > 1e-6:
                value = float(da @ db / den)
                candidates.append((value, dx, dy, int(area)))
    if not candidates:
        return None
    ranked = sorted(candidates, key=lambda item: (-item[0], abs(item[1]) + abs(item[2]), item[2], item[1]))
    best, dx, dy, support = ranked[0]
    second = next((row for row in ranked[1:] if max(abs(row[1] - dx), abs(row[2] - dy)) >= 2), None)
    gap = best - second[0] if second is not None else 1.
    return Shift((center, expected.moved(dx, dy)), dx, dy, best, support, gap)


def datum_grid(picture, reference, setup, options):
    crop = setup.box
    columns = options.integer("grid_columns", 4, 2, 8)
    rows = options.integer("grid_rows", 3, 2, 6)
    reach = options.integer("patch_side", 9, 5, 30)
    search = options.integer("search_pixels", 7, 1, 14)
    start_x, stop_x = crop.x + reach + 1, crop.right - reach - 2
    start_y, stop_y = crop.y + reach + 1, crop.bottom - reach - 2
    if start_x >= stop_x or start_y >= stop_y:
        raise EvidenceError("Widen the matching crop or reduce the reference patch radius.")
    ref_x = setup.mate.x - setup.center.x
    ref_y = setup.mate.y - setup.center.y
    xs = np.linspace(start_x, stop_x, columns)
    ys = np.linspace(start_y, stop_y, rows)
    output = []
    confidence = options.number("correlation", .82, .25, .999)
    separation = options.number("minimum_gap", .035, .001, .3)
    for row in ys:
        for column in xs:
            source = Point(round(column), round(row))
            expected = source.moved(round(ref_x), round(ref_y))
            found = patch_offset(picture, reference, source, expected, reach, search)
            if found is None:
                output.append((source, None, "Unavailable"))
            elif found.score < confidence or found.runner_gap < separation:
                output.append((source, found, "Ambiguous"))
            elif max(abs(found.x), abs(found.y)) == search:
                output.append((source, found, "Search limit"))
            else:
                output.append((source, found, "Accepted"))
    return output


def shift_report(picture, reference, setup, options, reference_id):
    events = datum_grid(picture, reference, setup, options)
    accepted = [match for _, match, status in events if status == "Accepted"]
    report = Result("shift", "Fixture slip between photographs", setup.box)
    report.metric("Reliable stations", len(accepted), f"/ {len(events)}")
    report.metric("Unresolved matches", sum(message == "Ambiguous" for _, _, message in events))
    report.metric("At search limit", sum(message == "Search limit" for _, _, message in events))
    if accepted:
        median = np.median([(item.x, item.y) for item in accepted], axis=0)
        rms = np.sqrt(np.mean([(item.x - median[0]) ** 2 + (item.y - median[1]) ** 2 for item in accepted]))
        report.metric("Horizontal slip", scalar(median[0]), "px")
        report.metric("Vertical slip", scalar(median[1]), "px")
        report.metric("Typical deviation", scalar(rms), "px")
        report.metric("Physical translation", scalar(setup.scale.physical(np.linalg.norm(median))), "mm")
    else:
        report.note("No source patch produced an unambiguous supported correspondence.", "warning")
    for index, (primary, match, state) in enumerate(events, start=1):
        second = match.centers[1] if match else None
        x = primary.x + (match.x if match else 0)
        y = primary.y + (match.y if match else 0)
        color = "mint" if state == "Accepted" else "amber" if match else "ghost"
        report.overlays.extend([
            dot(primary.x, primary.y, f"F{index:02d}", color),
            line([(primary.x, primary.y), (x, y)], tone=color),
        ])
        report.rows.append({
            "Station": index, "Primary X": primary.x, "Primary Y": primary.y,
            "Repeat X": second.x if second else None, "Repeat Y": second.y if second else None,
            "Shift X px": match.x if match and state == "Accepted" else None,
            "Shift Y px": match.y if match and state == "Accepted" else None,
            "Correlation": scalar(match.score) if match else None,
            "Gap to alternative": scalar(match.runner_gap) if match else None,
            "Evidence": state,
        })
    report.payload = {"reference": reference_id}
    return report


def skid_report(picture, reference, setup, options, reference_id):
    events = datum_grid(picture, reference, setup, options)
    accepted = [read for _, read, status in events if status == "Accepted"]
    if len(accepted) < 5:
        raise EvidenceError("Use five or more accurately matched stations to distinguish local movement.")
    source = np.asarray([[row.centers[0].x, row.centers[0].y] for row in accepted])
    displacement = np.asarray([[row.x, row.y] for row in accepted])
    stationary = np.median(displacement, axis=0)
    relative = displacement - stationary
    length = np.linalg.norm(relative, axis=1)
    tolerance = options.number("skid_threshold", 2, .2, 14)
    report = Result("skid", "Local movement under load", setup.box)
    report.metric("Reliable stations", len(accepted), f"/ {len(events)}")
    report.metric("Median rigid shift x", scalar(stationary[0]), "px")
    report.metric("Median rigid shift y", scalar(stationary[1]), "px")
    report.metric("Largest local movement", digest(length)["max"], "px")
    report.metric("Local movement flags", int(np.count_nonzero(length >= tolerance)))
    for i, ((x, y), (dx, dy), amount, match) in enumerate(zip(source, relative, length, accepted), start=1):
        main = amount >= tolerance
        report.overlays.append(line([(x, y), (x + dx * 5, y + dy * 5)], f"L{i:02d}" if main else "", "amber" if main else "mint"))
        angle = degrees(atan2(dy, dx)) if amount else None
        report.rows.append({
            "Station": i, "Original X": x, "Original Y": y, "Local change px": scalar(amount),
            "Change mm": scalar(setup.scale.physical(amount)), "Direction °": scalar(angle),
            "Match confidence": scalar(match.score), "Finding": "Movement" if main else "Within allowance",
        })
    report.traces.append(trace("Local movement after rigid shift", formatted_series(np.arange(1, len(accepted) + 1), length), "amber", "px"))
    report.payload = {"reference": reference_id}
    report.note("Arrow lengths are displayed at five times the reported pixel displacement.")
    return report
