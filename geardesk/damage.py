from dataclasses import dataclass

import numpy as np
from .errors import EvidenceError
from .geometry import Point
from .outline import wrap_components
from .regions import identify_regions
from .results import Result, dot, line, rectangle, scalar, trace
from .sampling import angle_distance, arc, formatted_series, outline_chunks, polar_point, sampled_outline
from .surface import normalized_blur
from .teeth import inspect_teeth


@dataclass(frozen=True)
class SectorDamage:
    angle: float
    original: Point
    expected: Point
    depth: float


def reference_tips(teeth, minimum):
    depths = np.asarray([tooth.outer for tooth in teeth])
    if len(depths) < minimum:
        raise EvidenceError("Too few visible teeth for a local tip reference.")
    median = np.median(depths)
    top = depths[depths >= median - 1]
    if len(top) >= minimum:
        median = np.median(top)
    return float(median)


def missing_tip_intervals(picture, setup, options):
    ring, readings, _, teeth = inspect_teeth(picture, setup, options)
    min_teeth = options.integer("reference_teeth", 5, 3, 120)
    level = reference_tips(teeth, min_teeth)
    release = options.number("tip_depth", 3, .25, 350)
    width = options.number("tip_band", .30, .1, .8)
    result = Result("chips", "Tip loss survey", setup.box)
    areas = []
    for item in teeth:
        nearby = np.abs(angle_distance(ring.angles, item.angle)) <= max(ring.step * 2, item.span * width)
        indices = np.flatnonzero(nearby)
        if len(indices) < 3:
            continue
        active = indices[np.isfinite(readings[indices])]
        if len(active) < len(indices) * .66:
            areas.append((item, None, len(active), len(indices)))
            continue
        # The median over the central tooth support is less sensitive to one
        # surviving bright burr than the outermost radius alone.
        tip = float(np.median(readings[active]))
        amount = max(0.0, level - tip)
        deep = active[np.argmin(readings[active])]
        alpha = float(ring.angles[deep])
        feature = SectorDamage(
            alpha, polar_point(ring.center, alpha, float(readings[deep])),
            polar_point(ring.center, alpha, level), amount,
        )
        areas.append((item, feature, len(active), len(indices)))
    if not areas:
        raise EvidenceError("None of the teeth has enough samples in its central crest window.")
    return result, ring, areas, level, release


def chips_report(picture, setup, options):
    result, ring, measured, median, cut = missing_tip_intervals(picture, setup, options)
    valid = [feature for _, feature, _, _ in measured if feature is not None]
    result.metric("Crest reference", scalar(median), "px")
    result.metric("Tip loss flags", sum(feature.depth >= cut for feature in valid))
    result.metric("Supported crests", len(valid), f"/ {len(measured)}")
    result.metric("Largest measured loss", scalar(max((v.depth for v in valid), default=0)), "px")
    result.overlays.append(arc(ring.center, 0, 360, median, "Reference crest", "ghost"))
    for item, feature, supported, total in measured:
        name = f"T{item.index:02d}"
        if feature is None:
            grade = "Unavailable"
            amount = None
            source = None
        else:
            amount = feature.depth
            grade = "Loss" if feature.depth >= cut else "Measured"
            source = feature.original
            if feature.depth >= cut:
                result.overlays.append(line([(source.x, source.y), (feature.expected.x, feature.expected.y)], name, "amber"))
        result.rows.append({
            "Tooth": name, "Crest loss px": scalar(amount), "Crest loss mm": scalar(setup.scale.physical(amount)),
            "Angular evidence °": scalar(feature.angle) if feature else None,
            "Original x": scalar(source.x) if source else None, "Original y": scalar(source.y) if source else None,
            "Support": f"{supported}/{total}", "Finding": grade,
        })
    result.traces.append(trace("Crest loss by observed tooth", formatted_series([item.index for item, _, _, _ in measured], [
        feature.depth if feature is not None else None for _, feature, _, _ in measured
    ]), "amber", "px"))
    return result


def material_mask(picture, setup, options):
    ring, distances, _ = sampled_outline(picture, setup, options)
    valid = np.isfinite(distances)
    if np.count_nonzero(valid) < 40:
        raise EvidenceError("The visible contour does not cover enough of the workpiece for this survey.")
    ordered = np.argsort(ring.angles)
    circle = ring.angles[ordered]
    measured = distances[ordered]
    detected = valid[ordered]
    boundary = np.where(detected, measured, 0)
    y, x = np.ogrid[setup.box.y:setup.box.bottom, setup.box.x:setup.box.right]
    dx, dy = x - ring.center.x, y - ring.center.y
    distance = np.hypot(dx, dy)
    angles = np.degrees(np.arctan2(dy, dx)) % 360
    indexes = np.searchsorted(circle, angles, side="right") - 1
    indexes %= len(circle)
    following = (indexes + 1) % len(circle)
    toward = ((angles - circle[indexes]) % 360) / ring.step
    profiles = boundary[indexes] * (1 - toward) + boundary[following] * toward
    constrained = detected[indexes] & detected[following]
    gap = profiles - distance
    return constrained, gap, distance


def crack_mask(picture, setup, options):
    box = setup.box
    if box.area > 2_200_000:
        raise EvidenceError("Use a smaller wheel crop for scoring near the root band.")
    known, edge_distance, distance = material_mask(picture, setup, options)
    low = options.number("root_inset", 4, 1, 300)
    high = options.number("root_reach", 20, low + 1, 440)
    min_relative = options.number("root_radius", setup.inner, 1, setup.outer)
    gray, valid = picture.gray[box.slices], picture.valid[box.slices]
    response, weights = normalized_blur(gray, valid, options.number("crack_sigma", 2.8, 1, 20))
    below = np.maximum(0, response - gray)
    evidence = valid & known & (edge_distance >= low) & (edge_distance <= high)
    evidence &= (weights >= .9) & (distance >= min_relative)
    threshold = options.number("crack_contrast", .11, .02, .6)
    select = evidence & (below >= threshold)
    label, regions, total = identify_regions(select, below, box, options.integer("crack_area", 5, 2, 460), 90)
    return label, evidence, regions, total


def crack_report(picture, setup, options):
    labels, support, regions, total = crack_mask(picture, setup, options)
    result = Result("cracks", "Root-band crack indications", setup.box)
    minimum = options.number("crack_length", 8, 3, 280)
    ratio = options.number("crack_stretch", 2.3, 1.1, 12)
    interest = [region for region in regions if region.major >= minimum and region.stretch >= ratio]
    result.metric("Candidate lines", len(interest), tone="amber" if interest else "mint")
    result.metric("Examined root band", int(np.count_nonzero(support)), "px²")
    result.metric("Root-band evidence", scalar(np.mean(support) * 100, 3), "% of crop")
    for i, region in enumerate(interest, start=1):
        label = f"K{i:02d}"
        local = region.box.translated(-setup.box.x, -setup.box.y)
        support_area = int(np.count_nonzero(labels[local.slices] == region.label))
        data = region.row(label, setup.scale)
        heading = np.degrees(np.arctan2(region.center.y - setup.center.y, region.center.x - setup.center.x)) % 360
        data["Wheel azimuth °"] = scalar(heading)
        data["Labeled pixels"] = support_area
        result.rows.append(data)
        result.overlays.append(rectangle(region.box, label, "amber"))
    if total > 90:
        result.note("Crop or raise the contrast to inspect small candidates beyond the 90 largest indications.", "warning")
    result.note("Dark line indications should be checked under a second light direction.")
    return result


def burr_report(picture, setup, options):
    ring, radii, strength = sampled_outline(picture, setup, options)
    tooth_ref = options.number("outer_reference", (setup.outer + setup.inner) / 2, setup.inner, setup.outer)
    threshold = options.number("burr_height", 3.5, .25, 200)
    longest = options.number("burr_arc", 6.5, 1, 45)
    contour = np.isfinite(radii)
    extrusions = wrap_components(contour & (radii >= tooth_ref + threshold))
    result = Result("burr", "Raised edge and burrs", setup.box)
    result.overlays.append(arc(ring.center, 0, 360, tooth_ref, "Clear radius", "ghost"))
    result.overlays.extend(outline_chunks(ring.center, ring.angles, radii, "mint"))
    covered = np.count_nonzero(contour)
    result.metric("Supported contour", scalar(covered / len(contour) * 100, 2), "%")
    for cells in extrusions:
        spread = len(cells) * ring.step
        if spread > longest:
            continue
        maximum = cells[np.argmax(radii[cells])]
        point = polar_point(ring.center, float(ring.angles[maximum]), float(radii[maximum]))
        rise = radii[maximum] - tooth_ref
        result.overlays.append(dot(point.x, point.y, f"+{rise:.1f}", "amber"))
        result.rows.append({
            "Original X": scalar(point.x), "Original Y": scalar(point.y),
            "Azimuth °": scalar(ring.angles[maximum]), "Angular width °": scalar(spread),
            "Rise px": scalar(rise), "Rise mm": scalar(setup.scale.physical(rise)),
            "Edge response": scalar(strength[maximum]),
        })
    result.metric("Narrow protrusions", len(result.rows), tone="amber" if result.rows else "mint")
    result.traces.append(trace("Rise above clearance", formatted_series(ring.angles, radii - tooth_ref), "amber", "px"))
    return result
