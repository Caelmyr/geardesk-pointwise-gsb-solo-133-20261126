from dataclasses import dataclass

import numpy as np
from .errors import EvidenceError
from .geometry import Box, Point, runs
from .regions import identify_regions, relative_color, visible_colors
from .results import Result, dot, line, rectangle, scalar, trace
from .sampling import formatted_series


@dataclass(frozen=True)
class Impression:
    bounds: Box
    visible: np.ndarray
    color: np.ndarray
    binary: np.ndarray

    @property
    def coverage(self):
        return np.count_nonzero(self.binary) / np.count_nonzero(self.visible)

    def column_ratio(self):
        total = np.count_nonzero(self.visible, axis=0)
        marked = np.count_nonzero(self.binary, axis=0)
        return np.divide(marked, total, out=np.full(len(total), np.nan), where=total > 0)

    def row_ratio(self):
        total = np.count_nonzero(self.visible, axis=1)
        marked = np.count_nonzero(self.binary, axis=1)
        return np.divide(marked, total, out=np.full(len(total), np.nan), where=total > 0)

    def mean_contact(self):
        local_y, local_x = np.nonzero(self.binary)
        return Point(self.bounds.x + np.mean(local_x), self.bounds.y + np.mean(local_y)) if len(local_x) else None


def impression(picture, setup, options):
    box = setup.box.require_size(12, 12, "Contact face")
    channels, visible = visible_colors(picture, box)
    red, green, blue, value, saturation = relative_color(channels)
    mode = options.choice("compound", "blue", ("blue", "red", "bright"))
    if mode == "blue":
        score = blue - np.maximum(red, green * .92)
    elif mode == "red":
        score = red - np.maximum(blue, green * .92)
    else:
        score = value - .36
    active = visible & (score >= options.number("compound_delta", .15, .025, .65))
    if mode != "bright":
        active &= saturation > .16
    min_area = options.integer("patch_area", 9, 2, 2400)
    connected, regions, total = identify_regions(active, score, box, min_area, 140)
    if total > 140:
        raise EvidenceError("Too many color specks remain. Raise the threshold or select one contact face.")
    marked = np.isin(connected, [region.label for region in regions])
    return Impression(box, visible, score, marked), regions


def contact_regions_report(picture, setup, options):
    contact, regions = impression(picture, setup, options)
    box = contact.bounds
    center = contact.mean_contact()
    result = Result("contact", "Contact impression", box)
    covered = np.count_nonzero(contact.binary)
    result.metric("Contact coverage", scalar(100 * contact.coverage, 2), "%")
    result.metric("Contact area", int(covered), "px²")
    result.metric("Contact area", scalar(setup.scale.area(covered)), "mm²")
    result.metric("Examined area", scalar(np.mean(contact.visible) * 100, 2), "%")
    result.metric("Contact patches", len(regions))
    result.overlays.append(rectangle(box, "Face crop", "ghost"))
    if center is not None:
        result.overlays.append(dot(center.x, center.y, "Area center", "amber"))
        result.metric("Center across face", scalar(100 * (center.x - box.x) / (box.width - 1)), "%")
        result.metric("Center from top", scalar(100 * (center.y - box.y) / (box.height - 1)), "%")
    for index, patch in enumerate(regions[:65], start=1):
        label = f"C{index:02d}"
        result.overlays.append(rectangle(patch.box, label, "mint"))
        result.rows.append(patch.row(label, setup.scale))
    result.traces.append(trace(
        "Coverage across face", formatted_series(np.arange(box.x, box.right), contact.column_ratio() * 100), "mint", "%",
    ))
    result.traces.append(trace(
        "Coverage by height", formatted_series(np.arange(box.y, box.bottom), contact.row_ratio() * 100), "violet", "%",
    ))
    if not regions:
        result.note("No patch meets the selected color and area criteria.", "warning")
    return result


def contact_mask(picture, setup, options):
    detected, _ = impression(picture, setup, options)
    return np.where(detected.binary, 2, np.where(detected.visible, 1, 0)).astype(np.uint8)


def slice_bounds(index, sections, length):
    return int(round(index * length / sections)), int(round((index + 1) * length / sections))


def edge_lanes_report(picture, setup, options):
    detected, _ = impression(picture, setup, options)
    bounds = detected.bounds
    inset = options.number("edge_band", .13, .03, .32)
    chunks = options.integer("segments", 6, 2, 36)
    border = max(1, round(inset * bounds.width))
    if chunks * 2 > bounds.height:
        raise EvidenceError("Use fewer stations for this contact face height.")
    result = Result("loading", "Flank edge loading", bounds)
    zones = [
        ("Toe lane", slice(0, border), "amber"),
        ("Center lane", slice(border, bounds.width - border), "mint"),
        ("Heel lane", slice(bounds.width - border, bounds.width), "violet"),
    ]
    lane_profiles = {name: [] for name, _, _ in zones}
    stations = []
    possible = 0
    gate = options.number("lane_threshold", .30, .01, .99)
    for t in range(chunks):
        a, b = slice_bounds(t, chunks, bounds.height)
        station = bounds.y + (a + b - 1) / 2
        stations.append(station)
        row = {"Station": t + 1, "Original Y": scalar(station)}
        outside = []
        for name, side, tone in zones:
            opacity = detected.visible[a:b, side]
            count = np.count_nonzero(opacity)
            marked = np.count_nonzero(detected.binary[a:b, side])
            share = marked / count if count and count >= opacity.size * .50 else None
            lane_profiles[name].append(share * 100 if share is not None else None)
            outline = Box(bounds.x + side.start, bounds.y + a, side.stop - side.start, b - a)
            row[name + " %"] = scalar(share * 100) if share is not None else None
            if name != "Center lane" and share is not None and share >= gate:
                outside.append(name)
                result.overlays.append(rectangle(outline, f"{t + 1}", tone))
        possible += bool(outside)
        row["Finding"] = " / ".join(outside) if outside else "No edge flag"
        result.rows.append(row)
    for name, _, tone in zones:
        result.traces.append(trace(name, formatted_series(stations, lane_profiles[name]), tone, "%"))
    result.metric("Edge-loaded stations", possible, f"/ {chunks}")
    result.metric("Toe band width", border, "px")
    result.metric("Flag threshold", scalar(gate * 100), "%")
    result.overlays.extend([
        line([(bounds.x + border, bounds.y), (bounds.x + border, bounds.bottom)], "Toe limit", "amber"),
        line([(bounds.right - border, bounds.y), (bounds.right - border, bounds.bottom)], "Heel limit", "violet"),
    ])
    return result


def contact_probe(picture, setup, options, point):
    detected, regions = impression(picture, setup, options)
    if not detected.bounds.contains(point.x, point.y):
        return {"Contact position": "Outside inspected face"}
    x = min(detected.bounds.width - 1, round(point.x - detected.bounds.x))
    y = min(detected.bounds.height - 1, round(point.y - detected.bounds.y))
    opaque = bool(detected.visible[y, x])
    selected = bool(detected.binary[y, x])
    return {
        "Contact position": "Compound" if selected else "Clean" if opaque else "Unavailable",
        "Original x": detected.bounds.x + x, "Original y": detected.bounds.y + y,
        "Color response": scalar(detected.color[y, x]) if opaque else None,
        "Measured patch box": next((r.box.dump() for r in regions if r.box.contains(point.x, point.y)), None) if selected else None,
    }


def streak_report(picture, setup, options):
    detected, _ = impression(picture, setup, options)
    proportion = options.number("required_contact", .12, .015, .8)
    allowed = options.integer("bridge", 3, 0, 35)
    confidence = options.number("min_column_support", .6, .2, .98)
    box = detected.bounds
    counts = np.count_nonzero(detected.visible, axis=0)
    reliable = counts >= confidence * box.height
    values = detected.column_ratio()
    contacted = reliable & (values >= proportion)
    joined = contacted.copy()
    for gap in runs(~contacted):
        if gap.length <= allowed and 0 < gap.start and gap.stop < len(values):
            if reliable[gap.selection].all():
                joined[gap.selection] = True
    result = Result("witness", "Continuous contact witness", box)
    result.metric("Verified face", scalar(np.mean(reliable) * 100, 2), "%")
    intervals = runs(joined)
    result.metric("Supported intervals", len(intervals))
    result.metric("Longest supported span", max((gap.length for gap in intervals), default=0), "px")
    for n, item in enumerate(intervals, start=1):
        visible = int(np.count_nonzero(contacted[item.selection]))
        result.overlays.append(rectangle(Box(box.x + item.start, box.y, item.length, box.height), f"W{n:02d}"))
        result.rows.append({
            "Witness": n, "From x": box.x + item.start, "Through x": box.x + item.stop - 1,
            "Length px": item.length, "Length mm": scalar(setup.scale.physical(item.length)),
            "Measured columns": visible, "Bridged columns": item.length - visible,
        })
    result.traces.append(trace("Column coverage", formatted_series(np.arange(box.x, box.right), np.where(reliable, values * 100, np.nan)), "mint", "%"))
    return result
