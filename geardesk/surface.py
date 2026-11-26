import numpy as np
from scipy import ndimage

from .errors import EvidenceError
from .geometry import Box
from .raster import window_values
from .regions import annotated_regions, identify_regions, relative_color, visible_colors
from .results import Result, dot, line, rectangle, scalar, trace
from .sampling import formatted_series, robust_sigma, usable_region


def normalized_blur(values, valid, sigma):
    filled = ndimage.gaussian_filter(np.where(valid, values, 0), sigma=sigma, mode="nearest")
    valid_weight = ndimage.gaussian_filter(valid.astype(np.float32), sigma=sigma, mode="nearest")
    density = np.divide(filled, valid_weight, out=np.copy(values), where=valid_weight > .15)
    return density, valid_weight


def local_topography(picture, box, sigma, minimum=14):
    if box.area > 2_200_000:
        raise EvidenceError("Use a smaller crop for local surface analysis.")
    opaque_values = window_values(picture, box, minimum)
    if np.ptp(opaque_values) < .01:
        raise EvidenceError("There are no measurable luma changes in this crop.")
    values = picture.gray[box.slices]
    valid = picture.valid[box.slices]
    background, amount = normalized_blur(values, valid, sigma)
    accepted = usable_region(picture, box, max(1, int(sigma / 2))) & (amount >= .8)
    return values, background, accepted


def pit_candidates(picture, setup, options):
    sigma = options.number("pit_diameter", 5, 1.5, 36) * .6
    darkness = options.number("pit_contrast", .14, .025, .65)
    minimum = options.integer("minimum_area", 5, 2, 2400)
    maximum = options.integer("maximum_pit", 180, minimum, 10000)
    max_stretch = options.number("max_stretch", 2.7, 1.0, 12)
    sampling = options.number("pitting_density", .55, 0, 1)
    value, background, valid = local_topography(picture, setup.box, sigma)
    strength = np.clip(background - value, 0, 1)
    boundary = valid & (background < .92) & (background > .18)
    spread = robust_sigma(strength[boundary])
    limit = max(darkness, 4 * spread)
    mask = boundary & (strength >= limit)
    labels, possible, total = identify_regions(mask, strength, setup.box, minimum, 260)
    circular = []
    for region in possible:
        fill = region.area / region.box.area
        if region.area <= maximum and region.stretch <= max_stretch and fill >= sampling:
            circular.append(region)
    return labels, circular, total, boundary, limit


def pit_report(picture, setup, options):
    _, selected, seen, valid, limit = pit_candidates(picture, setup, options)
    result = Result("pits", "Pitting map", setup.box)
    area = sum(region.area for region in selected)
    area_usable = int(np.count_nonzero(valid))
    result.metric("Accepted pits", len(selected), tone="amber" if selected else "mint")
    result.metric("Examined area", area_usable, "px²")
    result.metric("Pit area", scalar(area / area_usable * 100, 3) if area_usable else None, "%")
    result.metric("Contrast threshold", scalar(limit, 3), "luma")
    annotated_regions(result, selected, setup, "P", "amber", 85)
    if seen > 260:
        result.note("Results cover the largest 260 connected regions. Work in smaller face areas for a complete count.", "warning")
    result.payload = {"regions": [region.box.dump() for region in selected], "response": scalar(limit)}
    return result


def pit_mask(picture, setup, options):
    labels, regions, _, support, _ = pit_candidates(picture, setup, options)
    support_types = np.where(support, 1, 0).astype(np.uint8)
    included = np.isin(labels, [region.label for region in regions])
    support_types[included] = 2
    return support_types


def scratch_layers(picture, setup, options):
    sigma = options.number("scratch_width", 3.2, 1.3, 22)
    contrast = options.number("scratch_contrast", .085, .015, .6)
    minimum = options.integer("minimum_area", 12, 3, 2600)
    mode = options.choice("scratch_tone", "dark", ("dark", "bright"))
    values, background, valid = local_topography(picture, setup.box, sigma)
    delta = background - values if mode == "dark" else values - background
    # A narrow cut must show a strong center and continued weaker adjacent support.
    low = valid & (delta > contrast * .55)
    seeds = valid & (delta > contrast)
    propagated = ndimage.binary_propagation(seeds, structure=np.ones((3, 3)), mask=low)
    labels, regions, seen = identify_regions(propagated, np.clip(delta, 0, 1), setup.box, minimum, 130)
    direction = options.number("scratch_axis", 0, -360, 360) % 180
    horizon = options.number("direction_range", 90, 1, 90)
    stretch = options.number("scratch_stretch", 3, 1.4, 25)
    length = options.number("minimum_length", 15, 5, 1200)
    accepted = [
        item for item in regions if item.major >= length and item.stretch >= stretch
        and abs((item.heading - direction + 90) % 180 - 90) <= horizon
    ]
    return labels, accepted, seen, valid


def scratch_report(picture, setup, options):
    _, marks, seen, valid = scratch_layers(picture, setup, options)
    result = Result("scores", "Directional scoring", setup.box)
    result.metric("Scored marks", len(marks))
    result.metric("Long marks", sum(region.major >= 40 for region in marks))
    result.metric("Peak length", scalar(max((r.major for r in marks), default=0)), "px")
    result.metric("Opaque support", scalar(np.mean(valid) * 100, 2), "%")
    for index, mark in enumerate(marks, start=1):
        phase = np.radians(mark.heading)
        dx, dy = np.cos(phase) * mark.major * .45, np.sin(phase) * mark.major * .45
        first = mark.center.moved(-dx, -dy)
        second = mark.center.moved(dx, dy)
        label = f"S{index:02d}"
        result.overlays.append(line([(first.x, first.y), (second.x, second.y)], label, "amber"))
        result.rows.append(mark.row(label, setup.scale))
    if seen > 130:
        result.note("Fragment-rich image. The scoring table is limited to the largest 130 candidate regions.", "warning")
    return result


def corrosion_layers(picture, setup, options):
    channels, valid = visible_colors(picture, setup.box)
    red, green, blue, value, sat = relative_color(channels)
    select = options.number("oxide_threshold", .115, .025, .5)
    saturation = options.number("oxide_saturation", .23, .03, .95)
    confidence = red - blue
    floor = options.number("oxide_min_luma", .18, .02, .8)
    minimum = options.integer("minimum_area", 15, 2, 2800)
    likely = valid & (confidence >= select) & (sat >= saturation)
    likely &= (red > green * 1.08) & (green >= blue * .97) & (value >= floor)
    uncertain = valid & ~likely & (confidence >= .65 * select) & (sat >= saturation * .8)
    labels, components, total = identify_regions(likely, confidence, setup.box, minimum, 100, connectivity=4)
    selected = np.isin(labels, [region.label for region in components])
    if total <= len(components):
        uncertain |= likely & ~selected
    return valid, selected, uncertain, likely, components, total


def corrosion_report(picture, setup, options):
    valid, selected, uncertain, likely, components, total = corrosion_layers(picture, setup, options)
    result = Result("oxide", "Corrosion color map", setup.box)
    support = np.count_nonzero(valid)
    result.metric("Opaque inspected area", int(support), "px²")
    result.metric("Oxide-like color", scalar(np.count_nonzero(likely) / support * 100, 3), "%")
    result.metric("Borderline color", scalar(np.count_nonzero(uncertain) / support * 100, 3), "%")
    result.metric("Measurable patches", total)
    annotated_regions(result, components, setup, "O", "amber", 45)
    result.payload = {"areas": [r.box.dump() for r in components], "marked_px": int(np.count_nonzero(selected))}
    result.note("The color class is an optical cue. Similar copper or cleaning stains require visual confirmation.")
    return result


def surface_zones(picture, setup, options):
    columns = options.integer("cells_x", 8, 2, 30)
    rows = options.integer("cells_y", 5, 2, 30)
    bounds = setup.box.require_size(columns * 5, rows * 5)
    if bounds.area > 2_200_000:
        raise EvidenceError("Use no more than 2.2 million pixels for surface texture measurement.")
    luma = picture.gray[bounds.slices]
    valid = picture.valid[bounds.slices]
    smooth, total = normalized_blur(luma, valid, options.number("texture_sigma", 2, .8, 13))
    response = luma - smooth
    useful = valid & (total > .94)
    x_marks = np.rint(np.linspace(bounds.x, bounds.right, columns + 1)).astype(int)
    y_marks = np.rint(np.linspace(bounds.y, bounds.bottom, rows + 1)).astype(int)
    results = []
    for row in range(rows):
        for column in range(columns):
            box = Box(x_marks[column], y_marks[row], x_marks[column + 1] - x_marks[column], y_marks[row + 1] - y_marks[row])
            inside = box.translated(-bounds.x, -bounds.y)
            sample = response[inside.slices][useful[inside.slices]]
            if len(sample) < inside.area * .6:
                results.append((row, column, box, None, None, len(sample)))
                continue
            mean = float(np.mean(luma[inside.slices][useful[inside.slices]]))
            results.append((row, column, box, robust_sigma(sample), mean, len(sample)))
    return results, rows, columns


def texture_report(picture, setup, options):
    zones, rows, columns = surface_zones(picture, setup, options)
    reports = [event for event in zones if event[3] is not None]
    if not reports:
        raise EvidenceError("There is insufficient opaque surface in each texture cell.")
    limit = options.number("texture_limit", .045, .001, .5)
    result = Result("texture", "Surface texture survey", setup.box)
    result.metric("Supported cells", len(reports), f"/ {rows * columns}")
    result.metric("Median texture", scalar(np.median([entry[3] for entry in reports])), "luma")
    result.metric("Rough cells", sum(entry[3] >= limit for entry in reports))
    profiles = []
    for row, col, box, high_pass, mean, count in zones:
        name = f"{row + 1}.{col + 1}"
        tone = "ghost" if high_pass is None else "amber" if high_pass >= limit else "mint"
        if len(zones) <= 180 or tone == "amber":
            result.overlays.append(rectangle(box, name if len(zones) < 90 else "", tone))
        profiles.append(high_pass)
        result.rows.append({
            "Cell": name, "Texture spread": scalar(high_pass), "Mean luma": scalar(mean),
            "Original X": box.x, "Original Y": box.y, "Sample count": count,
        })
    result.traces.append(trace("Texture in row order", formatted_series(np.arange(1, len(profiles) + 1), profiles), "violet", "luma"))
    return result


def luma_coverage_report(picture, setup, options):
    box = setup.box
    values = window_values(picture, box, 12)
    amount = options.integer("bins", 24, 6, 80)
    low = options.number("shadow", .12, 0, .45)
    high = options.number("glare", .90, .55, 1)
    histogram, edges = np.histogram(values, bins=amount, range=(0, 1))
    result = Result("visibility", "Evidence visibility", box)
    result.metric("Opaque area", scalar(len(values) / box.area * 100, 2), "%")
    result.metric("Shadows", scalar(np.mean(values <= low) * 100, 2), "%")
    result.metric("Glare", scalar(np.mean(values >= high) * 100, 2), "%")
    result.metric("Usable range", scalar(np.mean((values > low) & (values < high)) * 100, 2), "%")
    regions = []
    for label, mask, tone in (
        ("Shadow", picture.gray[box.slices] <= low, "violet"),
        ("Glare", picture.gray[box.slices] >= high, "amber"),
    ):
        opaque = picture.valid[box.slices]
        _, measurements, count = identify_regions(mask & opaque, picture.gray[box.slices], box, 25, 18)
        for j, region in enumerate(measurements, start=1):
            name = f"{label} {j}"
            result.overlays.append(rectangle(region.box, name, tone))
            regions.append(region.row(name, setup.scale))
        if count > 18:
            result.note(f"Only the largest 18 {label.lower()} patches are shown.")
    result.rows.extend(regions)
    result.traces.append(trace("Luma distribution", formatted_series((edges[:-1] + edges[1:]) / 2, histogram), unit="px"))
    return result
