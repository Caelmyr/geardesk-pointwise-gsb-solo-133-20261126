import numpy as np

from .errors import EvidenceError
from .outline import wrap_components
from .results import Result, dot, line, scalar, trace
from .sampling import arc, formatted_series, polar_point, radial_ring, sampled_outline


def unwrapped_params(picture, setup, options):
    subdivisions = options.integer("unroll_columns", 720, 120, 1800)
    ring = radial_ring(picture, setup.box, setup.center, setup.inner, setup.outer, subdivisions, setup.phase)
    lower = options.number("unroll_dark", .15, .01, .45)
    higher = options.number("unroll_bright", .89, .5, .99)
    return ring, lower, higher


def unwrapped_image(picture, setup, options):
    from PIL import Image

    ring, lower, upper = unwrapped_params(picture, setup, options)
    gray = np.rint(np.clip(ring.gray, 0, 1) * 255).astype(np.uint8)
    view = np.stack([gray, gray, gray, ring.valid.astype(np.uint8) * 255], axis=-1)
    warm = ring.valid & (ring.gray > upper)
    cold = ring.valid & (ring.gray < lower)
    view[warm, :3] = [235, 140, 64]
    view[cold, :3] = [67, 105, 186]
    return Image.fromarray(view.transpose((1, 0, 2))[::-1])


def band_report(picture, setup, options):
    ring, lower, higher = unwrapped_params(picture, setup, options)
    support = np.count_nonzero(ring.valid, axis=1)
    if not support.any():
        raise EvidenceError("The selected ring does not contain original opaque pixels.")
    floor = options.number("band_support", .65, .15, .99)
    accepted = support >= floor * len(ring.radii)
    bright = np.count_nonzero(ring.valid & (ring.gray >= higher), axis=1)
    dark = np.count_nonzero(ring.valid & (ring.gray <= lower), axis=1)
    white_ratio = np.divide(bright * 100, support, out=np.full(len(support), np.nan), where=accepted)
    black_ratio = np.divide(dark * 100, support, out=np.full(len(support), np.nan), where=accepted)
    result = Result("band", "Circular face visibility", setup.box)
    result.metric("Opaque ring", scalar(np.mean(ring.valid) * 100, 2), "%")
    result.metric("Usable directions", scalar(np.mean(accepted) * 100, 2), "%")
    result.metric("Strong shadows", scalar(np.sum(dark) / np.sum(support) * 100, 2), "%")
    result.metric("Bright glare", scalar(np.sum(bright) / np.sum(support) * 100, 2), "%")
    result.overlays.extend([
        arc(ring.center, 0, 360, setup.inner, "Inner edge", "ghost"),
        arc(ring.center, 0, 360, setup.outer, "Outer edge", "ghost"),
    ])
    limit = options.number("band_glare", 30, 5, 90)
    label_masks = (
        ("Shadow", black_ratio >= limit, "violet"),
        ("Glare", white_ratio >= limit, "amber"),
        ("Unavailable", ~accepted, "ghost"),
    )
    for label, mask, tone in label_masks:
        for group in wrap_components(mask):
            if len(group) * ring.step < 1:
                continue
            start, end = ring.angles[group[0]], ring.angles[group[0]] + len(group) * ring.step
            result.overlays.append(arc(ring.center, start, end, (setup.inner + setup.outer) / 2, label, tone))
            result.rows.append({
                "Finding": label, "From °": scalar(start), "Through °": scalar(end % 360),
                "Angular coverage °": scalar(end - start),
                "Nominal lowest support %": scalar(np.min(support[group]) / len(ring.radii) * 100),
            })
    result.traces.extend([
        trace("Glare by angle", formatted_series(ring.angles, white_ratio), "amber", "%"),
        trace("Shadow by angle", formatted_series(ring.angles, black_ratio), "violet", "%"),
    ])
    return result


def band_at(picture, setup, options, point):
    ring, lower, higher = unwrapped_params(picture, setup, options)
    phi = np.degrees(np.arctan2(point.y - ring.center.y, point.x - ring.center.x)) % 360
    distance = ring.center.distance(point)
    if not setup.inner <= distance <= setup.outer:
        return {"Ring cell": "Outside the band"}
    i = int(np.argmin(np.abs((ring.angles - phi + 180) % 360 - 180)))
    j = int(np.argmin(np.abs(ring.radii - distance)))
    valid = ring.valid[i, j]
    value = float(ring.gray[i, j]) if valid else None
    label = "Unavailable" if value is None else "Shadow" if value <= lower else "Glare" if value >= higher else "Usable"
    return {
        "Ring cell": label, "Original x": scalar(ring.x[i, j]), "Original y": scalar(ring.y[i, j]),
        "Angle °": scalar(ring.angles[i]), "Radius px": scalar(ring.radii[j]), "Luma": scalar(value),
    }


def radius_mark_report(picture, setup, options):
    ring, values, strength = sampled_outline(picture, setup, options)
    angle = options.number("mark_angle", setup.phase, -720, 720) % 360
    arc_width = options.number("mark_radius", 8, 1, 45)
    narrow = np.abs((ring.angles - angle + 180) % 360 - 180) <= arc_width
    indices = np.flatnonzero(narrow)
    measured = indices[np.isfinite(values[indices])]
    if len(measured) < 2:
        raise EvidenceError("At least two edge points must be visible in the selected arc window.")
    result = Result("mark", "Radial gauge window", setup.box)
    choose = options.choice("mark_method", "median", ("median", "shortest", "longest"))
    if choose == "shortest":
        selected = measured[np.argmin(values[measured])]
    elif choose == "longest":
        selected = measured[np.argmax(values[measured])]
    else:
        selected = measured[np.argmin(np.abs(values[measured] - np.median(values[measured])))]
    edge = polar_point(setup.center, float(ring.angles[selected]), float(values[selected]))
    result.overlays.append(line([(setup.center.x, setup.center.y), (edge.x, edge.y)], "Gauge position"))
    result.overlays.append(dot(edge.x, edge.y, "Adopted edge", "amber"))
    for direction in (angle - arc_width, angle + arc_width):
        initial = polar_point(setup.center, direction, setup.inner)
        final = polar_point(setup.center, direction, setup.outer)
        result.overlays.append(line([(initial.x, initial.y), (final.x, final.y)], "Window", "ghost"))
    result.metric("Measured radius", scalar(values[selected]), "px")
    result.metric("Measured radius", scalar(setup.scale.physical(values[selected])), "mm")
    result.metric("Evidence angle", scalar(ring.angles[selected]), "°")
    result.metric("Visible samples", len(measured), f"/ {len(indices)}")
    result.traces.append(trace("Angular evidence", formatted_series(ring.angles[indices], values[indices]), "mint", "px"))
    for idx in measured:
        point = polar_point(setup.center, float(ring.angles[idx]), float(values[idx]))
        result.rows.append({
            "Angle °": scalar(ring.angles[idx]), "Radius px": scalar(values[idx]),
            "Original X": scalar(point.x), "Original Y": scalar(point.y), "Edge response": scalar(strength[idx]),
        })
    return result
