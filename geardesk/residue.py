import numpy as np
from scipy import ndimage

from .errors import EvidenceError
from .outline import wrap_components
from .regions import relative_color, visible_colors
from .results import Result, dot, scalar, trace
from .sampling import arc, formatted_series


def classify_oil(picture, setup, options):
    box = setup.box.require_size(8, 8, "Residue inspection")
    color, supported = visible_colors(picture, box)
    red, green, blue, brightness, saturation = relative_color(color)
    xx = np.arange(box.x, box.right) - setup.center.x
    yy = np.arange(box.y, box.bottom) - setup.center.y
    radii = np.hypot(xx[None, :], yy[:, None])
    degrees = np.degrees(np.arctan2(yy[:, None], xx[None, :])) % 360
    band = (radii >= setup.inner) & (radii < setup.outer)
    clean = supported & band & (brightness >= options.number("oil_shadow", .15, .01, .55))
    clean &= brightness <= options.number("oil_glare", .91, .55, .99)
    if np.count_nonzero(clean) < 12:
        raise EvidenceError("The chosen face band has too little opaque material outside shadow and glare.")
    warmth = green - blue * .86
    delta = options.number("oil_warmth", .11, .02, .4)
    saturation_floor = options.number("oil_saturation", .19, .03, .75)
    coating = clean & (saturation >= saturation_floor) & (warmth >= delta)
    coating &= (red < green * 1.40) & (green >= blue * 1.03)
    minimum_area = options.integer("oil_patch_size", 13, 3, 1200)
    labels, count = ndimage.label(coating, structure=np.ones((3, 3)))
    if count:
        counts = np.bincount(labels.ravel())
        counts[0] = 0
        retained = counts >= minimum_area
        coating = retained[labels]
    return band, clean, coating, degrees, radii


def summarize_cells(degrees, area, clean, coating, phase, divisions):
    assign = np.floor((degrees - phase) % 360 / (360 / divisions)).astype(np.int32)
    cells = np.bincount(assign[area], minlength=divisions)
    usable = np.bincount(assign[clean], minlength=divisions)
    coated = np.bincount(assign[coating], minlength=divisions)
    return cells, usable, coated


def oil_report(picture, setup, options):
    field, visible, marked, angle, distance = classify_oil(picture, setup, options)
    divisions = options.integer("oil_sectors", 18, 4, 60)
    limit = options.number("oil_limit", .28, .03, .95)
    support = options.number("oil_min_support", .68, .2, 1)
    amount, trusted, coated = summarize_cells(angle, field, visible, marked, setup.phase, divisions)
    verified = (amount > 0) & (trusted >= amount * support)
    if not verified.any():
        raise EvidenceError("No sector meets the selected evidence coverage.")
    rates = np.divide(coated, trusted, out=np.full(len(coated), np.nan), where=verified & (trusted > 0))
    high = verified & (rates >= limit)
    middle = (setup.inner + setup.outer) / 2
    step = 360 / divisions
    centers = (setup.phase + (np.arange(divisions) + .5) * step) % 360
    result = Result("oil", "Oil residue sectors", setup.box)
    result.metric("Visible band area", int(np.sum(trusted)), "px²")
    result.metric("Colored residue", scalar(np.sum(coated) / np.sum(trusted) * 100, 3), "%")
    result.metric("Colored residue area", scalar(setup.scale.area(np.sum(coated))), "mm²")
    result.metric("Supported sectors", int(np.count_nonzero(verified)), f"/ {divisions}")
    result.metric("Above limit sectors", int(np.count_nonzero(high)))
    result.overlays.append(arc(setup.center, 0, 360, setup.outer, "Inspection band", "ghost"))
    result.overlays.append(arc(setup.center, 0, 360, setup.inner, "Bore side", "ghost"))
    for group in wrap_components(high):
        start = setup.phase + group[0] * step
        result.overlays.append(arc(setup.center, start, start + len(group) * step, middle, "Residue", "amber"))
    y, x = np.where(marked)
    if len(x):
        result.overlays.append(dot(float(np.mean(x)) + setup.box.x, float(np.mean(y)) + setup.box.y, "Mean color position", "violet"))
    for i, head in enumerate(centers):
        result.rows.append({
            "Sector": i + 1, "Center °": scalar(head, 3), "Band area px²": int(amount[i]), "Supported area px²": int(trusted[i]),
            "Residue px²": int(coated[i]) if verified[i] else None,
            "Residue mm²": scalar(setup.scale.area(coated[i])) if verified[i] else None,
            "Residue %": scalar(rates[i] * 100, 3), "Check": "Review" if high[i] else "Measured" if verified[i] else "Unavailable",
        })
    result.traces.append(trace("Residue by sector", formatted_series(centers, rates * 100), "amber", "%"))
    result.note("The reported tint is a visual cue. Establish oil chemistry with a separate inspection.")
    return result
