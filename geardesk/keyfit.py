from dataclasses import dataclass
from math import ceil, radians

import numpy as np

from .errors import EvidenceError
from .fitting import contour_points, fit_circle
from .geometry import Point
from .outline import bore_trace, wrap_components
from .results import Result, dot, line, scalar, trace
from .sampling import angle_distance, arc, formatted_series, polar_point

# Polar evidence cells. A transparent, covered or out-of-crop cell is never
# treated as free space, so a key corridor that reaches it is blocked.
VOID, MATERIAL, UNKNOWN = 1, 0, -1


@dataclass(frozen=True)
class Seat:
    index: int
    entry: float
    through: float
    center: float
    opening: float
    deepest: float
    peak_depth: float
    peak_point: Point


@dataclass(frozen=True)
class Fitting:
    center: Point
    radius: float
    angles: np.ndarray
    radius_steps: np.ndarray
    cells: np.ndarray
    angular_step: float
    seats: tuple


def _sweep_count(options):
    return options.integer("fitting_samples", 1080, 360, 1620)


def fitting_model(picture, setup, options):
    ring, radii, _ = bore_trace(picture, setup, options)
    shape = fit_circle(contour_points(ring.center, ring.angles, radii), 2.5)
    minimum = options.number("depth", 3, .5, 450)
    maximum_gap = options.number("max_gap", 65, 5, 120)
    components = wrap_components(np.isfinite(shape.errors) & (shape.errors >= minimum))
    seats = []
    for cells in components:
        angular_width = len(cells) * ring.step
        if not 3 <= angular_width <= maximum_gap:
            continue
        first = float(ring.angles[cells[0]])
        direction = (first + angular_width / 2) % 360
        peak_index = cells[np.argmax(shape.errors[cells])]
        number = len(seats) + 1
        seats.append(Seat(
            number, first, (first + angular_width) % 360, direction, angular_width,
            float(ring.angles[peak_index]), float(shape.errors[peak_index]),
            polar_point(ring.center, float(ring.angles[peak_index]), float(radii[peak_index])),
        ))
    if not seats:
        raise EvidenceError("No keyseat opening meets the depth floor. Adjust the bore search or depth floor.")

    divisions = _sweep_count(options)
    angles = (setup.phase + np.arange(divisions, dtype=float) * (360 / divisions)) % 360
    radial_amount = min(620, max(160, ceil((setup.outer - setup.inner) * 1.9) + 1))
    radius_steps = np.linspace(setup.inner, setup.outer, radial_amount)
    theta = np.radians(angles)[:, None]
    xs = shape.center.x + np.cos(theta) * radius_steps[None, :]
    ys = shape.center.y + np.sin(theta) * radius_steps[None, :]
    gray, supported = picture.sample_linear(xs, ys)
    inside_box = (
        (xs >= setup.box.x) & (xs <= setup.box.right - 1)
        & (ys >= setup.box.y) & (ys <= setup.box.bottom - 1)
    )
    trusted = supported & inside_box
    # Classify cells directly from source pixels. Openings are dark cuts into
    # the bright face; transparent, covered or out-of-crop samples are unknown
    # and can never be counted as free space for the key corridor.
    opening_tone = options.choice("bore_tone", "dark", ("dark", "bright"))
    threshold = options.number("void_luma", .28, .02, .98)
    is_void = gray <= threshold if opening_tone == "dark" else gray >= threshold
    cells = np.full((divisions, radial_amount), MATERIAL, dtype=np.int8)
    cells[~trusted] = UNKNOWN
    cells[trusted & is_void] = VOID
    return Fitting(shape.center, float(shape.radius), angles, radius_steps, cells, 360 / divisions, tuple(seats))


def _nearest_angle_index(angles, heading):
    return int(np.argmin(np.abs(angle_distance(angles, heading))))


def _half_angle_steps(model, radius, width):
    """Angular cells occupied by one half of the key at a given radius.

    The parallel key sides converge toward the bore, so the occupied angular
    width shrinks with radius: half_angle = arcsin((width / 2) / radius).
    """
    safe_radius = max(radius, model.radius, 1e-6)
    half_angle = np.degrees(np.arcsin(min(.999999, (width / 2) / safe_radius)))
    return max(1, int(ceil(half_angle / model.angular_step)))


def corridor_depth(model, heading, width):
    """Largest insertion depth for a constant-width key aimed at ``heading``.

    The key portion inside the bore already sits in the open bore, so the
    corridor scan starts at the first void cell on each ray (the bore mouth)
    and continues outward. From the mouth to the key tip every occupied cell
    must be void; a material cell narrows the corridor and an unknown cell
    (transparent, covered or cropped) blocks it the same way. Depth is measured
    from the fitted bore wall so it matches the keyseat opening convention.
    """
    center_index = _nearest_angle_index(model.angles, heading)
    start = int(np.searchsorted(model.radius_steps, model.radius, side="left"))
    mouth_limit = start + max(4, int(round(8 / max(model.radius_steps[1] - model.radius_steps[0], 1e-6))))
    mouth = None
    for j in range(start, min(mouth_limit, len(model.radius_steps))):
        half_steps = _half_angle_steps(model, model.radius_steps[j], width)
        angular_indexes = (center_index + np.arange(-half_steps, half_steps + 1)) % len(model.angles)
        if np.all(model.cells[angular_indexes, j] == VOID):
            mouth = j
            break
    if mouth is None:
        return 0.0, 0
    run = 0
    for j in range(mouth, len(model.radius_steps)):
        half_steps = _half_angle_steps(model, model.radius_steps[j], width)
        angular_indexes = (center_index + np.arange(-half_steps, half_steps + 1)) % len(model.angles)
        if np.any(model.cells[angular_indexes, j] != VOID):
            break
        run += 1
    if run == 0:
        return 0.0, 0
    last_radius = model.radius_steps[mouth + run - 1]
    return float(max(0.0, last_radius - model.radius)), run


def angular_margins(model, heading, depth, width):
    """Contiguous clear angular travel beyond the key sides at the tip, both ways."""
    if depth <= 0:
        return 0.0, 0.0
    tip_radius = model.radius + depth
    radial_index = int(np.clip(np.searchsorted(model.radius_steps, tip_radius), 0, len(model.radius_steps) - 1))
    center_index = _nearest_angle_index(model.angles, heading)
    half_steps = _half_angle_steps(model, tip_radius, width)
    column = model.cells[:, radial_index]
    count = len(column)

    def clear_along(step):
        travelled = 0
        j = center_index
        while travelled < count // 2:
            j = (j + step) % count
            travelled += 1
            if column[j] != VOID:
                break
        return max(0, travelled - half_steps)

    left_steps = clear_along(-1)
    right_steps = clear_along(1)
    return left_steps * model.angular_step, right_steps * model.angular_step


def _depth_curve(model, width):
    """Insertion depth for every sweep direction in one vectorized pass.

    The radial scan stays serial (each radius depends on whether the corridor
    survived the previous one) while the angular directions are vectorized
    with a circular rolling all-void window. This mirrors the single-direction
    :func:`corridor_depth` logic for every heading at once: locate the bore
    mouth, then accumulate outward until the first blocked radius.
    """
    divisions = len(model.angles)
    start = int(np.searchsorted(model.radius_steps, model.radius, side="left"))
    void_grid = (model.cells == VOID)
    started = np.zeros(divisions, dtype=bool)
    blocked = np.zeros(divisions, dtype=bool)
    last_clear_radius = np.full(divisions, np.nan)
    mouth_limit = start + max(4, int(round(8 / max(model.radius_steps[1] - model.radius_steps[0], 1e-6))))
    for j in range(start, len(model.radius_steps)):
        half_steps = _half_angle_steps(model, model.radius_steps[j], width)
        window = 2 * half_steps + 1
        # Pad both sides so the rolling window is centered on each direction,
        # matching the [heading-half_steps, heading+half_steps] band used by
        # the single-direction corridor check.
        padded = np.concatenate((void_grid[-half_steps:, j], void_grid[:, j], void_grid[: half_steps, j]))
        origin = np.arange(divisions)[:, None]
        clear = np.all(padded[origin + np.arange(window)[None, :]], axis=1)
        if j <= mouth_limit:
            started |= clear
        running = started & ~blocked
        blocked |= running & ~clear
        last_clear_radius = np.where(running & clear, model.radius_steps[j], last_clear_radius)
        if blocked.all():
            break
    depths = np.where(np.isfinite(last_clear_radius), last_clear_radius - model.radius, 0.0)
    return np.maximum(depths, 0.0)


def _key_polygon(model, heading, depth, width):
    """Fixed-width key outline: base shoulders on the bore, tip at the bite."""
    tip_radius = model.radius + depth
    base_half = np.degrees(np.arcsin(min(.999, width / (2 * model.radius))))
    tip_half = np.degrees(np.arctan2(width / 2, tip_radius))
    shoulders = [
        polar_point(model.center, heading - base_half, model.radius),
        polar_point(model.center, heading - tip_half, tip_radius),
        polar_point(model.center, heading + tip_half, tip_radius),
        polar_point(model.center, heading + base_half, model.radius),
    ]
    return line([(point.x, point.y) for point in shoulders], "", "mint")


def keyfit_report(picture, setup, options):
    width = options.number("key_width", 8, .5, 400)
    required = options.number("min_depth", 4, 0, 600)
    model = fitting_model(picture, setup, options)
    depths = _depth_curve(model, width)
    result = Result("keyfit", "Flat-key insertion fit", setup.box)
    result.overlays.append(arc(model.center, 0, 360, model.radius, "Bore baseline", "ghost"))

    chosen_mode = options.choice("placement", "deepest", ("deepest", "angular"))
    rows = []
    feasible_any = False
    for seat in model.seats:
        entry_index = _nearest_angle_index(model.angles, seat.entry)
        through_index = _nearest_angle_index(model.angles, seat.through)
        if through_index == entry_index:
            through_index = (entry_index + 1) % len(model.angles)
        if entry_index < through_index:
            window = np.arange(entry_index, through_index + 1)
        else:
            window = np.r_[np.arange(entry_index, len(model.angles)), np.arange(0, through_index + 1)]
        window_depths = depths[window]
        window_angles = model.angles[window]
        deepest_local = int(np.argmax(window_depths))
        deepest_angle = float(window_angles[deepest_local])
        deepest_depth = float(window_depths[deepest_local])
        qualified = window_depths >= required
        feasible_any = feasible_any or bool(qualified.any())
        if qualified.any():
            candidates = window[qualified]
            best_index = candidates[
                int(np.argmax([min(angular_margins(model, float(model.angles[j]), float(depths[j]), width))
                               for j in candidates]))
            ]
            angular_angle = float(model.angles[best_index])
            angular_depth = float(depths[best_index])
            angular_left, angular_right = angular_margins(model, angular_angle, angular_depth, width)
        else:
            angular_angle = angular_depth = None
            angular_left = angular_right = None
        deepest_left, deepest_right = angular_margins(model, deepest_angle, deepest_depth, width)
        rows.append({
            "Keyseat": seat.index, "Center °": scalar(seat.center, 2), "Opening °": scalar(seat.opening, 2),
            "Deepest direction °": scalar(deepest_angle, 2), "Deepest bite px": scalar(deepest_depth),
            "Deepest bite mm": scalar(setup.scale.physical(deepest_depth)),
            "Deepest left °": scalar(deepest_left, 2), "Deepest right °": scalar(deepest_right, 2),
            "Angular direction °": scalar(angular_angle, 2) if angular_angle is not None else None,
            "Angular bite px": scalar(angular_depth),
            "Angular bite mm": scalar(setup.scale.physical(angular_depth)) if angular_depth is not None else None,
            "Angular left °": scalar(angular_left, 2), "Angular right °": scalar(angular_right, 2),
            "Meets minimum": bool(qualified.any()),
        })
        result.overlays.append(dot(seat.peak_point.x, seat.peak_point.y, f"S{seat.index} deepest", "violet"))
        result.overlays.append(_key_polygon(model, deepest_angle, deepest_depth, width))
        if angular_angle is not None:
            polygon = _key_polygon(model, angular_angle, angular_depth, width)
            polygon["tone"] = "amber"
            result.overlays.append(polygon)
        if chosen_mode == "angular" and angular_angle is not None:
            adopted_angle, adopted_depth = angular_angle, angular_depth
        else:
            adopted_angle, adopted_depth = deepest_angle, deepest_depth
        adopted_tip = polar_point(model.center, adopted_angle, model.radius + adopted_depth)
        result.overlays.append(dot(
            adopted_tip.x, adopted_tip.y,
            f"S{seat.index} adopted", "amber" if chosen_mode == "angular" else "mint",
        ))

    result.metric("Keyseat openings", len(model.seats))
    result.metric("Key width", scalar(width), "px")
    result.metric("Minimum bite", scalar(required), "px")
    result.metric("Openings meeting minimum", sum(row["Meets minimum"] for row in rows))
    best = max(rows, key=lambda row: row["Deepest bite px"] or -1)
    result.metric("Deepest available bite", best["Deepest bite px"], "px")
    result.metric("Deepest available bite", best["Deepest bite mm"], "mm")
    for row in rows:
        result.rows.append(row)
    result.traces.append(trace(
        "Insertion depth by direction", formatted_series(model.angles, np.where(depths > 0, depths, np.nan)),
        "mint", "px",
    ))
    result.payload = {
        "center": model.center.dump(), "radius": scalar(model.radius), "key_width": scalar(width),
        "min_depth": scalar(required), "placement": chosen_mode,
        "angles": [scalar(value, 4) for value in model.angles],
        "depths": [scalar(value) for value in depths],
        "seats": [
            {"index": seat.index, "center": scalar(seat.center, 4), "entry": scalar(seat.entry, 4),
             "through": scalar(seat.through, 4), "opening": scalar(seat.opening, 4),
             "deepest_direction": scalar(seat.deepest, 4), "peak_depth": scalar(seat.peak_depth),
             "peak_point": seat.peak_point.dump()}
            for seat in model.seats
        ],
    }
    if not feasible_any:
        result.note("No opening accepts the key down to the minimum bite. Wider search, narrower key or lower the floor.", "warning")
    return result


def keyfit_probe(picture, setup, options, point):
    width = options.number("key_width", 8, .5, 400)
    model = fitting_model(picture, setup, options)
    depths = _depth_curve(model, width)
    phi = float(np.degrees(np.arctan2(point.y - model.center.y, point.x - model.center.x)) % 360)
    radial_distance = model.center.distance(point)
    # Match the seat whose angular span contains the clicked direction.
    matched = None
    for candidate in model.seats:
        span = (candidate.through - candidate.entry) % 360
        if (phi - candidate.entry) % 360 <= span:
            matched = candidate
            break
    if matched is None:
        return {"Keyseat": "Outside mapped openings", "Direction °": scalar(phi, 3)}
    if radial_distance < model.radius:
        return {"Keyseat": matched.index, "Direction °": scalar(phi, 3), "Section": "Inside the bore"}

    # Use the placement adopted for this reading; the probe carries the saved
    # observation inputs, so the chosen fit direction is retained.
    chosen_mode = options.choice("placement", "deepest", ("deepest", "angular"))
    required = options.number("min_depth", 4, 0, 600)
    entry_index = _nearest_angle_index(model.angles, matched.entry)
    through_index = _nearest_angle_index(model.angles, matched.through)
    if entry_index < through_index:
        window = np.arange(entry_index, through_index + 1)
    else:
        window = np.r_[np.arange(entry_index, len(model.angles)), np.arange(0, through_index + 1)]
    window_depths = depths[window]
    qualified = window_depths >= required
    heading = float(model.angles[window[int(np.argmax(window_depths))]])
    if chosen_mode == "angular" and qualified.any():
        candidates = window[qualified]
        heading = float(model.angles[candidates[int(np.argmax(
            [min(angular_margins(model, float(model.angles[j]), float(depths[j]), width)) for j in candidates]
        ))]])
    adopted_depth, _ = corridor_depth(model, heading, width)

    radial_index = int(np.clip(np.searchsorted(model.radius_steps, radial_distance), 0, len(model.radius_steps) - 1))
    # A section beyond the adopted key tip is not part of this insertion; the
    # key-side margins do not apply there and the reading must stay blank.
    if radial_distance > model.radius + adopted_depth + (model.radius_steps[1] - model.radius_steps[0]):
        return {
            "Keyseat": matched.index, "Adopted direction °": scalar(heading, 3),
            "Placement": "deepest bite" if chosen_mode == "deepest" else "max angular margin",
            "Section radius px": scalar(radial_distance), "Section": "Beyond adopted key tip",
            "Left margin px": None, "Right margin px": None,
        }
    center_index = _nearest_angle_index(model.angles, heading)
    column = model.cells[:, radial_index]
    count = len(column)

    def wall_along(step):
        j = center_index
        travelled = 0
        while travelled < count // 2:
            j = (j + step) % count
            travelled += 1
            state = column[j]
            if state != VOID:
                return travelled, state
        return travelled, UNKNOWN

    left_steps, left_state = wall_along(-1)
    right_steps, right_state = wall_along(1)
    # Distance from the key side (width/2 off the adopted centerline) to the
    # first non-void cell along this section.
    half_key_angle = np.degrees(np.arctan2(width / 2, max(radial_distance, 1e-6)))

    def margin(steps, state):
        if state != MATERIAL:
            return None, None, "unverified"
        angle_margin = max(0.0, steps * model.angular_step - half_key_angle)
        px = radial_distance * radians(angle_margin)
        return scalar(angle_margin, 3), scalar(px, 3), "wall"

    left_angle, left_px, left_evidence = margin(left_steps, left_state)
    right_angle, right_px, right_evidence = margin(right_steps, right_state)
    return {
        "Keyseat": matched.index, "Adopted direction °": scalar(heading, 3),
        "Placement": "deepest bite" if chosen_mode == "deepest" else "max angular margin",
        "Section radius px": scalar(radial_distance),
        "Left margin °": left_angle, "Left margin px": left_px,
        "Left mm": scalar(setup.scale.physical(left_px)) if left_px is not None else None,
        "Right margin °": right_angle, "Right margin px": right_px,
        "Right mm": scalar(setup.scale.physical(right_px)) if right_px is not None else None,
        "Left evidence": left_evidence, "Right evidence": right_evidence,
    }
