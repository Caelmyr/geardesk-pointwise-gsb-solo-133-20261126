from dataclasses import dataclass
from math import atan2, ceil, degrees, floor

import numpy as np

from .errors import EvidenceError, GearDeskError
from .fitting import fit_line
from .geometry import Point
from .plate import seat_measurements
from .results import Result, dot, line, scalar, trace
from .sampling import arc, digest, formatted_series


def _optional_number(raw, key, low=None, high=None):
    if raw in (None, ""):
        return None
    try:
        value = float(raw)
    except (TypeError, ValueError) as err:
        raise GearDeskError(f"{key.replace('_', ' ').capitalize()} must be a number.") from err
    if not np.isfinite(value):
        raise GearDeskError(f"{key.replace('_', ' ').capitalize()} must be finite.")
    if (low is not None and value < low) or (high is not None and value > high):
        raise GearDeskError(f"{key.replace('_', ' ').capitalize()} must stay between {low} and {high}.")
    return value


@dataclass(frozen=True)
class Roller:
    index: int
    point: Point
    radius: float
    distance: float
    lateral: float


def roller_path(picture, setup, options):
    baseline_a, baseline_b = setup.section(minimum=20)
    candidates = seat_measurements(picture, setup, options)
    span = baseline_a.distance(baseline_b)
    direction = np.asarray([baseline_b.x - baseline_a.x, baseline_b.y - baseline_a.y]) / span
    normal = np.asarray([-direction[1], direction[0]])
    band = options.number("roller_band", 29, 4, 500)
    station = []
    for seat in candidates:
        relative = np.asarray([seat.center.x - baseline_a.x, seat.center.y - baseline_a.y])
        parallel = float(relative @ direction)
        lateral = float(relative @ normal)
        if -band / 2 <= parallel <= span + band / 2 and abs(lateral) <= band:
            station.append((parallel, lateral, seat))
    station.sort(key=lambda item: item[0])
    if len(station) < 3:
        raise EvidenceError("At least three roller centers must be visible within the guide width.")
    centers = np.asarray([[entry[2].center.x, entry[2].center.y] for entry in station])
    fit = fit_line(centers, reject=6)
    return [Roller(index + 1, entry[2].center, entry[2].radius, entry[0], entry[1]) for index, entry in enumerate(station)], fit


def consecutive(rollers, nominal, ratio):
    spans = []
    for first, second in zip(rollers[:-1], rollers[1:]):
        distance = first.point.distance(second.point)
        accepted = abs(distance - nominal) <= nominal * ratio
        spans.append((first, second, distance, accepted))
    return spans


def _link_limits(options, nominal):
    ratio = options.number("pitch_gap", .23, .03, .95)
    entered_low = _optional_number(options.raw.get("link_low"), "link_low", 1, 3500)
    entered_high = _optional_number(options.raw.get("link_high"), "link_high", 1, 3500)
    low = nominal * (1 - ratio) if entered_low is None else entered_low
    high = nominal * (1 + ratio) if entered_high is None else entered_high
    low = max(1.0, low)
    if high < low:
        raise EvidenceError("Accepted per-link high limit must not be below the low limit.")
    return low, high


def span_recheck(intervals, nominal, options):
    """Solve the integer link counts spanning every photographed gap together.

    Each visible interval between two real rollers must cover a whole number of
    nominal links whose implied per-link length stays inside the accepted band.
    The intervals are always solved jointly; when the shop supplies the total
    link count between the end rollers, every interval is tightened against that
    total instead of being rounded on its own.
    """
    low, high = _link_limits(options, nominal)
    bands = []
    for index, (first, second, distance, _) in enumerate(intervals, start=1):
        smallest = max(1, int(ceil(distance / high - 1e-9)))
        largest = int(floor(distance / low + 1e-9))
        if smallest > largest:
            raise EvidenceError(
                f"Interval L{first.index:02d} fits no whole link count inside the accepted "
                f"per-link band ({scalar(low)}–{scalar(high)} px). Widen the limits."
            )
        bands.append({"joint": index, "first": first, "second": second, "distance": distance,
                      "low": smallest, "high": largest})
    total_low = sum(item["low"] for item in bands)
    total_high = sum(item["high"] for item in bands)
    supplied = options.raw.get("known_links")
    known_total = None
    if supplied not in (None, ""):
        entered_total = _optional_number(supplied, "known_links", 1, 100000)
        if entered_total != int(entered_total):
            raise GearDeskError("Known total links must be a whole number.")
        known_total = int(entered_total)
        if known_total < len(bands):
            raise EvidenceError("Known total links must be at least the number of visible intervals.")
        if not total_low <= known_total <= total_high:
            raise EvidenceError(
                f"Known total of {known_total} links is incompatible with the measured spans: "
                f"the joint solution only allows {total_low}–{total_high} links. "
                "Check the total or widen the per-link limits."
            )
        # Tighten every interval so the joint counts can still add to the total.
        for position, item in enumerate(bands):
            other_low = total_low - item["low"]
            other_high = total_high - item["high"]
            item["low"] = max(item["low"], known_total - other_high)
            item["high"] = min(item["high"], known_total - other_low)
        total_low = total_high = known_total
    return {"bands": bands, "total_low": total_low, "total_high": total_high,
            "known_total": known_total, "link_low": low, "link_high": high}


def _elongation(distance, links, nominal):
    return (distance / (links * nominal) - 1) * 100


def _span_block(intervals, nominal, options):
    solved = span_recheck(intervals, nominal, options)
    bands = solved["bands"]
    total_distance = sum(item["distance"] for item in bands)
    full_low = _elongation(total_distance, solved["total_high"], nominal)
    full_high = _elongation(total_distance, solved["total_low"], nominal)
    determined = [item for item in bands if item["low"] == item["high"]]
    # Longest supported interval whose link count is already fixed by the evidence.
    segment = max(determined, key=lambda item: item["distance"], default=None)
    segment_value = _elongation(segment["distance"], segment["low"], nominal) if segment else None
    mode = options.choice("span_choice", "span", ("span", "segment"))
    if mode == "segment" and segment is None:
        mode = "span"
        solved["segment_unavailable"] = True
    solved.update({
        "total_distance": total_distance,
        "full_low": full_low,
        "full_high": full_high,
        "full_unique": solved["total_low"] == solved["total_high"],
        "segment": segment,
        "segment_value": segment_value,
        "mode": mode,
    })
    return solved


def _range_text(low, high):
    low, high = int(low), int(high)
    return f"{low}" if low == high else f"{low}–{high}"


def chain_report(picture, setup, options):
    chain, fit = roller_path(picture, setup, options)
    pitches = [a.point.distance(b.point) for a, b in zip(chain[:-1], chain[1:])]
    median = np.median(pitches)
    nominal = options.number("link_px", median, 1, 3500)
    max_step = options.number("pitch_gap", .23, .03, .95)
    warning = options.number("elongation_limit", .02, .002, .55)
    intervals = consecutive(chain, nominal, max_step)
    observed = [entry[2] for entry in intervals if entry[3]]
    span = _span_block(intervals, nominal, options)
    bands = {item["joint"]: item for item in span["bands"]}
    result = Result("chain", "Chain pitch and elongation", setup.box)
    result.metric("Visible rollers", len(chain))
    result.metric("Usable joints", len(observed))
    result.metric("Nominal pitch", scalar(nominal), "px")
    result.metric("Average elongation", scalar((np.mean(observed) / nominal - 1) * 100) if observed else None, "%")
    result.metric("Guide departure", scalar(np.max(np.abs(fit.residuals))), "px")
    result.metric("Span total links", _range_text(span["total_low"], span["total_high"]), "links")
    if span["full_unique"]:
        result.metric("Full span elongation", scalar(span["full_low"]), "%")
    else:
        result.metric("Full span elongation range",
                      f"{scalar(span['full_low'])} – {scalar(span['full_high'])}", "%")
    if span["segment"] is not None:
        result.metric("Determined segment elongation", scalar(span["segment_value"]), "%")
    positions, values = [], []
    span_positions, span_values = [], []
    for joint, (first, second, distance, accepted) in enumerate(intervals, start=1):
        band = bands[joint]
        links_text = _range_text(band["low"], band["high"])
        implied_low = _elongation(distance, band["high"], nominal)
        implied_high = _elongation(distance, band["low"], nominal)
        implied_text = (
            f"{scalar(implied_low)}" if band["low"] == band["high"]
            else f"{scalar(implied_low)} – {scalar(implied_high)}"
        )
        error = distance / nominal - 1 if accepted else None
        tone = "ghost" if not accepted else "amber" if error >= warning else "mint"
        name = f"L{first.index:02d}"
        positions.append(first.index)
        values.append(error * 100 if error is not None else None)
        span_positions.append(first.index)
        span_values.append(scalar((implied_low + implied_high) / 2))
        result.overlays.append(line([
            (first.point.x, first.point.y), (second.point.x, second.point.y),
        ], name if len(chain) < 50 else "", tone))
        result.rows.append({
            "Joint": name, "Spacing px": scalar(distance), "Pitch measured mm": scalar(setup.scale.physical(distance)),
            "Extension %": scalar(error * 100) if error is not None else None,
            "Span links": links_text, "Span implied extension %": implied_text,
            "A x": scalar(first.point.x), "A y": scalar(first.point.y), "B x": scalar(second.point.x), "B y": scalar(second.point.y),
            "Status": "Gap / reject" if not accepted else "Over limit" if error >= warning else "Measured",
        })
    for roller in chain:
        result.overlays.append(dot(roller.point.x, roller.point.y, f"R{roller.index:02d}" if len(chain) < 50 else "", "violet"))
    result.traces.append(trace("Individual link extension", formatted_series(positions, values), "amber", "%"))
    result.traces.append(trace("Span implied extension", formatted_series(span_positions, span_values), "azure", "%"))
    _annotate_span(result, span)
    _span_notices(result, span)
    result.payload = {
        "guides": [roller.point.dump() for roller in chain], "nominal_px": scalar(nominal),
        "span_recheck": {
            "known_total": span["known_total"],
            "total_links": [span["total_low"], span["total_high"]],
            "full_span_elongation_pct": [scalar(span["full_low"]), scalar(span["full_high"])],
            "link_band_px": [scalar(span["link_low"]), scalar(span["link_high"])],
            "adopted_mode": span["mode"],
            "intervals": [
                {"joint": item["joint"], "from_roller": item["first"].index, "to_roller": item["second"].index,
                 "spacing_px": scalar(item["distance"]), "links": [item["low"], item["high"]]}
                for item in span["bands"]
            ],
            "determined_segment": None if span["segment"] is None else {
                "joint": span["segment"]["joint"],
                "from_roller": span["segment"]["first"].index,
                "to_roller": span["segment"]["second"].index,
                "links": span["segment"]["low"],
                "elongation_pct": scalar(span["segment_value"]),
            },
        },
    }
    return result


def _annotate_span(result, span):
    """Draw only the line supported by two real rollers; hidden rollers are never invented."""
    if span["mode"] == "segment" and span["segment"] is not None:
        item = span["segment"]
        label = f"L{item['first'].index:02d} span · {item['low']} links · {scalar(span['segment_value'])}%"
        result.overlays.append(line([
            (item["first"].point.x, item["first"].point.y),
            (item["second"].point.x, item["second"].point.y),
        ], label, "azure"))
        return
    first = span["bands"][0]["first"]
    last = span["bands"][-1]["second"]
    links = _range_text(span["total_low"], span["total_high"])
    value = (
        f"{scalar(span['full_low'])}%" if span["full_unique"]
        else f"{scalar(span['full_low'])}–{scalar(span['full_high'])}%"
    )
    result.overlays.append(line([
        (first.point.x, first.point.y), (last.point.x, last.point.y),
    ], f"Full span · {links} links · {value}", "azure"))


def _span_notices(result, span):
    if span["known_total"] is not None:
        result.note(
            f"Known total of {span['known_total']} links applied: interval link counts were solved "
            "jointly against the total, not rounded independently."
        )
    if span.get("segment_unavailable"):
        result.note("No interval has a uniquely determined link count; the full span reading is shown.", "warning")
    elif not span["full_unique"]:
        result.note(
            f"The full span still allows {span['total_low']}–{span['total_high']} links. Compare the full-span "
            "elongation range with the single determined-segment reading, then choose one to adopt."
        )
    if span["mode"] == "segment" and span["segment"] is not None:
        item = span["segment"]
        result.note(
            f"Adopted segment L{item['first'].index:02d}–L{item['second'].index:02d}: {item['low']} links "
            f"between the two photographed end rollers, {scalar(span['segment_value'])}% elongation. "
            "Intermediate rollers stay unmarked where the cover hides them."
        )


def roller_report(picture, setup, options):
    chain, _ = roller_path(picture, setup, options)
    maximum = options.number("roller_tolerance", 2.5, .02, 220)
    nominal = options.number("roller_diameter", np.median([roller.radius * 2 for roller in chain]), 1, 2000)
    result = Result("rollers", "Roller diameter and offset", setup.box)
    volume = []
    result.metric("Measured rollers", len(chain))
    result.metric("Reference diameter", scalar(nominal), "px")
    for roller in chain:
        value = roller.radius * 2
        offset = value - nominal
        volume.append(offset)
        state = "Inspect" if abs(offset) > maximum else "Within band"
        name = f"R{roller.index:02d}"
        result.overlays.append(arc(roller.point, 0, 360, roller.radius, name, "amber" if state == "Inspect" else "mint"))
        result.rows.append({
            "Roller": name, "Diameter px": scalar(value), "Diameter mm": scalar(setup.scale.physical(value)),
            "Datum distance px": scalar(roller.distance), "Track offset px": scalar(roller.lateral),
            "Diameter error px": scalar(offset), "Status": state,
        })
    result.metric("Largest diameter error", scalar(np.max(np.abs(volume))), "px")
    result.traces.append(trace("Diameter variation", formatted_series([item.distance for item in chain], volume), "violet", "px"))
    return result


def roller_at(picture, setup, options, point):
    chain, _ = roller_path(picture, setup, options)
    closest = min(chain, key=lambda roller: roller.point.distance(point))
    if closest.point.distance(point) > max(closest.radius * 1.25, 8):
        return {"Roller": None, "Position": None}
    return {
        "Roller": f"R{closest.index:02d}",
        "Position": closest.point.dump(),
        "Diameter px": scalar(2 * closest.radius),
        "Local offset px": scalar(closest.lateral),
        "Physical position mm": scalar(setup.scale.physical(closest.distance)),
    }


def chain_alignment_report(picture, setup, options):
    chain, fitted = roller_path(picture, setup, options)
    point_a, point_b = setup.section(minimum=20)
    angle = degrees(atan2(point_b.y - point_a.y, point_b.x - point_a.x)) % 180
    error = (fitted.degrees - angle + 90) % 180 - 90
    normal = np.asarray([-np.sin(fitted.direction), np.cos(fitted.direction)])
    accepted = fitted.along[fitted.included]
    first, last = fitted.point(np.min(accepted)), fitted.point(np.max(accepted))
    span = first.distance(last)
    limit = options.number("side_tolerance", 2.5, .15, 250)
    result = Result("chainline", "Chainline alignment", setup.box)
    result.metric("Track direction", scalar(fitted.degrees, 3), "°")
    result.metric("Angle to shop datum", scalar(error, 3), "°")
    result.metric("Covered span", scalar(span), "px")
    result.metric("Covered span", scalar(setup.scale.physical(span)), "mm")
    result.metric("Lateral RMS", digest(fitted.residuals)["rms"], "px")
    result.overlays.append(line([(first.x, first.y), (last.x, last.y)], "Fitted chainline"))
    result.overlays.append(line([(point_a.x, point_a.y), (point_b.x, point_b.y)], "Shop datum", "ghost"))
    for i, roller in enumerate(chain):
        residual = fitted.residuals[i]
        match = roller.point.moved(-residual * normal[0], -residual * normal[1])
        status = abs(residual) > limit
        result.overlays.append(line([(roller.point.x, roller.point.y), (match.x, match.y)], "", "amber" if status else "mint"))
        result.rows.append({
            "Roller": roller.index, "Departure px": scalar(residual),
            "Departure mm": scalar(setup.scale.physical(residual)), "Angle reference °": scalar(angle),
            "Original X": scalar(roller.point.x), "Original Y": scalar(roller.point.y),
        })
    result.traces.append(trace("Lateral residual", formatted_series([r.distance for r in chain], fitted.residuals), "amber", "px"))
    return result
