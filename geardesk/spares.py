"""Replacement-wheel comparison across independently photographed originals.

The workbench photograph keeps the driver and the original center distance.
Each replacement candidate is its own original with its own axis mark, scale
and index zero.  Candidates are placed virtually at the original physical
center distance; their envelopes are converted with their own mm/px and are
never rescaled to make a clearance threshold.
"""

from dataclasses import dataclass, field

import numpy as np

from .clearance_cycle import Boundary
from .errors import EvidenceError
from .geometry import Point
from .mesh import gear_pair_report, measured_axis
from .results import Result, dot, line, scalar, trace
from .sampling import formatted_series, polar_point, sampled_outline
from .teeth import inspect_teeth

MISSING_TOKEN = "缺证"
MISSING_FINDING = "缺证 · No joint evidence"


@dataclass
class SpareSource:
    slot: str
    asset: str
    title: str
    picture: object
    setup: object


@dataclass
class WheelEnvelope:
    role: str
    asset: str
    title: str
    center: Point
    mm_per_px: float | None
    boundary: Boundary
    coverage: float
    missing_arcs: list
    zero_angle: float
    axis_angle: float | None
    teeth: int | None
    visible_teeth: int | None
    setup_dump: dict = field(default_factory=dict)

    def radius_px(self, angle):
        return self.boundary.interpolate(angle)

    def radius_mm(self, angle):
        radius = self.boundary.interpolate(angle)
        if radius is None or not self.mm_per_px:
            return None
        return radius * self.mm_per_px

    def source_point(self, angle, radius_px):
        return polar_point(self.center, angle, radius_px)

    def source_ref(self, angle, radius_px):
        point = self.source_point(angle, radius_px)
        return {
            "asset": self.asset,
            "photo": self.title,
            "angle": scalar(angle, 4),
            "x": scalar(point.x, 3),
            "y": scalar(point.y, 3),
        }


def missing_runs(finite, step, minimum_degrees=2.0):
    """Circular runs of unsupported rays, merged across the 0/360 seam."""
    bad = ~np.asarray(finite, dtype=bool)
    count = len(bad)
    if count == 0 or not bad.any():
        return []
    if bad.all():
        return [{"start": 0.0, "end": 360.0, "width": 360.0, "rays": int(count)}]
    # Rotate so index zero sits on a supported ray; the run finder then has
    # no wrap-around run of its own to worry about.
    anchor = int(np.flatnonzero(~bad)[0])
    rotated = np.roll(bad, -anchor)
    changes = np.diff(rotated.astype(np.int8), prepend=0, append=0)
    starts = np.flatnonzero(changes == 1)
    ends = np.flatnonzero(changes == -1) - 1
    arcs = []
    for start, end in zip(starts, ends):
        width = float((end - start + 1) * step)
        if width + 1e-9 < minimum_degrees:
            continue
        raw_start = int((start + anchor) % count)
        start_deg = raw_start * step
        arcs.append({
            "start": scalar(start_deg % 360, 3),
            "end": scalar((start_deg + width) % 360, 3),
            "width": scalar(min(width, 360.0), 3),
            "rays": int(end - start + 1),
        })
    return arcs


def bridge_short_gaps(radii, step, max_degrees=1.5):
    """Linearly bridge isolated detector dropouts; longer unsupported arcs stay NaN."""
    values = np.asarray(radii, dtype=float).copy()
    bad = ~np.isfinite(values)
    if not bad.any() or bad.all():
        return values
    max_rays = max(1, int(round(max_degrees / step)))
    count = len(values)
    anchor = int(np.flatnonzero(~bad)[0])
    rotated = np.roll(values, -anchor)
    bad_rot = ~np.isfinite(rotated)
    changes = np.diff(bad_rot.astype(np.int8), prepend=0, append=0)
    starts = np.flatnonzero(changes == 1)
    ends = np.flatnonzero(changes == -1) - 1
    for start, end in zip(starts, ends):
        length = end - start + 1
        if length > max_rays:
            continue
        left = rotated[start - 1] if start - 1 >= 0 else rotated[-1]
        right_index = end + 1
        right = rotated[right_index] if right_index < count else rotated[0]
        if not (np.isfinite(left) and np.isfinite(right)):
            continue
        for offset in range(length):
            weight = (offset + 1) / (length + 1)
            rotated[start + offset] = left * (1 - weight) + right * weight
    return np.roll(rotated, anchor)


def build_envelope(picture, setup, options, role, *, asset="", title="",
                   axis_angle=None, count_override=None, evidence_arc=3.0):
    ring, radii, _ = sampled_outline(picture, setup, options)
    raw_finite = np.isfinite(radii)
    coverage = float(np.count_nonzero(raw_finite)) / max(1, len(radii))
    arcs = missing_runs(raw_finite, ring.step, evidence_arc)
    bridged = bridge_short_gaps(
        radii, ring.step, options.number("evidence_bridge", 1.5, 0.0, 12.0))
    order = np.argsort(ring.angles)
    angles = ring.angles[order]
    boundary = Boundary(angles, bridged[order], ring.step)
    teeth = None
    visible = None
    try:
        found = inspect_teeth(picture, setup, options)
        visible = len(found[3])
        teeth = visible
    except EvidenceError:
        visible = None
    if count_override:
        teeth = int(count_override)
    scale = setup.scale.mm_per_pixel if setup.scale.mm_per_pixel else None
    return WheelEnvelope(
        role=role, asset=asset or "", title=title or role.title(),
        center=ring.center, mm_per_px=scale, boundary=boundary,
        coverage=coverage, missing_arcs=arcs, zero_angle=float(setup.phase or 0.0),
        axis_angle=axis_angle, teeth=teeth, visible_teeth=visible,
        setup_dump=setup.dump(),
    )


def physical_center_distance(setup):
    if not setup.scale.mm_per_pixel:
        raise EvidenceError(
            "Set the known scale distance on the original: replacement photos are compared in millimetres "
            "with their own rulers."
        )
    return setup.center.distance(setup.mate) * setup.scale.mm_per_pixel


def cycle_settings(options, driver_teeth, driven_teeth):
    steps = options.integer("phase_steps", 36, 8, 240)
    from_angle = options.number("phase_from", 0, -360, 360)
    default_length = 360.0 / max(1, driver_teeth)
    through = options.number("phase_length", default_length, 0.5, 180)
    return steps, from_angle, through


def mesh_cycle(driver, driven, center_distance_mm, driver_teeth, driven_teeth,
               options, *, driven_facing=180.0):
    """Sweep one indexed tooth period; return scalar-safe rows + tightest row."""
    if not driver.mm_per_px or not driven.mm_per_px:
        raise EvidenceError("Both photographs need a calibrated ruler before a physical gap can be compared.")
    steps, from_angle, through = cycle_settings(options, driver_teeth, driven_teeth)
    sweep = np.linspace(from_angle, from_angle + through, steps)
    driver_axis = 0.0 if driver.axis_angle is None else driver.axis_angle
    rows = []
    for index, rotation in enumerate(sweep):
        mate_motion = rotation * driver_teeth / driven_teeth
        angle_a = (driver_axis - rotation) % 360
        angle_b = (driven_facing + mate_motion) % 360
        radius_a = driver.radius_px(angle_a)
        radius_b = driven.radius_px(angle_b)
        if radius_a is None or radius_b is None:
            gap = None
            ra_mm = None
            rb_mm = None
            ref_a = _safe_ref(driver, angle_a, radius_a)
            ref_b = _safe_ref(driven, angle_b, radius_b)
            finding = MISSING_FINDING
        else:
            ra_mm = radius_a * driver.mm_per_px
            rb_mm = radius_b * driven.mm_per_px
            gap = center_distance_mm - ra_mm - rb_mm
            ref_a = driver.source_ref(angle_a, radius_a)
            ref_b = driven.source_ref(angle_b, radius_b)
            finding = None
        rows.append({
            "step": index + 1,
            "rotation": float(rotation),
            "angle_a": float(angle_a),
            "angle_b": float(angle_b),
            "radius_a_mm": ra_mm,
            "radius_b_mm": rb_mm,
            "gap_mm": gap,
            "ref_a": ref_a,
            "ref_b": ref_b,
            "finding": finding,
        })
    supported = [row for row in rows if row["gap_mm"] is not None]
    tightest = min(supported, key=lambda row: row["gap_mm"]) if supported else None
    return rows, tightest


def _safe_ref(wheel, angle, radius):
    """Provenance even when the exact ray was unsupported: use the nearest edge."""
    if radius is not None:
        return wheel.source_ref(angle, radius)
    angles = wheel.boundary.angles
    distances = wheel.boundary.distances
    finite = np.isfinite(distances)
    if finite.any():
        separation = np.abs(((angles - angle + 180) % 360) - 180)
        index = int(np.argmin(np.where(finite, separation, np.inf)))
        near_angle = float(angles[index])
        near_radius = float(distances[index])
        ref = wheel.source_ref(near_angle, near_radius)
        ref["requested_angle"] = scalar(angle, 4)
        ref["evidence"] = "nearest supported rim point"
        return ref
    return {"asset": wheel.asset, "photo": wheel.title, "angle": scalar(angle, 4),
            "x": None, "y": None, "evidence": "rim unsupported"}


def serialize_cycle_row(row, threshold_mm, *, candidate=None):
    ref_a, ref_b = row["ref_a"], row["ref_b"]
    gap = row["gap_mm"]
    if gap is None:
        finding = MISSING_FINDING
    elif gap < threshold_mm:
        finding = "Review · below allowed minimum"
    else:
        finding = "Measured"
    flat = {
        "Step": row["step"],
        "Driver motion °": scalar(row["rotation"], 4),
        "Driver source °": scalar(row["angle_a"], 4),
        "Driven source °": scalar(row["angle_b"], 4),
        "Driver radius mm": scalar(row["radius_a_mm"], 4),
        "Driven radius mm": scalar(row["radius_b_mm"], 4),
        "Projected gap mm": scalar(gap, 5),
        "Driver photo": ref_a.get("photo"),
        "Driver asset": ref_a.get("asset"),
        "Driven photo": ref_b.get("photo"),
        "Driven asset": ref_b.get("asset"),
        "Driver X": ref_a.get("x"),
        "Driver Y": ref_a.get("y"),
        "Driven X": ref_b.get("x"),
        "Driven Y": ref_b.get("y"),
        "Finding": finding,
    }
    # The driver is the current workbench original, so the usual row click
    # probe keeps working through these coordinates.
    flat["Original X"] = ref_a.get("x")
    flat["Original Y"] = ref_a.get("y")
    if candidate is not None:
        flat = {"Candidate": candidate, **flat}
    return flat


def tightest_payload(row):
    if row is None:
        return None
    return {
        "step": row["step"],
        "driver_motion_deg": scalar(row["rotation"], 4),
        "gap_mm": scalar(row["gap_mm"], 5),
        "driver_angle_deg": scalar(row["angle_a"], 4),
        "driven_angle_deg": scalar(row["angle_b"], 4),
        "driver": row["ref_a"],
        "driven": row["ref_b"],
    }


def threshold_from_options(options, setup):
    raw = options.raw
    for key in ("min_clearance_mm", "allowed_min_clearance_mm", "minimum_gap_mm", "clearance_mm"):
        if raw.get(key) not in (None, ""):
            return options.number(key, 0.0, 0.0, 100000.0)
    # Pixel floors keep their established meaning and convert through this photo's scale.
    for key in ("cycle_clearance", "min_clearance"):
        if raw.get(key) not in (None, "") and setup.scale.mm_per_pixel:
            return float(raw[key]) * setup.scale.mm_per_pixel
    return 0.0


def evaluate_candidate(source, driver, setup, options, *, original_ratio,
                       driver_teeth, center_distance_mm, threshold_mm):
    slot = source.slot
    count_override = _candidate_count_override(options.raw, slot)
    axis_hint = _candidate_axis_hint(options.raw, slot)
    try:
        driven = build_envelope(
            source.picture, source.setup, options, f"spare {slot}",
            asset=source.asset, title=source.title, count_override=count_override,
            evidence_arc=options.number("evidence_arc", 3.0, 0.0, 90.0),
        )
        if axis_hint is not None:
            driven.axis_angle = axis_hint
        facing = _candidate_facing(options.raw, slot)
        if driven.teeth is None:
            raise EvidenceError("The spare outline does not show enough distinct teeth to count them.")
        cycle_rows, tight = mesh_cycle(
            driver, driven, center_distance_mm, driver_teeth, driven.teeth, options,
            driven_facing=180.0 if facing is None else facing,
        )
    except EvidenceError as err:
        return {
            "slot": slot, "asset": source.asset, "title": source.title,
            "available": False, "verdict": "analysis_error",
            "verdict_label": f"Cannot evaluate · {err}", "error": str(err),
        }, [], None

    supported = [row for row in cycle_rows if row["gap_mm"] is not None]
    missing = len(cycle_rows) - len(supported)
    gaps = [row["gap_mm"] for row in supported]
    min_gap = min(gaps) if gaps else None
    max_gap = max(gaps) if gaps else None
    below = sum(gap < threshold_mm for gap in gaps)
    cycle_complete = missing == 0 and bool(supported)
    rim_gap = bool(driven.missing_arcs)
    evidence_complete = cycle_complete and not rim_gap
    ratio = driven.teeth / driver_teeth
    ratio_delta = abs(ratio - original_ratio) if original_ratio is not None else None
    meets = min_gap is not None and min_gap + 1e-9 >= threshold_mm and below == 0
    if not cycle_complete:
        verdict = "missing_cycle_evidence"
        label = f"{MISSING_TOKEN} · {missing} cycle position(s) unsupported"
    elif rim_gap:
        verdict = "missing_rim_evidence"
        label = f"{MISSING_TOKEN} · rim arc not visible; cannot certify full cycle"
    elif not meets:
        verdict = "below_limit"
        label = f"Below allowed clearance ({below} step(s))"
    else:
        verdict = "pass"
        label = "Full cycle meets the allowed minimum"
    summary = {
        "slot": slot,
        "asset": source.asset,
        "title": source.title,
        "available": True,
        "center": driven.center.dump(),
        "mm_per_px": scalar(driven.mm_per_px, 6),
        "scale": None if not driven.mm_per_px else f"{scalar(1 / driven.mm_per_px, 3)} px/mm",
        "teeth": driven.teeth,
        "visible_teeth": driven.visible_teeth,
        "ratio": scalar(ratio, 5),
        "ratio_delta": scalar(ratio_delta, 5),
        "center_distance_mm": scalar(center_distance_mm, 5),
        "min_gap_mm": scalar(min_gap, 5),
        "max_gap_mm": scalar(max_gap, 5),
        "threshold_mm": scalar(threshold_mm, 5),
        "steps_supported": len(supported),
        "steps_total": len(cycle_rows),
        "steps_missing": missing,
        "steps_below_limit": below,
        "rim_coverage": scalar(driven.coverage, 5),
        "rim_gaps": driven.missing_arcs,
        "cycle_complete": cycle_complete,
        "rim_complete": not rim_gap,
        "evidence_complete": evidence_complete,
        "meets_clearance": bool(meets),
        "usable": bool(cycle_complete and driven.teeth),
        "passes": verdict == "pass",
        "verdict": verdict,
        "verdict_label": label,
        "tightest": tightest_payload(tight),
        "driven_facing": 180.0 if facing is None else facing,
        "setup": driven.setup_dump,
    }
    handoff = {
        "tool": "phasecycle",
        "asset": None,  # filled by caller with the workbench asset key
        "setup": setup.dump(),
        "options": {
            "mate_asset": source.asset,
            "mate_setup_asset": source.asset,
            "mate_setup": driven.setup_dump,
            "center_distance_mm": scalar(center_distance_mm, 6),
            "driver_teeth": driver_teeth,
            "mate_teeth": driven.teeth,
            "min_clearance_mm": scalar(threshold_mm, 6),
            "phase_steps": len(cycle_rows),
            "phase_from": options.raw.get("phase_from", 0),
            "phase_length": scalar(
                options.raw.get("phase_length", 360.0 / max(1, driver_teeth)), 5),
            "samples": options.raw.get("samples", 720),
            "min_edge": options.raw.get("min_edge", 0.105),
            "polarity": options.raw.get("polarity", "bright"),
            "driven_facing": summary["driven_facing"],
            "spare_label": f"Spare {slot}",
        },
    }
    summary["handoff"] = handoff
    flat_rows = [serialize_cycle_row(row, threshold_mm, candidate=slot.upper()) for row in cycle_rows]
    return summary, flat_rows, cycle_rows


def _candidate_count_override(raw, slot):
    for key in (f"{slot}_teeth", f"spare_{slot}_teeth", f"candidate_{slot}_teeth"):
        if raw.get(key) not in (None, ""):
            return int(raw[key])
    return None


def _candidate_axis_hint(raw, slot):
    for key in (f"{slot}_axis_angle", f"spare_{slot}_axis"):
        if raw.get(key) not in (None, ""):
            return float(raw[key])
    return None


def _candidate_facing(raw, slot):
    for key in (f"{slot}_facing", f"spare_{slot}_facing", "driven_facing"):
        if raw.get(key) not in (None, ""):
            return float(raw[key])
    return None


def compare_candidates(candidates, original_ratio):
    usable = [item for item in candidates if item.get("usable")]
    certified = [item for item in usable if item.get("evidence_complete")]
    ratio_pool = [item for item in usable if item.get("ratio_delta") is not None]
    gap_pool = [item for item in usable if item.get("min_gap_mm") is not None]
    ratio_pick = min(ratio_pool, key=lambda item: item["ratio_delta"])["slot"] if ratio_pool else None
    clearance_pick = max(gap_pool, key=lambda item: item["min_gap_mm"])["slot"] if gap_pool else None
    evidence_ok = all(item.get("evidence_complete") for item in candidates if item.get("available"))
    both = len(candidates) == 2 and len(usable) == 2 and evidence_ok
    if len(usable) == 2 and ratio_pick and clearance_pick:
        if ratio_pick == clearance_pick:
            text = (f"Spare {ratio_pick.upper()} is closest to the original ratio and also has the largest "
                    "full-cycle minimum clearance.")
        else:
            text = (f"Spare {ratio_pick.upper()} keeps the transmission ratio closest to the original; "
                    f"spare {clearance_pick.upper()} has the larger full-cycle minimum clearance. Adopt either "
                    "according to priority.")
    elif len(usable) == 1:
        text = f"Only spare {usable[0]['slot'].upper()} has a fully supported mesh cycle."
    else:
        text = "Neither spare has a fully evidenced mesh cycle; mark the unclear rim before adoption."
    incomplete = [item["slot"].upper() for item in usable if not item.get("evidence_complete")]
    if incomplete:
        text += (" Spare " + " and ".join(incomplete) +
                 " carries 缺证 rim evidence, so it cannot be declared qualified throughout the full cycle.")
    return {
        "original_ratio": scalar(original_ratio, 5),
        "ratio_pick": ratio_pick,
        "clearance_pick": clearance_pick,
        "both_usable": both,
        "both_cycle_supported": len(usable) == 2,
        "evidence_complete": evidence_ok,
        "same_winner": bool(ratio_pick and ratio_pick == clearance_pick),
        "recommendation": text,
    }


def spare_pair_report(picture, setup, options, sources, *, driver_asset="", driver_title=""):
    # Preserve the ordinary same-photograph Gear pair fit report unchanged.
    result = gear_pair_report(picture, setup, options)
    axis, distance_px = measured_axis(setup)
    center_distance_mm = physical_center_distance(setup)
    threshold_mm = threshold_from_options(options, setup)

    from .mesh import wheel_pair
    first, second = wheel_pair(picture, setup, options)
    detected_driver = len(first[3])
    detected_driven = len(second[3])
    driver_teeth = options.integer("driver_teeth", detected_driver, 6, 480)
    original_ratio = detected_driven / detected_driver if detected_driver else None

    driver = build_envelope(
        picture, setup, options, "driver", asset=driver_asset, title=driver_title or "Workbench driver",
        axis_angle=axis, count_override=driver_teeth,
    )
    block = {
        "mode": "replacement",
        "driver_asset": driver_asset,
        "driver_title": driver_title,
        "center_distance_px": scalar(distance_px, 4),
        "center_distance_mm": scalar(center_distance_mm, 5),
        "original_driver_teeth": detected_driver,
        "original_driven_teeth": detected_driven,
        "original_ratio": scalar(original_ratio, 5),
        "threshold_mm": scalar(threshold_mm, 5),
        "candidates": [],
        "comparison": None,
        "adopted_candidate": options.raw.get("adopt_candidate"),
    }
    all_rows = []
    for source in sources:
        summary, rows, raw_cycle = evaluate_candidate(
            source, driver, setup, options, original_ratio=original_ratio,
            driver_teeth=driver_teeth, center_distance_mm=center_distance_mm,
            threshold_mm=threshold_mm,
        )
        if summary.get("handoff"):
            summary["handoff"]["asset"] = driver_asset
        block["candidates"].append(summary)
        all_rows.extend(rows)
        if summary.get("available"):
            gaps = [row["gap_mm"] for row in raw_cycle]
            result.traces.append(trace(
                f"Spare {source.slot.upper()} gap",
                formatted_series(range(1, len(gaps) + 1), gaps),
                "violet" if source.slot == "b" else "amber", "mm",
            ))
            tight = summary.get("tightest")
            if tight:
                ref = tight["driver"]
                result.overlays.append(dot(ref["x"], ref["y"], f"{source.slot.upper()} tightest",
                                           "violet" if source.slot == "b" else "amber"))
    block["comparison"] = compare_candidates(block["candidates"], original_ratio)
    adopted = block["adopted_candidate"]
    if adopted:
        chosen = next((c for c in block["candidates"] if c.get("slot") == adopted), None)
        if chosen and chosen.get("handoff"):
            block["handoff"] = chosen["handoff"]
            result.note(f"Spare {adopted.upper()} adopted for the Mesh cycle handoff.", "mint")
    result.payload["replacement"] = block
    if all_rows:
        result.rows.extend(all_rows)
    result.metric("Original center distance", scalar(center_distance_mm), "mm")
    result.metric("Allowed minimum gap", scalar(threshold_mm), "mm")
    for candidate in block["candidates"]:
        prefix = f"Spare {candidate['slot'].upper()}"
        if not candidate.get("available"):
            result.metric(f"{prefix} evidence", "Cannot evaluate", tone="amber")
            result.note(f"{prefix}: {candidate.get('error')}", "warning")
            continue
        tone = "mint" if candidate["passes"] else "amber"
        result.metric(f"{prefix} ratio", candidate["ratio"], f"{candidate['teeth']}T / {driver_teeth}")
        result.metric(f"{prefix} min cycle gap", candidate["min_gap_mm"], "mm", tone)
        result.metric(f"{prefix} cycle evidence",
                      f"{candidate['steps_supported']}/{candidate['steps_total']}",
                      "steps", "" if candidate["cycle_complete"] else "amber")
        result.note(f"{prefix}: {candidate['verdict_label']}",
                    "warning" if candidate["verdict"] != "pass" else "info")
    comparison = block["comparison"]
    if comparison:
        result.note(comparison["recommendation"], "info")
    return result


def cross_phase_report(picture, setup, options, source, *, driver_asset="", driver_title=""):
    """Mesh cycle with the driven envelope supplied by another photograph."""
    axis, _ = measured_axis(setup)
    center_distance_mm = options.raw.get("center_distance_mm")
    if center_distance_mm not in (None, ""):
        center_distance_mm = float(center_distance_mm)
    else:
        center_distance_mm = physical_center_distance(setup)
    threshold_mm = threshold_from_options(options, setup)
    driver_count = options.integer("driver_teeth", 24, 6, 480)
    driven_count = options.integer("mate_teeth", 18, 6, 480)
    facing = options.number("driven_facing", 180.0, -360.0, 720.0)
    driver = build_envelope(
        picture, setup, options, "driver", asset=driver_asset,
        title=driver_title or "Workbench driver", axis_angle=axis, count_override=driver_count,
    )
    driven = build_envelope(
        source.picture, source.setup, options, "driven", asset=source.asset,
        title=source.title, count_override=driven_count,
    )
    rows, tight = mesh_cycle(
        driver, driven, center_distance_mm, driver_count, driven_count, options,
        driven_facing=facing,
    )
    output = Result("phasecycle", "Axial clearance through one mesh cycle (two photos)", setup.box)
    flat_rows = [serialize_cycle_row(row, threshold_mm) for row in rows]
    output.rows.extend(flat_rows)
    supported = [row for row in rows if row["gap_mm"] is not None]
    if not supported:
        raise EvidenceError("The surveyed rotation never shows a jointly supported reading in either photograph.")
    gaps = [row["gap_mm"] for row in supported]
    worst = min(supported, key=lambda row: row["gap_mm"])
    best = max(supported, key=lambda row: row["gap_mm"])
    bad = sum(gap < threshold_mm for gap in gaps)
    missing = len(rows) - len(supported)
    output.metric("Minimum projected gap", scalar(worst["gap_mm"]), "mm",
                  "amber" if worst["gap_mm"] < threshold_mm else "mint")
    output.metric("Largest projected gap", scalar(best["gap_mm"]), "mm")
    output.metric("Center distance", scalar(center_distance_mm), "mm")
    output.metric("Allowed minimum", scalar(threshold_mm), "mm")
    output.metric("Measured positions", len(supported), f"/ {len(rows)}")
    output.metric("Below clearance", bad)
    output.metric("Missing evidence", missing, "steps", "amber" if missing else "")
    output.metric("Minimum at driver angle", scalar(worst["angle_a"], 3), "°")
    output.traces.append(trace(
        "Projected gap (mm)", formatted_series(range(1, len(rows) + 1), [r["gap_mm"] for r in rows]),
        "amber", "mm",
    ))
    output.overlays.append(line(
        [(setup.center.x, setup.center.y), (setup.mate.x, setup.mate.y)], "Original shaft axis", "ghost"))
    for label, row, tone in (("Minimum", worst, "amber"), ("Maximum", best, "violet")):
        ref = row["ref_a"]
        if ref.get("x") is not None:
            output.overlays.append(dot(ref["x"], ref["y"], f"{label} driver", tone))
    tight_info = tightest_payload(worst)
    output.payload["mesh_cycle"] = {
        "mode": "cross_photo",
        "driver_asset": driver_asset,
        "driver_title": driver_title,
        "driven_asset": source.asset,
        "driven_title": source.title,
        "center_distance_mm": scalar(center_distance_mm, 5),
        "threshold_mm": scalar(threshold_mm, 5),
        "steps_total": len(rows),
        "steps_supported": len(supported),
        "steps_missing": missing,
        "tightest": tight_info,
    }
    da, db = worst["ref_a"], worst["ref_b"]
    output.note(
        f"Tightest gap {scalar(worst['gap_mm'])} mm at step {worst['step']}: driver end from "
        f"“{da.get('photo')}” ({da.get('x')}, {da.get('y')}); driven end from “{db.get('photo')}” "
        f"({db.get('x')}, {db.get('y')}).",
        "warning" if worst["gap_mm"] < threshold_mm else "info",
    )
    if missing:
        output.note(
            f"{MISSING_TOKEN}: {missing} cycle position(s) lack joint rim evidence; the spare cannot be "
            "certified over the full cycle from these photographs.", "warning")
    if driven.missing_arcs:
        output.note(
            f"{MISSING_TOKEN}: {len(driven.missing_arcs)} unsupported rim arc(s) in “{source.title}”; "
            "do not claim this item passes throughout.", "warning")
    output.note("Each envelope uses its own ruler and axis zero; the spare was not stretched to fit the gap.")
    return output
