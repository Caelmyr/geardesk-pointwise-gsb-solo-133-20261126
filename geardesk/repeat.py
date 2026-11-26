from dataclasses import dataclass
from math import cos, radians, sin

import numpy as np

from .errors import EvidenceError
from .geometry import Point
from .results import Result, dot, line, scalar, trace
from .sampling import digest, formatted_series, polar_point, radial_ring, sample_in_box, straight_samples, supported_mean


@dataclass(frozen=True)
class RepeatMap:
    a: Point
    b: Point
    b_dx: float
    b_dy: float
    scale: float
    rotation: float

    @classmethod
    def from_setup(cls, setup, options):
        return cls(
            setup.center, setup.mate,
            options.number("ref_dx", 0, -18000, 18000), options.number("ref_dy", 0, -18000, 18000),
            options.number("ref_scale", 1, .35, 3),
            options.number("ref_angle", 0, -180, 180),
        )

    def map(self, x, y):
        direction = radians(self.rotation)
        dx = (x - self.a.x) * self.scale
        dy = (y - self.a.y) * self.scale
        x_ref = self.b.x + self.b_dx + dx * cos(direction) - dy * sin(direction)
        y_ref = self.b.y + self.b_dy + dx * sin(direction) + dy * cos(direction)
        return x_ref, y_ref

    def dump(self):
        return {
            "anchor_primary": self.a.dump(), "anchor_repeat": self.b.dump(),
            "offset": [self.b_dx, self.b_dy], "scale": self.scale, "degrees": self.rotation,
        }


def difference(picture, reference, setup, options):
    box = setup.box
    if box.area > 1_800_000:
        raise EvidenceError("The repeat comparison requires an inspection box under 1.8 million pixels.")
    y, x = np.mgrid[box.y:box.bottom, box.x:box.right]
    mapping = RepeatMap.from_setup(setup, options)
    other_x, other_y = mapping.map(x, y)
    other, usable = reference.sample_linear(other_x, other_y)
    own = picture.gray[box.slices]
    accepted = usable & picture.valid[box.slices]
    return own, other, accepted, mapping


def difference_report(picture, reference, setup, options, ref_key):
    own, other, valid, mapping = difference(picture, reference, setup, options)
    if np.count_nonzero(valid) < 16:
        raise EvidenceError("The two originals do not have enough shared opaque pixels in this mapping.")
    offset = own - other
    absolute = np.abs(offset)
    score = absolute[valid]
    threshold = options.number("difference_mark", .11, .01, .9)
    result = Result("repeat", "Repeat photograph comparison", setup.box)
    result.metric("Shared pixels", int(np.count_nonzero(valid)), "px²")
    result.metric("Shared coverage", scalar(np.mean(valid) * 100, 2), "%")
    result.metric("Median absolute difference", digest(score)["median"], "luma")
    result.metric("Pixels above tolerance", scalar(np.mean(score >= threshold) * 100, 2), "%")
    result.metric("Mean signed tone shift", scalar(np.mean(offset[valid])), "luma")
    box = setup.box
    y_edges = np.rint(np.linspace(0, box.height, min(7, box.height + 1))).astype(int)
    x_edges = np.rint(np.linspace(0, box.width, min(9, box.width + 1))).astype(int)
    for y0, y1 in zip(y_edges[:-1], y_edges[1:]):
        for x0, x1 in zip(x_edges[:-1], x_edges[1:]):
            bounds = slice(y0, y1), slice(x0, x1)
            support = valid[bounds]
            peak_y, peak_x = np.unravel_index(np.argmax(np.where(support, absolute[bounds], -1)), support.shape)
            source_x, source_y = box.x + x0 + peak_x, box.y + y0 + peak_y
            available = int(np.count_nonzero(support))
            confidence = float(absolute[y0 + peak_y, x0 + peak_x]) if available else None
            rx, ry = mapping.map(source_x, source_y)
            if confidence is not None and confidence >= threshold:
                result.overlays.append(dot(source_x, source_y, "Change", "amber"))
            result.rows.append({
                "Primary x": int(source_x) if available else None, "Primary y": int(source_y) if available else None,
                "Repeat x": scalar(rx) if available else None, "Repeat y": scalar(ry) if available else None,
                "Support": available, "Largest change": scalar(confidence),
            })
    row_mean, support = supported_mean(absolute, valid)
    result.traces.append(trace("Mean difference by column", formatted_series(np.arange(box.x, box.right), row_mean), "violet", "luma"))
    result.traces.append(trace("Shared samples by column", formatted_series(np.arange(box.x, box.right), support), "mint", "px"))
    result.payload = {"reference": ref_key, "transform": mapping.dump()}
    return result


def difference_png(picture, reference, setup, options):
    from PIL import Image

    own, other, valid, _ = difference(picture, reference, setup, options)
    level = np.clip(127 + (own - other) * 250, 0, 255).astype(np.uint8)
    blue = np.clip(127 - (own - other) * 250, 0, 255).astype(np.uint8)
    neutral = np.clip(150 - np.abs(own - other) * 200, 0, 255).astype(np.uint8)
    data = np.stack((level, neutral, blue, valid.astype(np.uint8) * 255), axis=-1)
    return Image.fromarray(data)


def difference_point(picture, reference, setup, options, point):
    if not setup.box.contains(point.x, point.y):
        return {"Evidence": "Outside selected box"}
    mapping = RepeatMap.from_setup(setup, options)
    x, y = mapping.map(point.x, point.y)
    first, a = picture.sample_linear(np.asarray([point.x]), np.asarray([point.y]))
    second, b = reference.sample_linear(np.asarray([x]), np.asarray([y]))
    return {
        "Primary X": scalar(point.x), "Primary Y": scalar(point.y), "Repeat X": scalar(x), "Repeat Y": scalar(y),
        "Primary luma": scalar(first[0]) if a[0] else None, "Repeat luma": scalar(second[0]) if b[0] else None,
        "Difference": scalar(first[0] - second[0]) if a[0] and b[0] else None,
    }


def _angular_alignment(first, other, good_first, good_second, max_steps, step):
    records = []
    for shift in range(-max_steps, max_steps + 1):
        point = np.roll(other, shift)
        supported = good_first & np.roll(good_second, shift)
        amount = np.count_nonzero(supported)
        if amount < len(first) * .30:
            continue
        a = first[supported]
        b = point[supported]
        da, db = a - np.mean(a), b - np.mean(b)
        denom = float(np.linalg.norm(da) * np.linalg.norm(db))
        if denom <= 1e-9:
            continue
        score = float(da @ db / denom)
        records.append((shift * step, score, amount))
    if not records:
        raise EvidenceError("There is no sufficiently variable common evidence around the motion ring.")
    return records


def rotation_report(picture, reference, setup, options, ref_key):
    requested = options.number("motion_ring", (setup.inner + setup.outer) * .5, 2, 6000)
    band = options.number("motion_band", 4.5, 1, 90)
    limit = options.number("motion_range", 8, .5, 90)
    angular_samples = options.integer("motion_samples", 720, 120, 1440)
    mapping = RepeatMap.from_setup(setup, options)
    ref_x, ref_y = mapping.map(setup.center.x, setup.center.y)
    reference_center = Point(ref_x, ref_y)
    first = radial_ring(picture, setup.box, setup.center, max(.5, requested - band), requested + band, angular_samples, setup.phase)
    second_radius = requested * mapping.scale
    second = radial_ring(
        reference, reference.bounds, reference_center, max(.5, (requested - band) * mapping.scale),
        (requested + band) * mapping.scale, angular_samples, setup.phase + mapping.rotation,
    )
    a, a_count = first.values_at(requested, band)
    b, b_count = second.values_at(second_radius, band * mapping.scale)
    records = _angular_alignment(a, b, a_count > 0, b_count > 0, round(limit / first.step), first.step)
    ranking = sorted(records, key=lambda rec: (-rec[1], abs(rec[0]), rec[0]))
    shift, score, support = ranking[0]
    distant = next((item for item in ranking[1:] if abs(item[0] - shift) >= 2 * first.step), None)
    tangential = np.radians(-shift) * requested
    output = Result("rotation", "Travel between two stops", setup.box)
    output.metric("Repeat rotation", scalar(-shift, 3), "°")
    output.metric("Travel at radius", scalar(tangential), "px")
    output.metric("Travel at radius", scalar(setup.scale.physical(tangential)), "mm")
    output.metric("Correlation", scalar(score, 4))
    output.metric("Joint samples", int(support))
    if distant is not None and score - distant[1] <= .035:
        output.note("Another translation fits the ring almost as well. Consider a visible index mark.", "warning")
    if abs(shift) >= limit - first.step:
        output.note("The peak reaches the search limit. An angle outside the range may fit better.", "warning")
    angular = [rec[0] for rec in records]
    output.traces.append(trace("Candidate alignment", formatted_series(angular, [rec[1] for rec in records]), "mint"))
    output.traces.append(trace("Shared support", formatted_series(angular, [rec[2] for rec in records]), "violet", "rays"))
    a_point = polar_point(setup.center, setup.phase, requested)
    b_point = polar_point(setup.center, setup.phase - shift, requested)
    output.overlays.extend([
        dot(a_point.x, a_point.y, "Index start"),
        dot(b_point.x, b_point.y, "Travel estimate", "amber"),
        line([(a_point.x, a_point.y), (b_point.x, b_point.y)], tone="amber"),
    ])
    for candidate in ranking[:14]:
        output.rows.append({"Repeat angle °": scalar(-candidate[0], 3), "Score": scalar(candidate[1], 5), "Common samples": int(candidate[2])})
    output.payload = {"reference": ref_key, "transform": mapping.dump(), "motion_radius": requested, "angle": -shift}
    return output
