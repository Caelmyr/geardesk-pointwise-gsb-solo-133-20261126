"""Render a simulated reworked wheel hub face with two directional keyseats.

The hub is a standalone deterministic sample so the existing bundled images keep
their SHA-256 identity. The slots are asymmetric so the deepest-bite and maximum
angular-clearance placements diverge. The first slot ends at a genuinely
transparent notch (no edge evidence), while the second runs under an opaque
rework cover plate; both must be refused as free insertion space.
"""
import argparse
import json
from hashlib import sha256
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

W, H = 900, 900


def backdrop(seed):
    ys, xs = np.indices((H, W))
    rng = np.random.default_rng(seed)
    light = 12 * np.exp(-(((xs - W * .62) / (W * .7)) ** 2 + ((ys - H * .3) / (H * .9)) ** 2))
    texture = light + rng.normal(0, 1.5, (H, W)) + np.sin(xs / 7.5 + ys / 29) * .8
    base = np.empty((H, W, 4), dtype=np.uint8)
    base[:, :, :3] = np.clip(np.asarray((43, 47, 50))[None, None, :] + texture[:, :, None], 0, 255)
    base[:, :, 3] = 255
    return base, xs, ys, rng


def polar(xs, ys, center):
    cx, cy = center
    dx, dy = xs - cx, ys - cy
    return np.hypot(dx, dy), (np.degrees(np.arctan2(dy, dx)) + 360) % 360


def keyseat_mask(xs, ys, center, heading, mouth_half_angle, bore_radius, floor_radius):
    rad, angle = polar(xs, ys, center)
    delta = (angle - heading + 180) % 360 - 180
    return (np.abs(delta) <= mouth_half_angle) & (rad >= bore_radius) & (rad <= floor_radius)


def rotated_box(center, heading, inner, outer, half_width):
    """Corners of a radial rounded-rect cover aligned with ``heading``."""
    alpha = np.radians(heading)
    ux, uy = np.cos(alpha), np.sin(alpha)
    nx, ny = -uy, ux
    cx, cy = center

    def corner(radius, across):
        return (cx + ux * radius + nx * across, cy + uy * radius + ny * across)

    return [corner(inner, -half_width), corner(outer, -half_width),
            corner(outer, half_width), corner(inner, half_width)]


def ruler(draw, x, y, pixels, labels):
    draw.rounded_rectangle([x - 14, y - 12, x + pixels + 18, y + 35], 6, fill=(180, 184, 177))
    draw.line([(x, y), (x + pixels, y)], fill=(34, 44, 44), width=2)
    for mark in range(0, pixels + 1, 10):
        height = 19 if mark % 50 == 0 else 12 if mark % 20 == 0 else 6
        draw.line([(x + mark, y), (x + mark, y + height)], fill=(29, 40, 42), width=1)
    for dx, label in labels:
        draw.text((x + dx - 6, y + 20), label, fill=(19, 24, 24))


def slot_polygon(center, heading, left_mouth, right_mouth, left_floor, right_floor, bore_radius, floor_radius):
    """Asymmetric radial slot with independent wall angles at mouth and floor.

    The four corners are the left/right shoulders on the bore circle and the
    left/right corners at the slot floor, so one wall can converge faster than
    the other and the two placement rules pick different directions.
    """
    alpha = np.radians(heading)
    ux, uy = np.cos(alpha), np.sin(alpha)
    nx, ny = -uy, ux
    cx, cy = center

    def point(radius, half_deg):
        across = radius * np.tan(np.radians(half_deg))
        return (cx + ux * radius + nx * across, cy + uy * radius + ny * across)

    return [
        point(bore_radius, -left_mouth), point(floor_radius, -left_floor),
        point(floor_radius, right_floor), point(bore_radius, right_mouth),
    ]


def raster_polygon(width, height, polygon):
    mask = Image.new("L", (width, height), 0)
    ImageDraw.Draw(mask).polygon([(round(x), round(y)) for x, y in polygon], fill=255)
    return np.asarray(mask) > 0


def render_hub():
    buf, xs, ys, rng = backdrop(71)
    height, width = buf.shape[:2]
    center = (430, 425)
    outer_radius, bore_radius = 330, 96
    rad, angle = polar(xs, ys, center)
    shade = 16 * np.sin(rad / 13.5) + 9 * np.cos(np.radians(angle + 40)) + rng.normal(0, 2.1, rad.shape)
    material_value = np.clip(132 + shade, 48, 232)
    body = (rad <= outer_radius) & (rad >= bore_radius)

    # Two reworked keyseats on different headings. Each has a wide mouth that
    # narrows toward the floor, with unequal wall angles so the direction of
    # greatest bite differs from the direction with the most balanced clearance.
    seat_a_floor = bore_radius + 52
    seat_b_floor = bore_radius + 38
    poly_a = slot_polygon(center, 18, 12.0, 12.0, 3.4, 8.6, bore_radius, seat_a_floor)
    poly_b = slot_polygon(center, 146, 9.0, 9.0, 2.6, 6.8, bore_radius, seat_b_floor)
    seat_a = raster_polygon(width, height, poly_a)
    seat_b = raster_polygon(width, height, poly_b)
    body &= ~(seat_a | seat_b)

    warm = (material_value * 1.04 + 6).astype(np.uint8)
    buf[:, :, 0][body] = np.clip(warm[body], 0, 255)
    buf[:, :, 1][body] = np.clip(material_value[body].astype(np.uint8), 0, 255)
    buf[:, :, 2][body] = np.clip((material_value * .91 + 3)[body], 0, 255)

    # Dark openings inside the bore and keyseats.
    opening = (rad < bore_radius) | seat_a | seat_b
    buf[opening, :3] = np.clip(buf[opening, :3] * .22 + 18, 0, 255)

    # A genuinely transparent notch on the converging wall of the first keyseat
    # so the fitting logic must refuse to treat the missing edge as free space.
    transparent = keyseat_mask(xs, ys, center, 18, 12.0, bore_radius + 40, seat_a_floor)
    transparent &= np.abs(((angle - 18 + 180) % 360 - 180)) >= 6.0
    buf[transparent, 3] = 0

    image = Image.fromarray(buf)
    draw = ImageDraw.Draw(image)
    # An opaque rework cover plate across the outer half of the second keyseat.
    # It presents a bright material edge, so insertion stops at its inner seam.
    cover_start = bore_radius + 22
    cover_polygon = rotated_box(center, 146, cover_start, seat_b_floor + 2, 17)
    draw.polygon(cover_polygon, fill=(176, 168, 148, 255), outline=(96, 88, 76, 255))
    seam_inner = rotated_box(center, 146, cover_start - 1.5, cover_start + 1.5, 17)
    draw.polygon(seam_inner, fill=(70, 64, 56, 255))
    # Machining ring hint stays outside every keyseat so it never contaminates
    # the insertion evidence inside the bore cuts.
    for ring_radius in (outer_radius - 22,):
        draw.ellipse([center[0] - ring_radius, center[1] - ring_radius,
                      center[0] + ring_radius, center[1] + ring_radius], outline=(118, 112, 98), width=1)
    ruler(draw, 560, 815, 260, [(0, "0"), (100, "10"), (200, "20"), (260, "26 mm")])
    return image


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output / "hub.png"
    render_hub().save(path, compress_level=6)
    digest = sha256(path.read_bytes()).hexdigest()
    metadata = {
        "key": "hub",
        "file": "hub.png",
        "title": "H11 · Reworked hub keyseats",
        "tag": "Bore rework",
        "issue": "Two directional keyseats; the second has a covered outer section.",
        "primary_tool": "keyfit",
        "setup": {
            "center": {"x": 430, "y": 425},
            "mate": {"x": 640, "y": 425},
            "inner": 70,
            "outer": 185,
            "radius_mate": 120,
            "phase": 0,
            "box": {"x": 60, "y": 60, "width": 780, "height": 780},
            "start": {"x": 300, "y": 425},
            "end": {"x": 560, "y": 425},
            "scale": {"a": {"x": 560, "y": 815}, "b": {"x": 820, "y": 815}, "distance_mm": 26},
        },
        "tool_options": {
            "bore": {"bore_radius": 110, "bore_search": 65},
            "keyway": {"bore_radius": 110, "bore_search": 65, "depth": 3},
            "keyfit": {"bore_radius": 110, "bore_search": 65, "key_width": 14, "min_depth": 14},
        },
        "sha256": digest,
    }
    (args.output / "hub.index.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(path, digest)


if __name__ == "__main__":
    main()
