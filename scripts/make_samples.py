import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

W, H = 1120, 630


def pt(x, y):
    return {"x": x, "y": y}


def box(x, y, width, height):
    return {"x": x, "y": y, "width": width, "height": height}


def backdrop(seed, shade, size=(W, H)):
    width, height = size
    ys, xs = np.indices((height, width))
    rng = np.random.default_rng(seed)
    light = 10 * np.exp(-(((xs - width * .36) / (width * .63)) ** 2 + ((ys - height * .28) / (height * .83)) ** 2))
    texture = light + rng.normal(0, 1.35, (height, width)) + np.sin(xs / 6.8 + ys / 33) * .9
    base = np.empty((height, width, 4), dtype=np.uint8)
    base[:, :, :3] = np.clip(np.asarray(shade)[None, None, :] + texture[:, :, None], 0, 255)
    base[:, :, 3] = 255
    return base, xs, ys, rng


def gear(buffer, xs, ys, rng, center, radius, root, count, phase, *, damage=False):
    mx, my = center
    radial_x, radial_y = xs - mx, ys - my
    rad = np.hypot(radial_x, radial_y)
    angle = (np.degrees(np.arctan2(radial_y, radial_x)) - phase) % 360
    cycle = ((angle * count / 360 + .5) % 1) - .5
    tooth = np.clip((.38 - np.abs(cycle)) / .17, 0, 1)
    extent = root + (radius - root) * tooth
    extent += 1.85 * np.cos(np.radians(angle - 14)) + 1.2 * np.sin(np.radians(angle * 2 + 59))
    if damage:
        missing = (angle > 42) & (angle < 48) & (rad > root + 8)
        extent = np.where(missing, extent - 10.5, extent)
        extent += np.where((angle > 126) & (angle <= 129.5), 7, 0)
    shade = (rad > root - 12) * 17 + 10 * np.sin(rad * .77) + 10 * np.cos(np.radians(angle + 31))
    shade += np.where(rad > extent - 5, 26, 0) + rng.normal(0, 2.0, rad.shape)
    shade += np.where(rad < radius * .57, 12, 0)
    material = np.clip(124. + shade, 42, 238)
    body = rad <= extent
    origin_x, origin_y = mx - radius * .010, my + radius * .016
    central = np.hypot((xs - origin_x), (ys - origin_y) / .87)
    bore = central <= radius * .266
    key = (xs >= origin_x + radius * .233) & (xs <= origin_x + radius * .35) & (abs(ys - origin_y) <= radius * .047)
    body &= ~(bore | key)
    buffer[:, :, 0][body] = np.clip(material[body] * 1.03 + 7, 0, 255)
    buffer[:, :, 1][body] = np.clip(material[body] * 1.01 + 2, 0, 255)
    buffer[:, :, 2][body] = np.clip(material[body] * .92 + 2, 0, 255)
    oil = body & (rad > root - 99) & (rad < root - 40) & (angle > 163) & (angle < 252)
    tint = np.clip(np.cos((angle - 210) / 28) * 33 + np.sin(rad / 12) * 20, 0, 55)
    buffer[:, :, 0][oil] = np.clip(buffer[:, :, 0][oil] + tint[oil] * .5, 0, 255)
    buffer[:, :, 1][oil] = np.clip(buffer[:, :, 1][oil] + tint[oil], 0, 255)
    buffer[:, :, 2][oil] = np.clip(buffer[:, :, 2][oil] - tint[oil] * .85, 0, 255)
    if damage:
        for px, py, size in [(363, 133, 4), (450, 210, 5), (300, 381, 3), (475, 390, 6), (160, 292, 4)]:
            spot = ((xs - px) ** 2 + (ys - py) ** 2 < size ** 2) & body
            buffer[spot, :3] = [57, 55, 51]


def ruler(draw, x, y, pixels, labels):
    draw.rounded_rectangle([x - 14, y - 12, x + pixels + 18, y + 35], 6, fill=(180, 184, 177))
    draw.line([(x, y), (x + pixels, y)], fill=(34, 44, 44), width=2)
    for mark in range(0, pixels + 1, 10):
        height = 19 if mark % 50 == 0 else 12 if mark % 20 == 0 else 6
        draw.line([(x + mark, y), (x + mark, y + height)], fill=(29, 40, 42), width=1)
    for dx, label in labels:
        draw.text((x + dx - 6, y + 20), label, fill=(19, 24, 24))


def gear_pair(repeat=False):
    buf, x, y, rng = backdrop(12, (40, 45, 48))
    dx, dy = (4, -3) if repeat else (0, 0)
    gear(buf, x, y, rng, (358 + dx, 305 + dy), 226, 194, 24, 11 + (4.2 if repeat else 0), damage=True)
    gear(buf, x, y, rng, (777 + dx, 310 + dy), 166, 144, 18, 2.2 - (5.6 if repeat else 0))
    pil = Image.fromarray(buf)
    draw = ImageDraw.Draw(pil)
    draw.line([(167 + dx, 285 + dy), (177 + dx, 302 + dy), (187 + dx, 312 + dy), (184 + dx, 325 + dy)], fill="#38312b", width=3)
    draw.line([(352 + dx, 92 + dy), (358 + dx, 96 + dy), (370 + dx, 116 + dy)], fill="#513e32", width=3)
    draw.line([(295 + dx, 198 + dy), (383 + dx, 239 + dy)], fill="#6c6255", width=4)
    for index, tone in enumerate(("#ab6a44", "#a76139", "#ca8b55", "#a9683f")):
        xx = 469 + index * 13 + dx
        draw.ellipse((xx, 331 + dy + index * 5, xx + 24, 353 + dy + index * 4), fill=tone)
    ruler(draw, 604, 563, 340, [(0, "0"), (100, "10"), (200, "20"), (300, "30 mm")])
    return pil


def spare_18(path=None):
    """Exact-ratio 18T replacement spare, photographed alone at 8 px/mm."""
    width, height = 1000, 640
    buf, xs, ys, rng = backdrop(71, (41, 46, 49), size=(width, height))
    gear(buf, xs, ys, rng, (360, 300), 133, 113, 18, 7.0)
    pil = Image.fromarray(buf)
    ruler(ImageDraw.Draw(pil), 556, 560, 240, [(0, "0"), (80, "10"), (160, "20"), (240, "30 mm")])
    return pil


def spare_17(obscured=False):
    """17T replacement spare at 12 px/mm; the evidence variant hides a mesh-facing arc."""
    width, height = 1000, 640
    buf, xs, ys, rng = backdrop(11, (44, 48, 50), size=(width, height))
    cx, cy = 402, 298
    gear(buf, xs, ys, rng, (cx, cy), 190, 170, 17, 19.0)
    if obscured:
        dx, dy = xs - cx, ys - cy
        radial = np.hypot(dx, dy)
        angle = (np.degrees(np.arctan2(dy, dx)) - 19.0) % 360
        cover = (angle > 168) & (angle < 186) & (radial > 96) & (radial < 232)
        patch_rng = np.random.default_rng(101)
        patch = np.empty_like(buf)
        patch[:, :, :3] = np.clip(
            np.asarray((48, 52, 53))[None, None, :] + patch_rng.normal(0, 3.0, (height, width, 1)), 0, 255)
        patch[:, :, 3] = 255
        buf[cover] = patch[cover]
    pil = Image.fromarray(buf)
    ruler(ImageDraw.Draw(pil), 560, 575, 360, [(0, "0"), (120, "10"), (240, "20"), (360, "30 mm")])
    return pil


def spare_setup(center, inner, outer, region, ruler_pos, span):
    left, top = ruler_pos
    return {
        "center": pt(*center), "mate": pt(center[0] + 340, center[1]),
        "inner": inner, "outer": outer, "radius_mate": outer - 20,
        "phase": 0, "box": box(*region), "start": pt(region[0] + 40, center[1]),
        "end": pt(region[0] + region[2] - 260, center[1]),
        "scale": {"a": pt(left, top), "b": pt(left + span, top), "distance_mm": 30},
    }


def contact_strip():
    buf, x, y, rng = backdrop(53, (49, 53, 55))
    active = (x >= 142) & (x < 970) & (y >= 165) & (y < 457)
    striation = np.sin(x / 4.7) * 5 + np.cos(y / 17) * 6 + rng.normal(0, 1.5, x.shape)
    buf[active, :3] = np.stack([157 + striation[active], 153 + striation[active], 143 + striation[active]], axis=1)
    p = Image.fromarray(buf)
    d = ImageDraw.Draw(p)
    d.rounded_rectangle((142, 165, 969, 456), 8, outline="#c4b8a0", width=3)
    outline = [(151, 357), (201, 308), (262, 303), (343, 269), (379, 220), (478, 202), (571, 216), (611, 274),
               (723, 273), (803, 306), (837, 344), (773, 375), (652, 366), (581, 303), (494, 274), (433, 324), (355, 335), (274, 382)]
    d.polygon(outline, fill="#416a9a")
    d.polygon([(828, 393), (930, 375), (960, 397), (943, 426), (873, 419)], fill="#335b96")
    d.polygon([(470, 232), (518, 243), (546, 264), (489, 268)], fill="#7994ad")
    d.rectangle((635, 166, 655, 455), fill=(81, 81, 78, 0))
    d.line([(313, 181), (337, 228)], fill="#66504a", width=4)
    ruler(d, 276, 505, 400, [(0, "0"), (100, "10"), (300, "30 mm")])
    return p


def housing():
    buf, x, y, rng = backdrop(35, (55, 60, 62))
    rad = np.hypot(x - 536, y - 302)
    base = (rad <= 251) & (rad >= 12)
    value = 135 + 13 * np.cos(rad / 11.9) + 5 * np.sin(rad / 2.1) + rng.normal(0, 1.5, x.shape)
    buf[base, :3] = np.stack([value[base] + 10, value[base] + 4, value[base] - 5], axis=1)
    p = Image.fromarray(buf)
    d = ImageDraw.Draw(p)
    for gap in range(8):
        angle = np.radians(gap * 45 + 8 + (3 if gap == 4 else 0))
        r = 175 if gap != 4 else 182
        xx, yy = round(536 + r * np.cos(angle)), round(302 + r * np.sin(angle))
        radius = 12 if gap % 2 else 17
        d.ellipse((xx - radius - 4, yy - radius - 4, xx + radius + 4, yy + radius + 4), outline="#d1c7b4", width=3)
        d.ellipse((xx - radius, yy - radius, xx + radius, yy + radius), fill="#313836")
    d.ellipse((508, 275, 564, 329), fill="#242929", outline="#bcb2a3", width=3)
    ruler(d, 707, 552, 300, [(0, "0"), (100, "10"), (200, "20"), (300, "30 mm")])
    return p


def chain():
    buf, x, y, rng = backdrop(32, (68, 72, 76))
    middle = 313. + 4 * np.sin((x - 100) / 180) + .014 * (x - 300)
    surface = (np.abs(y - middle) < 56) & (x >= 95) & (x < 1035)
    gray = 136 + 9 * np.sin(y / 16) + rng.normal(0, 2.2, x.shape)
    buf[surface, :3] = np.stack([gray[surface] + 5, gray[surface] + 1, gray[surface] - 7], axis=1)
    p = Image.fromarray(buf)
    d = ImageDraw.Draw(p)
    loc = [120, 198, 276, 353, 431, 511, 589, 668, 752, 830, 907, 985]
    for i, xx in enumerate(loc):
        yy = int(middle[0, xx]) + (8 if i == 8 else 0)
        if i == 5:
            d.rectangle((xx - 18, yy - 18, xx + 18, yy + 18), fill=(80, 85, 88, 0))
            continue
        r = 13 + (2 if i == 4 else 0)
        d.ellipse((xx - r - 8, yy - r - 8, xx + r + 8, yy + r + 8), fill="#9f947d", outline="#ccc5aa", width=2)
        d.ellipse((xx - r, yy - r, xx + r, yy + r), fill="#32323c")
    ruler(d, 212, 437, 450, [(0, "0"), (150, "15"), (300, "30"), (450, "45 mm")])
    return p


def belt():
    buf, x, y, rng = backdrop(84, (42, 47, 49))
    phase = ((x - 87) % 29 - 14.5) / 14.5
    top = 287. + np.clip((.77 - abs(phase)) * 2, 0, 1) * 9
    top += np.where((x > 447) & (x < 472), -5, 0)
    bottom = 337 + 3.5 * np.exp(-((x - 606) / 82) ** 2) + 1.4 * np.sin(x / 55)
    shaped = (y >= top) & (y <= bottom) & (x > 70) & (x < 1020)
    tone = 135 + (y - 290) * .42 + 5 * np.sin(y / 4) + rng.normal(0, 2, x.shape)
    buf[shaped, :3] = np.stack([tone[shaped], tone[shaped] * .95, tone[shaped] * .86], axis=1)
    p = Image.fromarray(buf)
    ruler(ImageDraw.Draw(p), 292, 407, 400, [(0, "0"), (100, "10"), (200, "20"), (400, "40 mm")])
    return p


def fixture():
    buf, x, y, rng = backdrop(112, (55, 58, 61))
    active = (x > 70) & (x < 1030) & (y > 163) & (y < 451)
    tone = 146 + 11 * np.sin(x / 18) + 5 * np.sin(y / 4)
    tone += 9 * np.sin(x * .19 + y * .12) * np.sin(y * .29 - x * .12) + 5 * np.cos((x + y) * .35)
    buf[active, :3] = np.stack([tone[active] + 7, tone[active], tone[active] - 5], axis=1)
    central = abs(y - 275 - (x - 420) * .006) < 12 + 5 * np.exp(-((x - 700) / 58) ** 2)
    buf[central & active, :3] = [55, 51, 48]
    p = Image.fromarray(buf)
    d = ImageDraw.Draw(p)
    d.polygon([(93, 406), (247, 409), (647, 423), (792, 410), (1004, 411), (1004, 436), (93, 436)], fill="#dfd5b9")
    ruler(d, 290, 505, 380, [(0, "0"), (100, "10"), (200, "20"), (300, "30 mm")])
    return p


def fixture_repeat():
    original = fixture()
    repeat = Image.new("RGBA", original.size, (57, 60, 63, 255))
    repeat.paste(original, (3, -2))
    local = original.crop((660, 277, 890, 374))
    repeat.paste(local, (667, 278))
    return repeat


def setup(center, mate, inner, outer, region, endpoints, ruler_pos, length):
    left, top, span = ruler_pos
    return {
        "center": pt(*center), "mate": pt(*mate), "inner": inner, "outer": outer, "radius_mate": 166,
        "phase": 0, "box": box(*region), "start": pt(*endpoints[0]), "end": pt(*endpoints[1]),
        "scale": {"a": pt(left, top), "b": pt(left + span, top), "distance_mm": length},
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    root = parser.parse_args().output
    root.mkdir(parents=True, exist_ok=True)
    primary = setup((358, 305), (777, 310), 174, 242, (45, 41, 1000, 507), ((127, 304), (577, 319)), (604, 563, 300), 30)
    dupe = setup((362, 302), (358, 305), 174, 242, (45, 41, 1000, 507), ((131, 301), (581, 316)), (604, 563, 300), 30)
    pair_options = {key: {"bore_radius": 58, "bore_search": 24} for key in ("bore", "keyway", "square", "flatspan")}
    pair_options.update({"pitch": {"tooth_count": 24}, "rim": {"min_edge": .08}, "mark": {"mark_angle": 12}})
    entries = [
        ("pair", "G12 · Rebuilt gear pair", "Bench A", "Inspect the 24-tooth driver and 18-tooth mating wheel.", "pitch", gear_pair(), primary, pair_options),
        ("repeat", "G13 · Second stop", "Bench A", "Repeat of G12 with a rotational shift and a translated shaft.", "outline", gear_pair(True), dupe,
         {"repeat": {"ref_scale": 1}, "rotation": {"motion_ring": 201, "motion_range": 9}, "shift": {"search_pixels": 7}, "skid": {"search_pixels": 7}}),
        ("sparea", "G12-S1 · 18T replacement spare", "Spare",
         "Separately photographed 18-tooth spare with its own ruler and axis. Exact ratio match to the G12 mate.", "outline", spare_18(),
         spare_setup((360, 300), 96, 152, (60, 45, 880, 560), (556, 560), 240), {}),
        ("spareb", "G12-S2 · 17T replacement spare", "Spare",
         "Separately photographed 17-tooth spare with its own ruler and axis. Slightly farther ratio, larger cycle clearance.", "outline", spare_17(),
         spare_setup((402, 298), 140, 216, (50, 40, 910, 575), (560, 575), 360), {}),
        ("sparec", "G12-S3 · rim-obscured spare (evidence exercise)", "Spare",
         "17-tooth spare whose mesh-facing rim is hidden. Gear pair fit marks missing evidence and cannot certify the full cycle.", "outline", spare_17(True),
         spare_setup((402, 298), 140, 216, (50, 40, 910, 575), (560, 575), 360), {}),
        ("contact", "C07 · Blue compound strip", "Drive face", "Asymmetric toe and heel patches, plus a transparent strip.", "contact", contact_strip(),
         setup((553, 310), (801, 308), 100, 240, (149, 171, 813, 279), ((172, 313), (928, 313)), (276, 505, 300), 30), {}),
        ("housing", "H05 · Dowel housing", "Fixture", "Eight machining holes and a bearing seat.", "bolt", housing(),
         setup((536, 302), (725, 350), 146, 209, (306, 78, 466, 459), ((396, 302), (677, 302)), (707, 552, 300), 30),
         {"bolt": {"hole_count": 8}, "bearing": {"shaft_diameter": 53}}),
        ("chain", "R04 · Chain with hidden roller", "Drive run", "Marginal extension and one unavailable roller.", "chain", chain(),
         setup((510, 315), (840, 315), 150, 240, (99, 267, 915, 99), ((120, 311), (985, 321)), (212, 437, 300), 30), {"chain": {"link_px": 78}}),
        ("belt", "T09 · Timing belt edge", "Drive run", "A worn tooth and a raised backing section.", "belt", belt(),
         setup((490, 315), (841, 315), 133, 220, (73, 258, 948, 110), ((91, 306), (997, 306)), (292, 407, 300), 30),
         {"belt": {"belt_pitch": 29, "tooth_side": "inward", "half_band": 26}, "beltwear": {"belt_pitch": 29, "tooth_side": "inward", "half_band": 26},
          "backing": {"half_band": 41}, "face": {"half_band": 45, "maximum_width": 49}, "deflection": {"half_band": 36}}),
        ("fixture", "F02 · Grooved fixture", "Fixture", "A deepening seating groove and offset lip.", "groove", fixture(),
         setup((515, 280), (832, 411), 126, 232, (79, 172, 942, 271), ((103, 275), (996, 278)), (290, 505, 300), 30), {}),
        ("fixtureload", "F03 · Fixture under load", "Fixture", "Repeat with a small global shift and a locally moved seating pad.", "skid", fixture_repeat(),
         setup((518, 278), (515, 280), 126, 232, (104, 190, 897, 192), ((106, 273), (999, 276)), (293, 503, 300), 30),
         {tool: {"search_pixels": 7, "minimum_gap": .012, "correlation": .74, "grid_columns": 7, "grid_rows": 4, "patch_side": 13}
          for tool in ("shift", "skid")}),
    ]
    index = []
    keys = {}
    for key, title, tag, issue, tool, image, project, custom in entries:
        name = f"{key}.png"
        path = root / name
        image.save(path, compress_level=6)
        keys[key] = sha256(path.read_bytes()).hexdigest()
        index.append({"key": key, "file": name, "title": title, "tag": tag, "issue": issue, "primary_tool": tool, "setup": project, "tool_options": custom})
    for tool in ("rotation", "repeat"):
        index[1]["tool_options"][tool]["reference"] = keys["pair"]
    for tool in ("shift", "skid"):
        index[-1]["tool_options"][tool]["reference"] = keys["fixture"]
    (root / "index.json").write_text(json.dumps(index, indent=2, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
