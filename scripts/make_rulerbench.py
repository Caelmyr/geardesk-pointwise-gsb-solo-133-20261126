"""Generate R B-17: a tilted perspective ruler with covered ticks and scratches.

This sample exercises the Optical caliper division numbering and the local vs
full-ruler scale comparison. It is deterministic and only writes one PNG.
"""
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

W, H = 1120, 630
ZERO = (196.0, 522.0)
ANGLE = 7.0
P0 = 9.6
ACCEL = 0.016
K_MAX = 40
COVERED_GROUPS = ((12, 13), (26,))
SCRATCH_NEAR = (20, 31)
SECTION_A = (430, 300)
SECTION_B = (772, 306)
WORK = (600, 303)


def t_of_k(k):
    return P0 * k + ACCEL * k * k


def geometry():
    th = math.radians(ANGLE)
    return math.cos(th), math.sin(th), -math.sin(th), math.cos(th)


def point(k, q=0.0):
    ux, uy, nx, ny = geometry()
    t = t_of_k(k)
    return (ZERO[0] + ux * t + nx * q, ZERO[1] + uy * t + ny * q)


def render():
    ux, uy, nx, ny = geometry()
    rng = np.random.default_rng(1717)
    ys, xs = np.indices((H, W))
    light = 9 * np.exp(-(((xs - 520) / 620) ** 2 + ((ys - 250) / 320) ** 2))
    shade = 47 + rng.normal(0, 2.0, (H, W)) + light
    buf = np.empty((H, W, 4), dtype=np.uint8)
    buf[..., :3] = np.clip(shade[..., None] + np.array([4, 2, 0]), 0, 255).astype(np.uint8)
    buf[..., 3] = 255
    image = Image.fromarray(buf, "RGBA")
    draw = ImageDraw.Draw(image)

    # Workpiece with a dark groove for Cross-section intensity.
    draw.rounded_rectangle((352, 236, 852, 372), 18,
                           fill=(128, 133, 132, 255), outline=(198, 192, 172, 255), width=3)
    draw.line([(388, 300), (816, 307)], fill=(47, 45, 43, 255), width=10)
    draw.line([(388, 297), (816, 304)], fill=(98, 94, 88, 255), width=2)

    # Ruler plate and baseline.
    draw.polygon([point(-2, -15), point(K_MAX + 2, -15),
                  point(K_MAX + 2, 31), point(-2, 31)], fill=(187, 191, 183, 255))
    draw.line([point(-1), point(K_MAX + 1)], fill=(29, 40, 42, 255), width=2)

    covered = {k for group in COVERED_GROUPS for k in group}
    for k in range(K_MAX + 1):
        length = 20 if k % 5 == 0 else 13 if k % 2 == 0 else 7
        draw.line([point(k, 0), point(k, length)], fill=(25, 36, 38, 255),
                  width=2 if k % 5 == 0 else 1)
        if k % 5 == 0:
            px, py = point(k, 22)
            draw.text((px - 7, py), str(k), fill=(18, 23, 23, 255))

    # Scratches crowded next to true ticks; one is strong enough to detect.
    for index, k in enumerate(SCRATCH_NEAR):
        along = t_of_k(k) + (6.0 if index == 0 else 3.4)
        sx = ZERO[0] + ux * along
        sy = ZERO[1] + uy * along
        size = 9 if index == 0 else 6
        width = 2 if index == 0 else 1
        draw.line([(sx + nx * 2, sy + ny * 2), (sx + nx * size, sy + ny * size)],
                  fill=(31, 28, 26, 255), width=width)
        draw.line([(sx - 3, sy + 3), (sx + 4, sy + 9)], fill=(62, 54, 47, 255), width=1)

    # Oilcloth patches covering only the designated short ticks.
    for group in COVERED_GROUPS:
        mid = (group[0] + group[-1]) / 2
        cx, cy = point(mid, 9)
        patch_w = int(t_of_k(group[-1]) - t_of_k(group[0]) + 13) + 2
        patch = Image.new("RGBA", (patch_w, 28), (0, 0, 0, 0))
        pd = ImageDraw.Draw(patch)
        pd.rounded_rectangle((1, 2, patch_w - 2, 26), 5, fill=(124, 106, 79, 255))
        prng = np.random.default_rng(900 + group[0])
        for _ in range(22):
            x0 = int(prng.integers(3, max(4, patch_w - 5)))
            y0 = int(prng.integers(4, 24))
            pd.line((x0, y0, x0 + int(prng.integers(3, 9)), y0 + int(prng.integers(-2, 3))),
                    fill=(98 + int(prng.integers(-12, 12)), 84, 61, 255), width=1)
        patch = patch.rotate(-ANGLE, expand=True, resample=Image.Resampling.BICUBIC)
        image.alpha_composite(patch, (int(cx - patch.width / 2), int(cy - patch.height / 2)))
    return image


def setup_block():
    a = point(0)
    b = point(30)
    return {
        "center": {"x": 560, "y": 300}, "mate": {"x": 760, "y": 306},
        "inner": 120, "outer": 230, "phase": 0, "radius_mate": 160,
        "box": {"x": 60, "y": 150, "width": 1000, "height": 420},
        "start": {"x": SECTION_A[0], "y": SECTION_A[1]},
        "end": {"x": SECTION_B[0], "y": SECTION_B[1]},
        "scale": {"a": {"x": round(a[0], 2), "y": round(a[1], 2)},
                  "b": {"x": round(b[0], 2), "y": round(b[1], 2)}, "distance_mm": 30},
        "ruler": {"zero": {"x": ZERO[0], "y": ZERO[1]}, "work": {"x": WORK[0], "y": WORK[1]},
                  "adopt": "manual", "calibration": None, "direction": None},
    }


def main():
    root = Path(__file__).resolve().parents[1] / "samples"
    target = root / "rulerbench.png"
    render().save(target, compress_level=6)
    entry = {
        "key": "rulerbench", "file": "rulerbench.png",
        "title": "RB-17 · Tilted ruler under oilcloth",
        "tag": "Capture checks",
        "issue": "Perspective tick spacing, covered short marks and scratches beside true lines.",
        "primary_tool": "caliper", "setup": setup_block(), "tool_options": {},
    }
    print(target)
    print(json.dumps(entry, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
