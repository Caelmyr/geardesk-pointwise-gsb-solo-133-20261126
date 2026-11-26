from dataclasses import dataclass

import numpy as np
from scipy import ndimage

from .errors import EvidenceError
from .geometry import Box, Point
from .results import rectangle, scalar


EIGHT_NEIGHBORS = np.ones((3, 3), dtype=bool)


@dataclass(frozen=True)
class Region:
    label: int
    box: Box
    center: Point
    area: int
    perimeter: int
    major: float
    minor: float
    heading: float
    mean: float
    peak: float

    @property
    def stretch(self):
        return self.major / max(self.minor, 1.0)

    @property
    def compactness(self):
        if self.perimeter == 0:
            return 0
        return min(1, 4 * np.pi * self.area / self.perimeter ** 2)

    def row(self, identity, scale):
        return {
            "Mark": identity, "Original X": scalar(self.center.x, 2), "Original Y": scalar(self.center.y, 2),
            "Area px²": self.area, "Area mm²": scalar(scale.area(self.area)),
            "Length px": scalar(self.major, 3), "Width px": scalar(self.minor, 3),
            "Heading °": scalar(self.heading, 3), "Compactness": scalar(self.compactness, 3),
            "Mean response": scalar(self.mean), "Peak response": scalar(self.peak),
        }


def moments(xs, ys):
    centers = np.column_stack((xs - np.mean(xs), ys - np.mean(ys)))
    variance = centers.T @ centers / len(xs)
    deltas, unit = np.linalg.eigh(variance)
    angle = np.degrees(np.arctan2(unit[1, -1], unit[0, -1])) % 180
    extent = np.ptp(centers @ unit, axis=0) + 1
    return float(extent[1]), float(extent[0]), float(angle)


def identify_regions(mask, strengths, bounds, minimum, limit=200, connectivity=8):
    if mask.shape != strengths.shape:
        raise ValueError("Region support and strength must describe the same pixels.")
    if mask.size > 2_200_000:
        raise EvidenceError("Narrow the inspection area to no more than 2.2 million original pixels.")
    structure = EIGHT_NEIGHBORS if connectivity == 8 else ndimage.generate_binary_structure(2, 1)
    labels, count = ndimage.label(mask, structure=structure)
    if count > 120000:
        raise EvidenceError("This crop has too many fragments. Increase the minimum size or response threshold.")
    counts = np.bincount(labels.ravel(), minlength=count + 1)
    interest = np.flatnonzero(counts >= minimum)
    interest = interest[interest != 0]
    chosen = interest[np.argsort(-counts[interest], kind="stable")][:limit]
    boxes = ndimage.find_objects(labels)
    output = []
    for item in chosen:
        ys, xs = boxes[item - 1]
        crop = labels[ys, xs] == item
        local_y, local_x = np.where(crop)
        good = strengths[ys, xs][crop]
        height, width = crop.shape
        edge = crop & ~ndimage.binary_erosion(crop, structure=ndimage.generate_binary_structure(2, 1))
        major, minor, axis = moments(local_x, local_y)
        box = Box(int(bounds.x + xs.start), int(bounds.y + ys.start), int(width), int(height))
        center = Point(float(box.x + np.mean(local_x)), float(box.y + np.mean(local_y)))
        output.append(Region(int(item), box, center, int(counts[item]), int(np.count_nonzero(edge)), major, minor,
                             axis, float(np.mean(good)), float(np.max(good))))
    return labels, output, len(interest)


def annotated_regions(result, regions, setup, prefix, tone, count=30):
    for index, region in enumerate(regions[:count], start=1):
        name = f"{prefix}{index:02d}"
        result.overlays.append(rectangle(region.box, name, tone))
        result.rows.append(region.row(name, setup.scale))


def visible_colors(picture, box):
    if box.area > 2_200_000:
        raise EvidenceError("Narrow the color region to 2.2 million pixels or fewer.")
    channels = picture.rgba[box.slices][..., :3].astype(np.float32) / 255.0
    valid = picture.valid[box.slices]
    if np.count_nonzero(valid) < 12:
        raise EvidenceError("This inspection crop has fewer than twelve opaque source pixels.")
    return channels, valid


def relative_color(channels):
    red, green, blue = np.moveaxis(channels, -1, 0)
    value = np.max(channels, axis=-1)
    low = np.min(channels, axis=-1)
    variation = value - low
    saturation = np.divide(variation, value, out=np.zeros_like(value), where=value > 1e-7)
    return red, green, blue, value, saturation
