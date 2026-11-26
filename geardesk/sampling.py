from dataclasses import dataclass
from math import atan2, cos, degrees, radians, sin

import numpy as np
from scipy import ndimage, signal

from .errors import EvidenceError
from .geometry import Point
from .results import line, scalar


def angle_distance(first, second):
    return (np.asarray(first) - np.asarray(second) + 180) % 360 - 180


def polar_point(center, theta, radius):
    alpha = radians(theta)
    return Point(center.x + radius * cos(alpha), center.y + radius * sin(alpha))


def angle_of(center, point):
    return degrees(atan2(point.y - center.y, point.x - center.x)) % 360


def arc(center, start, stop, radius, label="", tone="mint"):
    angles = np.linspace(start, stop, max(2, int(abs(stop - start) / 4) + 2))
    points = [polar_point(center, float(angle), radius) for angle in angles]
    return line([(point.x, point.y) for point in points], label, tone)


def robust_sigma(values):
    sample = np.asarray(values, dtype=float)
    sample = sample[np.isfinite(sample)]
    if not len(sample):
        return 0.0
    median = np.median(sample)
    return float(1.4826 * np.median(np.abs(sample - median)))


def digest(values, unit_scale=1):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)] * unit_scale
    if not len(values):
        return {"min": None, "median": None, "max": None, "p95": None, "rms": None}
    return {
        "min": scalar(np.min(values)),
        "median": scalar(np.median(values)),
        "max": scalar(np.max(values)),
        "p95": scalar(np.percentile(values, 95)),
        "rms": scalar(np.sqrt(np.mean(values ** 2))),
    }


def sample_in_box(picture, box, x, y):
    samples, valid = picture.sample_linear(x, y)
    return samples, valid & (x >= box.x) & (x <= box.right - 1) & (y >= box.y) & (y <= box.bottom - 1)


def usable_region(image, bounds, margin):
    if margin <= 0:
        return image.valid[bounds.slices]
    region = image.valid[bounds.slices]
    if region.all():
        available = region.copy()
        available[:margin] = False
        available[-margin:] = False
        available[:, :margin] = False
        available[:, -margin:] = False
        return available
    return ndimage.binary_erosion(region, iterations=margin, border_value=0)


def straight_samples(picture, box, start, end, half_width=0, steps=None):
    distance = start.distance(end)
    if distance < 1:
        raise EvidenceError("Provide two distinct positions for a line sample.")
    steps = steps or min(4096, int(distance) + 1)
    along = np.linspace(0, distance, steps)
    direction_x = (end.x - start.x) / distance
    direction_y = (end.y - start.y) / distance
    offsets = np.arange(-half_width, half_width + 1, dtype=float)
    x = start.x + direction_x * along[None, :] - direction_y * offsets[:, None]
    y = start.y + direction_y * along[None, :] + direction_x * offsets[:, None]
    values, valid = sample_in_box(picture, box, x, y)
    return along, x, y, values, valid


def supported_mean(values, support, axis=0):
    count = np.count_nonzero(support, axis=axis)
    total = np.sum(np.where(support, values, 0), axis=axis)
    mean = np.full(count.shape, np.nan, dtype=float)
    np.divide(total, count, out=mean, where=count > 0)
    return mean, count


@dataclass(frozen=True)
class Ring:
    center: Point
    angles: np.ndarray
    radii: np.ndarray
    x: np.ndarray
    y: np.ndarray
    gray: np.ndarray
    valid: np.ndarray

    @property
    def step(self):
        return 360 / len(self.angles)

    @property
    def radial_step(self):
        return self.radii[1] - self.radii[0]

    def edges(self, polarity, strength):
        difference = np.diff(self.gray, axis=1)
        direction = -1 if polarity == "bright" else 1
        confidence = direction * difference
        enough = self.valid[:, 1:] & self.valid[:, :-1]
        available = np.where(enough, confidence, -np.inf)
        # Choose the strongest supported transition along each radial ray.
        ray = np.arange(len(self.angles))
        peak = np.argmax(available, axis=1)
        score = available[ray, peak]
        trusted = np.isfinite(score) & (score >= strength)
        inside = np.clip(peak, 1, len(self.radii) - 3)
        before = available[ray, inside - 1]
        origin = available[ray, inside]
        after = available[ray, inside + 1]
        regular = trusted & (inside == peak) & np.isfinite(before) & np.isfinite(after) & np.isfinite(origin)
        correction = np.zeros(len(peak))
        good = np.flatnonzero(regular)
        if len(good):
            denominator = before[good] + after[good] - 2 * origin[good]
            delta = np.divide(
                (before[good] - after[good]) * .5, denominator,
                out=np.zeros(len(good)), where=denominator < -1e-8,
            )
            correction[good] = np.clip(delta, -.5, .5)
        distance = self.radii[peak] + (.5 + correction) * self.radial_step
        return np.where(trusted, distance, np.nan), np.where(trusted, score, np.nan)

    def values_at(self, radius, band):
        near = np.abs(self.radii - radius) <= band
        if not near.any():
            near[np.argmin(np.abs(self.radii - radius))] = True
        return supported_mean(self.gray[:, near], self.valid[:, near], axis=1)


def radial_ring(picture, box, center, start, end, divisions=360, phase=0):
    amount = max(4, min(int(np.ceil((end - start) * 1.25)) + 1, 720))
    if end <= start:
        raise EvidenceError("The outer search radius must exceed the inner radius.")
    if divisions * amount > 760_000:
        raise EvidenceError("Narrow the radial search range or use fewer angular samples.")
    angles = phase + np.arange(divisions, dtype=float) * (360 / divisions)
    radii = np.linspace(start, end, amount)
    theta = np.radians(angles)[:, None]
    xs = center.x + np.cos(theta) * radii[None, :]
    ys = center.y + np.sin(theta) * radii[None, :]
    values, valid = sample_in_box(picture, box, xs, ys)
    return Ring(center, angles % 360, radii, xs, ys, values, valid)


def sampled_outline(picture, setup, options, center=None, inner=None, outer=None):
    divisions = options.integer("samples", 720, 72, 1080)
    polarity = options.choice("polarity", "bright", ("bright", "dark"))
    sensitivity = options.number("min_edge", .105, .02, .75)
    ring = radial_ring(
        picture, setup.box, center or setup.center, inner or setup.inner,
        outer or setup.outer, divisions, setup.phase,
    )
    distance, strength = ring.edges(polarity, sensitivity)
    return ring, distance, strength


def smooth_supported(values, sigma, circular=False):
    source = np.asarray(values, dtype=float)
    valid = np.isfinite(source)
    if sigma <= 0:
        return source.copy()
    mode = "wrap" if circular else "nearest"
    den = ndimage.gaussian_filter1d(valid.astype(float), sigma, mode=mode)
    num = ndimage.gaussian_filter1d(np.where(valid, source, 0), sigma, mode=mode)
    output = np.divide(num, den, out=np.full_like(num, np.nan), where=den > .4)
    output[~valid] = np.nan
    return output


def profile_peaks(values, separation, prominence, circular=False):
    samples = np.asarray(values, dtype=float)
    support = np.isfinite(samples)
    if not support.any():
        return np.asarray([], dtype=int)
    lower = np.min(samples[support]) - max(prominence, 1)
    prepared = np.where(support, samples, lower)
    distance = max(1, int(separation))
    if not circular:
        found, _ = signal.find_peaks(prepared, distance=distance, prominence=prominence)
        return found[support[found]]
    pad = min(len(samples), max(distance * 3, 8))
    joined = np.concatenate((prepared[-pad:], prepared, prepared[:pad]))
    found, _ = signal.find_peaks(joined, distance=distance, prominence=prominence)
    cropped = found[(found >= pad) & (found < pad + len(samples))] - pad
    return cropped[support[cropped]]


def formatted_series(x, y):
    return [[scalar(a, 4), scalar(b)] for a, b in zip(x, y)]


def outline_chunks(center, angles, radii, tone="mint"):
    emitted = []
    current = []
    for heading, radius in zip(angles, radii):
        if np.isfinite(radius):
            point = polar_point(center, float(heading), float(radius))
            current.append((point.x, point.y))
        elif current:
            if len(current) >= 2:
                emitted.append(line(current, tone=tone))
            current = []
    if len(current) >= 2:
        emitted.append(line(current, tone=tone))
    return emitted
