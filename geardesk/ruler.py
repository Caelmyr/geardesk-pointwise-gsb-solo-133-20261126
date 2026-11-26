"""Engraved ruler detection, whole-division numbering and adoptable scales.

The original manual two-point scale (:class:`~geardesk.setup.Scale`) is left
exactly as it was.  This module adds a second, evidence-driven calibration:

* the user names the zero engraved line and the millimetres per small division;
* candidate tick lines are read along the existing ruler direction;
* visible lines receive whole-division indices, checked forwards and backwards;
* a scratch crowded next to a real tick can never take the same index;
* covered divisions between visible ticks are inferred but flagged, so views can
  draw them as predictions rather than photographed marks;
* two scale proposals are produced - a whole-ruler ratio from the two farthest
  reliable marks, and a local fit from the true marks near the workpiece.

The adopted calibration is a plain JSON-friendly mapping stored in the shared
setup, so other tools (notably Cross-section intensity) can bound millimetre
positions without changing how pixels are sampled.
"""

from dataclasses import dataclass
from math import atan2, cos, degrees, hypot, sin, sqrt

import numpy as np
from scipy import ndimage, signal

from .errors import EvidenceError
from .geometry import Point
from .results import Result, dot, line, scalar

# ---------------------------------------------------------------------------
# Adopted calibration consumed by other tools
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RulerCalibration:
    """Constant local/global ratio plus an optional supported-axis interval."""

    mode: str
    mm_per_pixel: float
    zero: Point
    ux: float
    uy: float
    division_mm: float = 1.0
    t_min: float | None = None
    t_max: float | None = None
    k_min: int | None = None
    k_max: int | None = None

    @classmethod
    def from_raw(cls, raw, mode=None):
        if not isinstance(raw, dict):
            return None
        try:
            c = float(raw["mm_per_pixel"])
            zero = Point.parse(raw.get("zero"), 10_000_000, 10_000_000, "Ruler zero")
            ux = float(raw.get("ux", 1.0))
            uy = float(raw.get("uy", 0.0))
        except (KeyError, TypeError, ValueError):
            return None
        if not np.isfinite(c) or c <= 0 or hypot(ux, uy) < 0.5:
            return None
        norm = hypot(ux, uy)
        t_min = raw.get("t_min")
        t_max = raw.get("t_max")
        return cls(
            mode=mode or raw.get("mode", "global"),
            mm_per_pixel=c,
            zero=zero,
            ux=ux / norm,
            uy=uy / norm,
            division_mm=float(raw.get("division_mm", 1.0)),
            t_min=None if t_min is None else float(t_min),
            t_max=None if t_max is None else float(t_max),
            k_min=raw.get("k_min"),
            k_max=raw.get("k_max"),
        )

    def dump(self):
        return {
            "mode": self.mode,
            "mm_per_pixel": scalar(self.mm_per_pixel, 7),
            "division_mm": self.division_mm,
            "zero": self.zero.dump(),
            "ux": scalar(self.ux, 6),
            "uy": scalar(self.uy, 6),
            "t_min": scalar(self.t_min, 3),
            "t_max": scalar(self.t_max, 3),
            "k_min": self.k_min,
            "k_max": self.k_max,
        }

    @property
    def bounded(self):
        return self.mode == "local" and self.t_min is not None and self.t_max is not None

    def physical(self, pixels):
        if pixels is None:
            return None
        return np.asarray(pixels, dtype=float) * self.mm_per_pixel

    def along_mm(self, along, xs, ys):
        """Millimetre distance from line start; NaN outside local support."""
        distances = np.asarray(along, dtype=float) * self.mm_per_pixel
        if not self.bounded:
            return distances
        xs = np.asarray(xs, dtype=float)
        ys = np.asarray(ys, dtype=float)
        t = (xs - self.zero.x) * self.ux + (ys - self.zero.y) * self.uy
        half_slot = 0.5 * self.division_mm / self.mm_per_pixel
        supported = (t >= self.t_min - half_slot) & (t <= self.t_max + half_slot)
        return np.where(supported, distances, np.nan)

    def coverage(self, xs, ys):
        if not self.bounded:
            return 1.0
        t = (np.asarray(xs, dtype=float) - self.zero.x) * self.ux + \
            (np.asarray(ys, dtype=float) - self.zero.y) * self.uy
        half_slot = 0.5 * self.division_mm / self.mm_per_pixel
        supported = (t >= self.t_min - half_slot) & (t <= self.t_max + half_slot)
        return float(np.count_nonzero(supported)) / max(1, supported.size)


def adopted_calibration(setup):
    """The calibration other tools should use, or None for the manual scale."""
    ruler = getattr(setup, "ruler", None)
    if ruler is None or ruler.adopt not in ("global", "local"):
        return None
    calibration = RulerCalibration.from_raw(ruler.calibration, ruler.adopt)
    if calibration is None or calibration.mode != ruler.adopt:
        return None
    return calibration


# ---------------------------------------------------------------------------
# Detection
# ---------------------------------------------------------------------------


@dataclass
class Candidate:
    along: float
    response: float
    length: float
    x: float
    y: float
    back: float = 0.0


@dataclass
class Mark:
    index: int | None
    along: float
    x: float
    y: float
    response: float = 0.0
    length: float = 0.0
    observed: bool = True
    reliable: bool = False
    status: str = "visible"
    reason: str = ""
    beside: int | None = None

    def payload(self):
        return {
            "index": self.index,
            "along": scalar(self.along, 3),
            "x": scalar(self.x, 3),
            "y": scalar(self.y, 3),
            "response": scalar(self.response, 4),
            "tick_length": scalar(self.length, 2),
            "observed": self.observed,
            "reliable": self.reliable,
            "status": self.status,
            "reason": self.reason,
            "beside": self.beside,
        }


@dataclass
class Detection:
    zero: Point
    ux: float
    uy: float
    division_mm: float
    long_every: int
    pitch: float
    marks: list
    rejected: list
    global_scale: dict | None
    local_scale: dict | None
    verification: dict
    work: Point | None

    @property
    def angle(self):
        return degrees(atan2(self.uy, self.ux))

    def payload(self, adopted="manual"):
        return {
            "ready": True,
            "angle_deg": scalar(self.angle, 2),
            "division_mm": self.division_mm,
            "long_every": self.long_every,
            "nominal_pitch_px": scalar(self.pitch, 3),
            "adopted": adopted,
            "counts": {
                "numbered": sum(1 for m in self.marks if m.index is not None),
                "visible": sum(1 for m in self.marks if m.observed),
                "inferred": sum(1 for m in self.marks if not m.observed),
                "reliable": sum(1 for m in self.marks if m.reliable),
                "rejected": len(self.rejected),
            },
            "marks": [m.payload() for m in self.marks if m.index is not None],
            "rejected": [m.payload() for m in self.rejected],
            "global": self.global_scale,
            "local": self.local_scale,
            "verification": self.verification,
        }


def resolve_axis(setup):
    """Unit axis towards increasing divisions: explicit point, else scale A->B."""
    ruler = getattr(setup, "ruler", None)
    zero = ruler.zero if ruler else None
    if zero is None:
        return None
    target = ruler.direction if ruler and ruler.direction is not None else None
    if target is not None and zero.distance(target) >= 2:
        dx, dy = target.x - zero.x, target.y - zero.y
    elif setup.scale.start.distance(setup.scale.end) >= 2:
        dx, dy = setup.scale.end.x - setup.scale.start.x, setup.scale.end.y - setup.scale.start.y
    else:
        return None
    norm = hypot(dx, dy)
    return dx / norm, dy / norm


def _axis_score(picture, zero, ux, uy, pitch):
    """Total tick-peak prominence for one candidate ruler direction."""
    t_values = np.arange(-560.0, 560.5, 0.5)
    projection, finite_count = _projection(picture, zero, ux, uy, t_values, np.arange(2.0, 10.0, 1.0))
    finite = np.isfinite(projection)
    if finite.sum() < 32:
        return -1.0
    step = float(t_values[1] - t_values[0])
    baseline = ndimage.gaussian_filter1d(
        np.where(finite, projection, np.nanmedian(projection)),
        sigma=max(12.0, pitch * 2.2) / step)
    response = np.where(finite, projection - baseline, 0.0)
    noise = robust_noise(response[finite])
    peaks, props = signal.find_peaks(
        response, distance=max(2, int(0.5 * pitch / step)),
        prominence=max(0.012, 2.6 * noise))
    if not len(peaks):
        return 0.0
    prominence = np.clip(props["prominences"], 0, None)
    return float(prominence.sum() * sqrt(len(peaks)))


def refine_axis(picture, zero, axis, pitch):
    """Search a small cone around the supplied direction for the tick train.

    An already-good supplied direction is retained unless another angle is
    substantially stronger, which keeps far-end alignment stable.
    """
    ux, uy = axis
    base = degrees(atan2(uy, ux))
    initial_score = _axis_score(picture, zero, ux, uy, pitch)
    best_delta, best_score = 0.0, initial_score
    for coarse in np.arange(-12.0, 12.01, 2.0):
        theta = np.radians(base + float(coarse))
        score = _axis_score(picture, zero, cos(theta), sin(theta), pitch)
        if score > best_score + 0.01:
            best_score, best_delta = score, float(coarse)
    for fine in np.arange(best_delta - 2.0, best_delta + 2.01, 0.5):
        theta = np.radians(base + float(fine))
        score = _axis_score(picture, zero, cos(theta), sin(theta), pitch)
        if score > best_score + 0.004:
            best_score, best_delta = score, float(fine)
    if best_delta == 0.0 or best_score < initial_score * 1.10 + 1.0:
        return ux, uy, 0.0
    theta = np.radians(base + best_delta)
    return cos(theta), sin(theta), best_delta


def _projection(picture, zero, ux, uy, t_values, q_values):
    nx, ny = -uy, ux
    tt, qq = np.meshgrid(np.asarray(t_values), np.asarray(q_values), indexing="ij")
    xs = zero.x + ux * tt + nx * qq
    ys = zero.y + uy * tt + ny * qq
    values, valid = picture.sample_linear(xs, ys)
    dark = 1.0 - values
    weight = valid.astype(float)
    count = weight.sum(axis=1)
    projection = np.divide((dark * weight).sum(axis=1), count,
                           out=np.full(len(t_values), np.nan), where=count >= max(2, len(q_values) // 3))
    return projection, count


def robust_noise(values):
    sample = np.asarray(values, dtype=float)
    sample = sample[np.isfinite(sample)]
    if sample.size < 4:
        return 0.02
    centre = np.median(sample)
    return float(1.4826 * np.median(np.abs(sample - centre))) or 0.02


def _autocorr_pitch(projection, t_values):
    step = float(t_values[1] - t_values[0])
    signal_values = np.nan_to_num(projection - np.nanmedian(projection), nan=0.0)
    lo = max(1, int(round(5.0 / step)))
    hi = min(len(signal_values) - 2, int(round(60.0 / step)))
    if hi <= lo + 3:
        return None
    centred = signal_values - signal_values.mean()
    autocorr = np.correlate(centred, centred, "full")[len(centred) - 1:]
    if not autocorr[0]:
        return None
    autocorr /= autocorr[0]
    window = autocorr[lo:hi]
    peaks, props = signal.find_peaks(window, prominence=0.05)
    if len(peaks):
        peaks = peaks + lo
        best = None
        for lag in peaks:
            score = autocorr[lag]
            if score < 0.25:
                continue
            if best is None or lag < best * 1.6 and score >= 0.55 * autocorr[best]:
                best = int(lag)
        if best:
            lag = best
            # Correct octave/echo errors: a strong two- or five-division repeat
            # (medium/long marks) can dominate the autocorrelation. Pick the
            # shortest plausible lag whose correlation remains substantial.
            min_lag_px = 5.0
            for divisor in (5, 2):
                reduced = best / divisor
                if reduced * step < min_lag_px:
                    continue
                lo_i = max(lo, int(round(reduced - 1.5 / step)))
                hi_i = min(hi, int(round(reduced + 1.5 / step)))
                if hi_i > lo_i and autocorr[lo_i:hi_i + 1].max() >= 0.9 * autocorr[best]:
                    lag = int(round(reduced))
                    break
            return float(lag * step)
        best = int(peaks[int(np.argmax(props["prominences"]))] + lo)
        return float(best * step)
    return None


def _estimate_pitch(projection, t_values, prior):
    if prior is not None and np.isfinite(prior) and 3 <= prior <= 400:
        return float(prior)
    return _autocorr_pitch(projection, t_values) or 10.0


def _candidate_length(picture, zero, ux, uy, along, band, pitch=10.0):
    """Return ``(forward, backward)`` normal extents of a tick.

    The plate reference is taken beside the candidate at the same normal
    offset, so the dark bench beyond the ruler edge cannot read as a long tick.
    A ruler end-cap crosses the baseline and therefore shows a backward extent,
    which distinguishes it from a one-sided engraved tick.
    """
    nx, ny = -uy, ux
    forward_reach = max(float(band) * 1.4, 26.0)
    qs = np.arange(-16.0, forward_reach + 1.0, 1.0)
    side = max(3.0, 0.62 * pitch)
    ts = np.array([along - side, along, along + side])
    tt, qq = np.meshgrid(ts, qs, indexing="ij")
    xs = zero.x + ux * tt + nx * qq
    ys = zero.y + uy * tt + ny * qq
    values, valid = picture.sample_linear(xs, ys)
    dark = np.where(valid, 1.0 - values, np.nan)
    if dark.shape != (3, len(qs)):
        return 0.0, 0.0
    centre = dark[1]
    side_ref = np.nanmedian(np.vstack([dark[0], dark[2]]), axis=0)
    if not np.isfinite(side_ref).any():
        return 0.0, 0.0
    side_ref = np.where(np.isfinite(side_ref), side_ref, np.nanmedian(side_ref))
    centre = np.where(np.isfinite(centre), centre, side_ref)
    contrast = ndimage.gaussian_filter1d(centre - side_ref, 1.0)
    above = ndimage.binary_closing(contrast > 0.22, structure=np.ones(3))

    def extent(direction):
        # direction +1 walks q>=0, -1 walks q<=0
        if direction > 0:
            selection = qs >= 0
            ordered = list(zip(qs[selection], above[selection]))
            start_ok = any(hit for q, hit in ordered[1:5])
        else:
            selection = qs <= 0
            ordered = sorted(zip(qs[selection], above[selection]), key=lambda item: -item[0])
            start_ok = any(hit for q, hit in ordered[1:5])
        if not start_ok:
            return 0.0
        last = 0.0
        gap = 0
        for q, hit in ordered[1:]:
            distance_q = abs(q)
            if hit:
                last = distance_q
                gap = 0
            else:
                gap += 1
                if gap >= 3 and distance_q > 5:
                    break
        return max(0.0, last - 1.0)

    return extent(1), extent(-1)


def _find_candidates(picture, zero, axis, reach, pitch, options):
    ux, uy = axis
    step = 0.5
    back = min(reach, max(60.0, hypot(zero.x, zero.y) + 20))
    forward = min(reach, max(60.0, hypot(picture.width - zero.x, picture.height - zero.y) + 20))
    t_values = np.arange(-back, forward + step, step)
    band = float(options.integer("tick_length", 24, 6, 220))
    inner = max(5.0, min(13.0, band * 0.45))
    q_values = np.arange(2.0, inner + 0.5, 1.0)
    projection, _ = _projection(picture, zero, ux, uy, t_values, q_values)
    finite = np.isfinite(projection)
    if finite.sum() < 8:
        raise EvidenceError("The ruler direction strip does not sample opaque original pixels.")
    baseline = ndimage.gaussian_filter1d(
        np.where(finite, projection, np.nanmedian(projection)),
        sigma=max(12.0, pitch * 2.4) / step)
    response = np.where(finite, projection - baseline, 0.0)
    noise = robust_noise(response[finite])
    floor = max(float(options.number("tick_response", 0.04, 0.004, 0.5)), 3.0 * noise)
    distance = max(2, int(round(0.34 * pitch / step)))
    peaks, props = signal.find_peaks(response, distance=distance,
                                     prominence=max(floor * 0.7, 0.01))
    candidates = []
    nx, ny = -uy, ux
    for peak, prominence in zip(peaks, props["prominences"]):
        if response[peak] < floor * 0.6:
            continue
        delta = 0.0
        if 0 < peak < len(response) - 1:
            y0, y1, y2 = response[peak - 1], response[peak], response[peak + 1]
            denom = y0 - 2 * y1 + y2
            if denom < -1e-9:
                delta = float(np.clip(0.5 * (y0 - y2) / denom, -1.0, 1.0))
        along = float(t_values[peak] + delta * step)
        length, backward = _candidate_length(picture, zero, ux, uy, along, band, pitch)
        candidates.append(Candidate(
            along=along, response=float(prominence),
            length=length, back=backward,
            x=zero.x + ux * along, y=zero.y + uy * along))
    return candidates, floor


def _model_values(indices, alongs):
    indices = np.asarray(indices, dtype=float)
    alongs = np.asarray(alongs, dtype=float)
    degree = 2 if indices.size >= 6 else 1 if indices.size >= 2 else 0
    if degree == 0:
        pitch = float(np.median(np.diff(alongs))) if alongs.size >= 2 else 10.0
        return lambda k: pitch * np.asarray(k, dtype=float), [0.0, pitch]
    coeff = np.polyfit(indices, alongs, degree)
    return lambda k: np.polyval(coeff, np.asarray(k, dtype=float)), coeff.tolist()


def _assign_divisions(zero, candidates, pitch, long_every, reach=1500.0, band=24.0):
    """Anchor-safe integer lattice numbering with a reverse check.

    The zero fixes the phase, and division positions are a smooth perspective
    lattice ``t(k) = a + b*k + c*k**2``. A small parameter search maximises
    uniquely matched candidates, so numbering cannot accumulate a one-slot
    phase slip across an occlusion. Close scratches lose to the true tick on
    residual and stay unnumbered.
    """
    along_all = [c.along for c in candidates]
    anchor_j = None
    a0 = 0.0
    for j, cand in enumerate(candidates):
        if abs(cand.along) <= 0.5 * pitch:
            anchor_j, a0 = j, cand.along
            break
    if anchor_j is None:
        anchor_j = len(candidates)
        candidates.append(Candidate(0.0, 0.0, 0.0, zero.x, zero.y))
        along_all.append(0.0)
    along_all = np.array(along_all, dtype=float)

    low_t = min(float(along_all.min()), a0) - pitch
    high_t = max(float(along_all.max()), a0) + pitch
    k_lo = max(-400, int(np.floor(low_t / max(pitch * 0.6, 4.0))) - 1)
    k_hi = min(400, int(np.ceil(high_t / max(pitch * 0.6, 4.0))) + 1)
    ks_grid = np.arange(k_lo, k_hi + 1)

    # The manual known-distance / autocorrelation gives a close nominal pitch;
    # search a restrained neighbourhood and let curvature absorb perspective.
    b_values = pitch * np.linspace(0.86, 1.16, 16)
    c_values = np.linspace(-0.04, 0.04, 17)
    best = None
    for b in b_values:
        for c2 in c_values:
            pred = a0 + b * ks_grid + c2 * ks_grid ** 2
            local_pitch = np.maximum(4.5, b + 2 * c2 * ks_grid)
            dist = np.abs(pred[:, None] - along_all[None, :])
            nearest_j = dist.argmin(axis=1)
            nearest = dist[np.arange(len(ks_grid)), nearest_j]
            gate = 0.42 * local_pitch
            hit = nearest < gate
            unique = len(set(nearest_j[hit].tolist())) if hit.any() else 0
            residual_sum = float(nearest[hit].sum() / max(pitch, 1e-6))
            score = 2.0 * unique - 0.05 * residual_sum - 0.02 * abs(c2) * 100
            if best is None or score > best[0]:
                best = (score, b, c2)
    _, b0, c0 = best

    def unique_pairs(b, c2, gate_fraction=0.40):
        pred = a0 + b * ks_grid + c2 * ks_grid ** 2
        local_pitch = np.maximum(4.5, b + 2 * c2 * ks_grid)
        pairs = []
        for i, k in enumerate(ks_grid):
            gate = gate_fraction * local_pitch[i]
            for j, cand in enumerate(candidates):
                residual = abs(cand.along - pred[i])
                if residual <= gate:
                    pairs.append((residual / gate, int(k), j, residual))
        pairs.sort(key=lambda item: item[0])
        used_k, used_j, chosen = set(), set(), {}
        for cost, k, j, residual in pairs:
            if k in used_k or j in used_j:
                continue
            used_k.add(k)
            used_j.add(j)
            chosen[k] = (j, residual)
        return chosen

    chosen = unique_pairs(b0, c0)

    # Robust refit and one tighter reassignment pass.
    if len(chosen) >= 4:
        fit_k = np.array(sorted(chosen), dtype=float)
        fit_t = np.array([candidates[chosen[int(k)][0]].along for k in fit_k])
        degree = 2 if fit_k.size >= 7 else 1
        coeff = np.polyfit(fit_k, fit_t, degree)
        predicted = np.polyval(coeff, fit_k)
        resid = np.abs(fit_t - predicted)
        keep = resid <= max(2.2, 0.30 * pitch)
        if keep.sum() >= 3:
            coeff = np.polyfit(fit_k[keep], fit_t[keep], degree)

        def model(k):
            return np.polyval(coeff, np.asarray(k, dtype=float))

        refined = {}
        used_j = set()
        order = sorted(chosen, key=lambda k: abs(chosen[k][1]))
        for k in order:
            expected = float(model(k))
            lp = max(4.5, abs(float(model(k + 0.5) - model(k - 0.5))))
            options_j = sorted(
                ((abs(c.along - expected), j) for j, c in enumerate(candidates)
                 if j not in used_j and abs(c.along - expected) <= 0.38 * lp),
            )
            if options_j:
                residual, j = options_j[0]
                refined[k] = (j, residual)
                used_j.add(j)
        chosen = refined
    else:
        coeff = [c0, b0, a0]

    observed_indices = sorted(chosen)
    if 0 not in chosen:
        chosen[0] = (anchor_j, 0.0)
    k_min, k_max = min(chosen), max(chosen)
    indices = list(range(k_min, k_max + 1))

    def model(k):
        return np.polyval(coeff, np.asarray(k, dtype=float))

    final = {}
    used = set()
    for k in indices:
        if k not in chosen:
            continue
        j, residual = chosen[k]
        cand = candidates[j]
        lp = max(4.5, abs(float(model(k + 0.5) - model(k - 0.5)))) if len(coeff) >= 2 else pitch
        normalized = residual / lp
        crossing_edge = cand.back >= 6.0
        overlong_edge = cand.length > max(34.0, band * 1.7)
        tick_like = cand.length >= 3.5
        if k != 0 and not tick_like:
            # A texture/oilcloth peak without an engraved tick extent cannot
            # count as a photographed line; leave the division inferred.
            chosen.pop(k, None)
            continue
        reliable = (normalized <= 0.32 and not crossing_edge and not overlong_edge and tick_like)
        final[k] = (cand, normalized, reliable)
        used.add(j)
    if 0 in chosen and 0 not in final:
        j = chosen[0][0]
        final[0] = (candidates[j], 0.0, True)
        used.add(j)
    elif 0 in final:
        final[0] = (final[0][0], 0.0, True)

    # Independent reverse check from each far end.
    reverse = {"checked": 0, "agreed": 0, "disagreements": []}
    for sign in (1, -1):
        side_keys = [k for k in final if k != 0 and ((k > 0) == (sign > 0))]
        if not side_keys:
            continue
        far = max(side_keys) if sign > 0 else min(side_keys)
        last_t = final[far][0].along
        gap = max(4.5, abs(float(model(far + 0.5) - model(far - 0.5))))
        k = far
        for _ in range(abs(far) + 1):
            prediction = last_t - sign * gap
            k -= sign
            if k == 0 or k < k_min or k > k_max:
                break
            reverse["checked"] += 1
            if k in final:
                other = final[k][0]
                if abs(other.along - prediction) <= 0.75 * gap:
                    reverse["agreed"] += 1
                else:
                    reverse["disagreements"].append(k)
                last_t = other.along
            else:
                last_t = prediction
    reverse["agrees"] = not reverse["disagreements"]

    return final, indices, model, coeff, used, reverse




def detect_ruler(picture, setup, options):
    ruler = setup.ruler
    if ruler is None or ruler.zero is None:
        raise EvidenceError("Point the ruler zero line first.")
    zero = ruler.zero
    axis = resolve_axis(setup)
    if axis is None:
        raise EvidenceError("Give the ruler a direction using the scale points or a direction mark.")
    ux, uy = axis

    def option_aliased(names, default, integer=False, low=None, high=None):
        for name in names:
            if name in options.raw and options.raw[name] not in (None, ""):
                return (options.integer(name, default, low, high) if integer
                        else options.number(name, default, low, high))
        return default

    division_mm = float(option_aliased(
        ("division_mm", "mm_per_division", "small_division_mm", "tick_mm", "division_distance_mm"),
        1.0, low=0.0001, high=10_000))
    long_every = int(option_aliased(
        ("long_every", "major_every", "long_mark_every", "long_tick_every", "every_fifth"),
        5, integer=True, low=1, high=200))
    reach = float(options.integer("ruler_reach", 1500, 60, 8000))
    band = float(option_aliased(
        ("tick_length", "tick_search_length", "mark_length_px"), 24, integer=True, low=6, high=220))
    explicit_prior = None
    for pitch_name in ("pitch_px", "division_px", "nominal_pitch"):
        if options.raw.get(pitch_name) not in (None, ""):
            explicit_prior = options.raw[pitch_name]
            break
    explicit = explicit_prior is not None
    scale_prior = None
    if not explicit and setup.scale.mm_per_pixel and setup.scale.millimeters:
        scale_prior = division_mm / setup.scale.mm_per_pixel

    probe_t = np.arange(-min(reach, 900.0), min(reach, 900.0) + 0.5, 1.0)
    probe_q = np.arange(2.0, 10.0, 1.0)
    probe_projection, _ = _projection(picture, zero, ux, uy, probe_t, probe_q)
    auto_pitch = _autocorr_pitch(probe_projection, probe_t)
    if explicit:
        pitch = float(explicit_prior)
    elif scale_prior:
        # The entered known distance is the nominal anchor; the lattice search
        # and curvature term absorb perspective, so do not let an autocorrelation
        # octave echo override it.
        pitch = scale_prior
    elif auto_pitch:
        pitch = auto_pitch
    else:
        pitch = 10.0

    # Tolerate a rough supplied direction (e.g. a slightly tilted manual scale).
    ux, uy, angle_adjust = refine_axis(picture, zero, (ux, uy), pitch)
    axis = (ux, uy)
    if not explicit and not scale_prior:
        refined_projection, _ = _projection(picture, zero, ux, uy, probe_t, probe_q)
        pitch = _autocorr_pitch(refined_projection, probe_t) or pitch

    candidates, floor = _find_candidates(picture, zero, axis, reach, pitch, options)
    if not candidates:
        raise EvidenceError("No engraved tick lines responded along the ruler direction.")

    final, indices, model, coeff, matched_cols, reverse_check = _assign_divisions(
        zero, candidates, pitch, long_every, reach, band)
    nx, ny = -uy, ux
    marks = []
    for k in indices:
        if k in final:
            cand, normalized_residual, reliable = final[k]
            marks.append(Mark(k, cand.along, cand.x, cand.y, cand.response, cand.length,
                              True, reliable, "visible",
                              "forward/reverse checked" if reliable else "high residual or ruler edge"))
        else:
            t = float(model(k))
            marks.append(Mark(k, t, zero.x + ux * t, zero.y + uy * t,
                              observed=False, reliable=False, status="inferred",
                              reason="covered or missing; position predicted from numbered marks"))

    # Never keep extrapolated slots beyond the outermost trustworthy true mark.
    reliable_indices = [m.index for m in marks if m.reliable]
    if reliable_indices:
        low_index, high_index = min(reliable_indices), max(reliable_indices)
        marks = [m for m in marks if low_index <= m.index <= high_index]
        indices = [k for k in indices if low_index <= k <= high_index]

    # Unmatched candidates are never given a division index.
    rejected = []
    for j, cand in enumerate(candidates):
        if j in matched_cols:
            continue
        beside = None
        nearest = None
        for k in indices:
            if k in final:
                gap = abs(final[k][0].along - cand.along)
                if gap <= 0.7 * pitch and (nearest is None or gap < nearest):
                    nearest = gap
                    beside = k
        reason = "scratch/duplicate crowded beside a true mark" if beside is not None else "unmatched mark or noise"
        rejected.append(Mark(None, cand.along, cand.x, cand.y, cand.response, cand.length,
                             True, False, "rejected", reason, beside))

    reliable_marks = [m for m in marks if m.index is not None and m.reliable]
    global_scale = _global_proposal(zero, ux, uy, division_mm, reliable_marks)
    work = ruler.work
    if work is None:
        work = Point((setup.start.x + setup.end.x) / 2, (setup.start.y + setup.end.y) / 2)
    local_scale = _local_proposal(zero, ux, uy, division_mm, reliable_marks, work, options, global_scale)
    verification = _verification(zero, model, coeff, final, indices, marks, long_every, reverse_check)
    return Detection(zero, ux, uy, division_mm, long_every, pitch, marks, rejected,
                     global_scale, local_scale, verification, ruler.work)


def _proposal_calibration(kind, c, zero, ux, uy, division_mm, low=None, high=None,
                          k_min=None, k_max=None):
    return RulerCalibration(kind, c, zero, ux, uy, division_mm, low, high, k_min, k_max).dump()


def _global_proposal(zero, ux, uy, division_mm, reliable):
    if len(reliable) < 2:
        return None
    first, last = reliable[0], reliable[-1]
    # reliable list is in index order because marks were built in index order
    first = min(reliable, key=lambda m: m.index)
    last = max(reliable, key=lambda m: m.index)
    divisions = last.index - first.index
    pixel_span = hypot(last.x - first.x, last.y - first.y)
    if divisions <= 0 or pixel_span < 1:
        return None
    px_per_division = pixel_span / divisions
    c = division_mm / px_per_division
    return {
        "name": "Full-ruler scale",
        "mm_per_pixel": scalar(c, 7),
        "px_per_division": scalar(px_per_division, 4),
        "first_index": first.index,
        "last_index": last.index,
        "span_divisions": divisions,
        "span_mm": scalar(divisions * division_mm, 3),
        "span_px": scalar(pixel_span, 3),
        "calibration": _proposal_calibration(
            "global", c, zero, ux, uy, division_mm,
            k_min=first.index, k_max=last.index),
    }


def _local_proposal(zero, ux, uy, division_mm, reliable, work, options, global_scale):
    if len(reliable) < 2:
        return None
    t_work = (work.x - zero.x) * ux + (work.y - zero.y) * uy
    window_mm = float(options.number("local_window_mm", 12.0, 1.0, 2000.0))
    c_prior = global_scale["mm_per_pixel"] if global_scale else division_mm / 10.0
    radius = max(2.0, (window_mm / 2.0) / max(c_prior, 1e-6))
    group = [m for m in reliable if abs(m.along - t_work) <= radius]
    if len(group) < 3:
        nearest = sorted(reliable, key=lambda m: abs(m.along - t_work))[:6]
        group = sorted(nearest, key=lambda m: m.index)
    if len(group) < 2:
        return None
    ks = np.array([m.index for m in group], dtype=float)
    ts = np.array([m.along for m in group], dtype=float)
    if np.ptp(ks) < 1:
        return None
    slope, intercept = np.polyfit(ks, ts, 1)
    if slope <= 0.5:
        return None
    c = division_mm / slope
    t_min, t_max = float(ts.min()), float(ts.max())
    k_min, k_max = int(min(ks)), int(max(ks))
    return {
        "name": "Local workpiece scale",
        "mm_per_pixel": scalar(c, 7),
        "px_per_division": scalar(slope, 4),
        "work_x": scalar(work.x, 2),
        "work_y": scalar(work.y, 2),
        "k_min": k_min,
        "k_max": k_max,
        "mark_count": len(group),
        "span_mm": scalar((k_max - k_min) * division_mm, 3),
        "t_min": scalar(t_min, 3),
        "t_max": scalar(t_max, 3),
        "calibration": _proposal_calibration(
            "local", c, zero, ux, uy, division_mm, t_min, t_max, k_min, k_max),
    }


def _verification(zero, model, coeff, final, indices, marks, long_every, reverse_check=None):
    # Reverse check: invert the model at the user zero and measure index drift.
    root_index = 0.0
    try:
        if len(coeff) == 3:
            roots = np.roots([coeff[0], coeff[1], coeff[2] - 0.0])
            real = [float(r.real) for r in roots if abs(r.imag) < 1e-6]
            if real:
                root_index = min(real, key=lambda r: abs(r))
        elif len(coeff) == 2 and abs(coeff[0]) > 1e-9:
            root_index = -coeff[1] / coeff[0]
    except (ValueError, IndexError, np.linalg.LinAlgError):
        root_index = 0.0
    zero_drift_divisions = abs(root_index)
    forward = len(final)
    reverse_check = reverse_check or {"checked": 0, "agreed": 0, "agrees": True}
    reverse_agrees = zero_drift_divisions <= 0.3 and reverse_check.get("agrees", True)
    long_indices = [k for k in indices if k % long_every == 0 and k in final]
    long_strong = sum(1 for k in long_indices if final[k][0].length >= 11)
    inferred = sum(1 for m in marks if not m.observed)
    conflicts = [m.payload() for m in marks if m.observed and not m.reliable][:8]
    checked = reverse_check.get("checked", 0)
    agreed = reverse_check.get("agreed", 0)
    return {
        "forward_numbered": forward,
        "reverse_steps_checked": checked,
        "reverse_steps_agreed": agreed,
        "reverse_zero_drift_divisions": scalar(zero_drift_divisions, 3),
        "reverse_agrees": bool(reverse_agrees),
        "long_marks_seen": len(long_indices),
        "long_marks_consistent": long_strong,
        "inferred_divisions": inferred,
        "conflicts": conflicts,
        "message": (
            f"Forward and reverse numbering agree ({agreed}/{checked} reverse checks); "
            f"zero drift {zero_drift_divisions:.2f} divisions."
            if reverse_agrees else
            f"Numbering needs review: reverse agreement {agreed}/{checked}, "
            f"zero drift {root_index:.2f} divisions."
        ),
    }


# ---------------------------------------------------------------------------
# Result assembly for the Optical caliper tool
# ---------------------------------------------------------------------------


def add_detection_overlays(result, detection):
    ux, uy = detection.ux, detection.uy
    nx, ny = -uy, ux
    long_every = detection.long_every
    for mark in detection.marks:
        if mark.index == 0:
            tone = "violet"
        elif not mark.observed:
            tone = "amber"
        elif mark.reliable:
            tone = "mint"
        else:
            tone = "coral"
        if mark.observed:
            length = max(7.0, mark.length)
        else:
            length = 9.0
        points = [(mark.x, mark.y),
                  (mark.x + nx * length, mark.y + ny * length)]
        label = str(mark.index) if mark.index is not None else ""
        overlay = line(points, label, tone)
        overlay["dense"] = True
        overlay["major"] = mark.index == 0 or (mark.index is not None and mark.index % long_every == 0)
        if not mark.observed:
            overlay["dash"] = [5, 4]
            overlay["predicted"] = True
        result.overlays.append(overlay)
    for rejected in detection.rejected[:24]:
        spot = dot(rejected.x, rejected.y, "scratch", "coral")
        spot["minor_label"] = True
        result.overlays.append(spot)

    def offset_point(t, q):
        return (detection.zero.x + ux * t + nx * q,
                detection.zero.y + uy * t + ny * q)

    if detection.global_scale:
        first = detection.global_scale["first_index"]
        last = detection.global_scale["last_index"]
        t_first = next((m.along for m in detection.marks if m.index == first), 0.0)
        t_last = next((m.along for m in detection.marks if m.index == last), 0.0)
        result.overlays.append(line(
            [offset_point(t_first, -15), offset_point(t_last, -15)],
            "Full ruler", "violet"))
    if detection.local_scale:
        lo = detection.local_scale["t_min"]
        hi = detection.local_scale["t_max"]
        result.overlays.append(line(
            [offset_point(lo, -9), offset_point(hi, -9)], "Local group", "sky"))
        if detection.work is not None:
            result.overlays.append(dot(detection.work.x, detection.work.y, "work", "sky"))


def _axis_point(detection, index):
    for mark in detection.marks:
        if mark.index == index:
            return (mark.x, mark.y)
    return (detection.zero.x, detection.zero.y)


def ruler_caliper_report(picture, setup, options, base_report=None):
    """Extend the manual caliper report with engraved-mark evidence."""
    detection = detect_ruler(picture, setup, options)
    adopted = setup.ruler.adopt if setup.ruler else "manual"
    result = base_report or Result("caliper", "Optical caliper", setup.box)
    result.payload["ruler"] = detection.payload(adopted)

    counts = detection.payload(adopted)["counts"]
    result.metric("Numbered true marks", counts["visible"], "lines")
    result.metric("Reliable marks", counts["reliable"], "lines")
    result.metric("Inferred covered divisions", counts["inferred"], "slots")
    result.metric("Unnumbered scratch candidates", counts["rejected"], "marks")
    if detection.global_scale:
        result.metric("Full-ruler scale", detection.global_scale["mm_per_pixel"], "mm/px")
    if detection.local_scale:
        result.metric("Local scale near work", detection.local_scale["mm_per_pixel"], "mm/px")
    result.metric("Adopted ruler", adopted)

    add_detection_overlays(result, detection)

    for mark in sorted(detection.marks, key=lambda m: m.index):
        spacing = None
        if mark.index is not None and mark.index - 1 >= detection.marks[0].index:
            neighbour = next((m for m in detection.marks if m.index == mark.index - 1), None)
            if neighbour is not None:
                spacing = abs(mark.along - neighbour.along)
        result.rows.append({
            "Division": mark.index,
            "Ruler mm": scalar(mark.index * detection.division_mm, 3) if mark.index is not None else None,
            "Status": ("True engraved" if mark.reliable else "Visible, check") if mark.observed
                      else "Inferred / covered",
            "Original X": scalar(mark.x, 2),
            "Original Y": scalar(mark.y, 2),
            "Along px": scalar(mark.along, 3),
            "Spacing px": scalar(spacing, 3),
            "Tick length px": scalar(mark.length, 2) if mark.observed else None,
            "Response": scalar(mark.response, 4) if mark.observed else None,
        })
    for rejected in detection.rejected:
        result.rows.append({
            "Division": None,
            "Ruler mm": None,
            "Status": rejected.status[:1].upper() + rejected.status[1:],
            "Original X": scalar(rejected.x, 2),
            "Original Y": scalar(rejected.y, 2),
            "Along px": scalar(rejected.along, 3),
            "Spacing px": None,
            "Tick length px": scalar(rejected.length, 2),
            "Response": scalar(rejected.response, 4),
        })

    verdict = detection.verification["message"]
    result.note(verdict, "info" if detection.verification["reverse_agrees"] else "warn")
    if adopted == "local" and detection.local_scale:
        lo = detection.local_scale["k_min"] * detection.division_mm
        hi = detection.local_scale["k_max"] * detection.division_mm
        result.note(f"Local adoption bounds millimetre positions to divisions {lo:g}–{hi:g}; "
                    "outside that true-mark span the section keeps pixel readings.")
    elif adopted == "global" and detection.global_scale:
        result.note("Full-ruler adoption uses the two farthest reliable marks across the line.")
    else:
        result.note("Compare the full-ruler and local proposals, then adopt one; the manual "
                    "two-point scale remains available.")
    return result
