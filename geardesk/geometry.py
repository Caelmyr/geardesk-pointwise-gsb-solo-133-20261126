from dataclasses import dataclass
from math import hypot, isfinite

import numpy as np

from .errors import EvidenceError, GearDeskError


def number(value, label, low=None, high=None):
    if isinstance(value, bool):
        raise GearDeskError(f"{label} must be a number.")
    try:
        result = float(value)
    except (TypeError, ValueError) as err:
        raise GearDeskError(f"{label} must be a number.") from err
    if not isfinite(result):
        raise GearDeskError(f"{label} must be finite.")
    if low is not None and result < low:
        raise GearDeskError(f"{label} must be at least {low}.")
    if high is not None and result > high:
        raise GearDeskError(f"{label} must be at most {high}.")
    return result


def integer(value, label, low=None, high=None):
    result = number(value, label, low, high)
    if result != int(result):
        raise GearDeskError(f"{label} must be a whole number.")
    return int(result)


@dataclass(frozen=True)
class Point:
    x: float
    y: float

    @classmethod
    def parse(cls, value, width, height, name="Point"):
        if not isinstance(value, dict):
            raise GearDeskError(f"{name} needs original x and y coordinates.")
        return cls(
            number(value.get("x"), f"{name} x", 0, width - 1),
            number(value.get("y"), f"{name} y", 0, height - 1),
        )

    def distance(self, other):
        return hypot(self.x - other.x, self.y - other.y)

    def moved(self, x=0, y=0):
        return Point(self.x + x, self.y + y)

    def dump(self):
        return {"x": round(float(self.x), 4), "y": round(float(self.y), 4)}


@dataclass(frozen=True)
class Box:
    x: int
    y: int
    width: int
    height: int

    @classmethod
    def full(cls, width, height):
        return cls(0, 0, width, height)

    @classmethod
    def parse(cls, value, width, height, name="Inspection box"):
        if value is None:
            return cls.full(width, height)
        if not isinstance(value, dict):
            raise GearDeskError(f"{name} must include x, y, width, and height.")
        x = integer(value.get("x"), f"{name} x", 0, width - 1)
        y = integer(value.get("y"), f"{name} y", 0, height - 1)
        w = integer(value.get("width"), f"{name} width", 1, width - x)
        h = integer(value.get("height"), f"{name} height", 1, height - y)
        return cls(x, y, w, h)


    @property
    def right(self):
        return self.x + self.width

    @property
    def bottom(self):
        return self.y + self.height

    @property
    def area(self):
        return max(0, self.width) * max(0, self.height)


    @property
    def slices(self):
        return slice(self.y, self.bottom), slice(self.x, self.right)

    def dump(self):
        return {"x": int(self.x), "y": int(self.y), "width": int(self.width), "height": int(self.height)}

    def intersect(self, other):
        left = max(self.x, other.x)
        top = max(self.y, other.y)
        right = min(self.right, other.right)
        bottom = min(self.bottom, other.bottom)
        return Box(left, top, max(0, right - left), max(0, bottom - top))


    def contains(self, x, y):
        return self.x <= x < self.right and self.y <= y < self.bottom

    def translated(self, dx, dy):
        return Box(self.x + dx, self.y + dy, self.width, self.height)


    def require_size(self, width=1, height=1, label="Inspection box"):
        if self.width < width or self.height < height:
            raise EvidenceError(f"{label} needs at least {width} × {height} original pixels.")
        return self

    def clamp_to(self, width, height):
        return self.intersect(Box.full(width, height))


@dataclass(frozen=True)
class Interval:
    start: int
    stop: int

    @property
    def length(self):
        return max(0, self.stop - self.start)


    @property
    def selection(self):
        return slice(self.start, self.stop)


def runs(mask, offset=0):
    changes = np.flatnonzero(np.diff(np.asarray(mask, dtype=np.int8), prepend=0, append=0))
    return tuple(Interval(int(a) + offset, int(b) + offset) for a, b in zip(changes[::2], changes[1::2]))


def centered_box(point, width, height=None):
    height = width if height is None else height
    x = int(round(point.x - (width - 1) / 2))
    y = int(round(point.y - (height - 1) / 2))
    return Box(x, y, width, height)
