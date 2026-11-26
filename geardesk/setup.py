from dataclasses import dataclass
from math import atan2, degrees

from .errors import EvidenceError, GearDeskError
from .geometry import Box, Point, integer, number

SCHEMA_VERSION = 1


class Options:
    def __init__(self, raw=None):
        self.raw = {} if raw is None else raw
        if not isinstance(self.raw, dict):
            raise GearDeskError("Measurement options must be an object.")

    def number(self, key, default, low=None, high=None):
        return number(self.raw.get(key, default), key.replace("_", " ").capitalize(), low, high)

    def integer(self, key, default, low=None, high=None):
        return integer(self.raw.get(key, default), key.replace("_", " ").capitalize(), low, high)

    def choice(self, key, default, choices):
        value = self.raw.get(key, default)
        if value not in choices:
            raise GearDeskError(f"Choose a valid {key.replace('_', ' ')}.")
        return value



@dataclass(frozen=True)
class Scale:
    pixels: float
    millimeters: float
    start: Point
    end: Point

    @property
    def mm_per_pixel(self):
        return self.millimeters / self.pixels if self.millimeters else None

    @property
    def direction(self):
        return degrees(atan2(self.end.y - self.start.y, self.end.x - self.start.x))

    def physical(self, pixels):
        return pixels * self.mm_per_pixel if pixels is not None and self.mm_per_pixel else None

    def area(self, pixels):
        return pixels * self.mm_per_pixel ** 2 if pixels is not None and self.mm_per_pixel else None

    def dump(self):
        return {
            "a": self.start.dump(),
            "b": self.end.dump(),
            "distance_mm": self.millimeters,
            "span_px": round(self.pixels, 5),
            "mm_per_px": self.mm_per_pixel,
        }

    @classmethod
    def parse(cls, raw, width, height):
        if not isinstance(raw, dict):
            raise GearDeskError("Calibration needs two original coordinates and their distance.")
        start = Point.parse(raw.get("a"), width, height, "Scale A")
        end = Point.parse(raw.get("b"), width, height, "Scale B")
        mm = number(raw.get("distance_mm", 0), "Reference distance", 0, 100000)
        span = start.distance(end)
        if mm > 0 and span < 2:
            raise EvidenceError("Place the reference marks at least two pixels apart.")
        return cls(span, mm, start, end)


@dataclass(frozen=True)
class RulerConfig:
    """User-named ruler anchors and the adopted engraved-mark calibration."""

    zero: Point | None = None
    direction: Point | None = None
    work: Point | None = None
    adopt: str = "manual"
    calibration: dict | None = None

    @classmethod
    def parse(cls, raw, width, height):
        if raw is None:
            return cls()
        if not isinstance(raw, dict):
            raise GearDeskError("Ruler setup must be an object.")

        def optional_point(key, label):
            value = raw.get(key)
            if value is None:
                return None
            if isinstance(value, dict) and (value.get("x") is None or value.get("y") is None):
                return None
            return Point.parse(value, width, height, label)

        adopt = raw.get("adopt", "manual")
        if adopt not in ("manual", "global", "local"):
            raise GearDeskError("Ruler adoption must be manual, global or local.")
        calibration = raw.get("calibration")
        if calibration is not None and not isinstance(calibration, dict):
            raise GearDeskError("Ruler calibration must be an object.")
        return cls(
            optional_point("zero", "Ruler zero line"),
            optional_point("direction", "Ruler direction"),
            optional_point("work", "Near-workpiece point"),
            adopt,
            calibration,
        )

    def dump(self):
        return {
            "zero": None if self.zero is None else self.zero.dump(),
            "direction": None if self.direction is None else self.direction.dump(),
            "work": None if self.work is None else self.work.dump(),
            "adopt": self.adopt,
            "calibration": self.calibration,
        }


@dataclass(frozen=True)
class Setup:
    box: Box
    center: Point
    mate: Point
    inner: float
    outer: float
    phase: float
    radius_mate: float
    scale: Scale
    start: Point
    end: Point
    width: int
    height: int
    ruler: RulerConfig = None

    @classmethod
    def defaults(cls, asset):
        width, height = asset.width, asset.height
        size = min(width, height)
        center = {"x": (width - 1) / 2, "y": (height - 1) / 2}
        edge = max(0, height - 1)
        line_a = {"x": (width - 1) * .18, "y": edge * .84}
        line_b = {"x": (width - 1) * .81, "y": edge * .84}
        general = {
            "box": Box.full(width, height).dump(),
            "center": center,
            "mate": {"x": (width - 1) * .72, "y": edge * .50},
            "inner": max(2, size * .28),
            "outer": max(4, size * .46),
            "phase": 0,
            "radius_mate": max(4, size * .22),
            "scale": {"a": line_a, "b": line_b, "distance_mm": 0},
            "start": {"x": (width - 1) * .22, "y": edge * .5},
            "end": {"x": (width - 1) * .76, "y": edge * .5},
            "ruler": {"zero": None, "direction": None, "work": None,
                      "adopt": "manual", "calibration": None},
        }
        general.update(asset.metadata.get("setup", {}))
        return general

    @classmethod
    def parse(cls, asset, body=None, retained=None):
        raw = cls.defaults(asset)
        raw.update(retained or {})
        if body is not None:
            if not isinstance(body, dict):
                raise GearDeskError("Send an object containing the inspection setup.")
            raw.update(body)
        width, height = asset.width, asset.height
        inner = number(raw["inner"], "Search inner radius", 1, 16000)
        outer = number(raw["outer"], "Search outer radius", inner + 1, 18000)
        return cls(
            Box.parse(raw["box"], width, height),
            Point.parse(raw["center"], width, height, "Shaft center"),
            Point.parse(raw["mate"], width, height, "Mating center"),
            inner,
            outer,
            number(raw["phase"], "Index angle", -720, 720) % 360,
            number(raw["radius_mate"], "Mating radius", 2, 16000),
            Scale.parse(raw["scale"], width, height),
            Point.parse(raw["start"], width, height, "Cross-section A"),
            Point.parse(raw["end"], width, height, "Cross-section B"),
            width,
            height,
            RulerConfig.parse(raw.get("ruler"), width, height),
        )

    def dump(self):
        return {
            "box": self.box.dump(),
            "center": self.center.dump(),
            "mate": self.mate.dump(),
            "inner": self.inner,
            "outer": self.outer,
            "phase": self.phase,
            "radius_mate": self.radius_mate,
            "scale": self.scale.dump(),
            "start": self.start.dump(),
            "end": self.end.dump(),
            "ruler": (self.ruler or RulerConfig()).dump(),
        }

    def section(self, minimum=4):
        if self.start.distance(self.end) < minimum:
            raise EvidenceError(f"Set separate cross-section endpoints at least {minimum} pixels apart.")
        if not self.box.contains(self.start.x, self.start.y) or not self.box.contains(self.end.x, self.end.y):
            raise EvidenceError("Keep the cross-section marks inside the inspection box.")
        return self.start, self.end
