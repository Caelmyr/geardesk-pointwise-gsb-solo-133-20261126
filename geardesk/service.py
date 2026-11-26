from functools import lru_cache

import numpy as np
from PIL import Image

from .belt import belt_backing_report, belt_depth_report, belt_pitch_report
from .catalog import TOOL_BY_ID
from .chain import chain_alignment_report, chain_report, roller_at, roller_report
from .clearance_cycle import clearance_shell, phase_report
from .contact import contact_mask, contact_probe, contact_regions_report, edge_lanes_report, streak_report
from .damage import burr_report, chips_report, crack_report
from .errors import EvidenceError, GearDeskError
from .fixture import groove_report, lip_report
from .geometry import Point, integer, number
from .inspection_map import band_at, band_report, radius_mark_report, unwrapped_image
from .mesh import clearance_report, gear_pair_report, pair_axis_report
from .outline import bore_report, contour_at, keyway_report, outline_report, rim_report, runout_at, runout_report
from .plate import bearing_report, bolt_report, hole_report
from .raster import CacheError, display_original, encode_png, read_normalized
from .registration import shift_report, skid_report
from .residue import oil_report
from .repeat import difference_png, difference_point, difference_report, rotation_report
from .sections import bevel_profile, calibration_report, cross_section_report, profile_report, tracked_width_report
from .setup import Options, SCHEMA_VERSION, Setup
from .spares import SpareSource, cross_phase_report, spare_pair_report
from .squareness import corrected_span_report, square_report
from .surface import corrosion_report, luma_coverage_report, pit_mask, pit_report, scratch_report, texture_report
from .teeth import flank_report, pitch_report, root_report, thickness_report


ANALYZERS = {
    "outline": outline_report,
    "bore": bore_report,
    "keyway": keyway_report,
    "rim": rim_report,
    "runout": runout_report,
    "pitch": pitch_report,
    "thickness": thickness_report,
    "flanks": flank_report,
    "root": root_report,
    "chips": chips_report,
    "burr": burr_report,
    "pair": gear_pair_report,
    "clearance": clearance_report,
    "axis": pair_axis_report,
    "seats": hole_report,
    "bolt": bolt_report,
    "bearing": bearing_report,
    "contact": contact_regions_report,
    "loading": edge_lanes_report,
    "witness": streak_report,
    "pits": pit_report,
    "cracks": crack_report,
    "scores": scratch_report,
    "oxide": corrosion_report,
    "texture": texture_report,
    "chain": chain_report,
    "rollers": roller_report,
    "chainline": chain_alignment_report,
    "belt": belt_pitch_report,
    "beltwear": belt_depth_report,
    "backing": belt_backing_report,
    "face": tracked_width_report,
    "deflection": profile_report,
    "caliper": calibration_report,
    "square": square_report,
    "flatspan": corrected_span_report,
    "section": cross_section_report,
    "bevel": bevel_profile,
    "visibility": luma_coverage_report,
    "band": band_report,
    "mark": radius_mark_report,
    "groove": groove_report,
    "lip": lip_report,
    "phasecycle": phase_report,
    "shell": clearance_shell,
    "oil": oil_report,
}
REFERENCE_READERS = {"repeat": difference_report, "rotation": rotation_report, "shift": shift_report, "skid": skid_report}
PROBES = {"outline": contour_at, "runout": runout_at, "contact": contact_probe, "rollers": roller_at, "band": band_at}
EXTRA_ROUTES = {extra: tool.key for tool in TOOL_BY_ID.values() for extra, _ in tool.extras}


@lru_cache(maxsize=4)
def _cached_raster(path, mtime):
    return read_normalized(path)


def layer_image(mask, base):
    colors = np.asarray([base, [68, 80, 93, 135], [230, 150, 64, 255]], dtype=np.uint8)
    return Image.fromarray(colors[mask])


class Inspection:
    def __init__(self, workspace):
        self.workspace = workspace

    def raster(self, asset):
        path = self.workspace.source_path(asset, normalized=True)
        try:
            return _cached_raster(path, path.stat().st_mtime_ns)
        except (OSError, CacheError) as err:
            raise GearDeskError("The original could not be read.", 404) from err

    @staticmethod
    def tool(tool):
        if not isinstance(tool, str) or tool not in TOOL_BY_ID:
            raise GearDeskError("Choose a known inspection tool.", 404)
        return TOOL_BY_ID[tool]

    def defaults(self, asset):
        return Setup.parse(asset, retained=self.workspace.defaults(asset.key)).dump()

    def save_defaults(self, asset, raw):
        normalized = Setup.parse(asset, raw, self.workspace.defaults(asset.key)).dump()
        return self.workspace.update_defaults(asset.key, normalized)

    def input_for(self, asset, tool, body):
        tool_def = self.tool(tool)
        setup = Setup.parse(asset, body.get("setup"), self.workspace.defaults(asset.key))
        raw = body.get("options")
        if raw is not None and not isinstance(raw, dict):
            raise GearDeskError("Tool options must be an object.")
        defaults = dict(asset.metadata.get("tool_options", {}).get(tool, {}))
        defaults.update(raw or {})
        return tool_def, setup, Options(defaults)

    def reference(self, asset, options):
        key = options.raw.get("reference")
        if not key:
            raise EvidenceError("Choose a different photograph to compare.")
        if key == asset.key:
            raise EvidenceError("Select two different originals.")
        return self.workspace.asset(key)

    def _other_setup(self, other, options, snapshot_key, asset_key):
        snapshots = options.raw.get(snapshot_key)
        override = None
        if snapshot_key == "mate_setup":
            override = snapshots if isinstance(snapshots, dict) else None
        elif isinstance(snapshots, dict):
            override = snapshots.get(asset_key)
        retained = self.workspace.defaults(other.key)
        return Setup.parse(other, override, retained)

    PAIR_REF_ALIASES = {
        "a": ("spare_a", "candidate_a", "spare_a_asset", "replacement_a", "reference", "ref", "spare", "replacement"),
        "b": ("spare_b", "candidate_b", "spare_b_asset", "replacement_b", "reference_b", "ref_b",
              "second_reference", "spare_two"),
    }

    def pair_refs(self, raw):
        refs = []
        for slot, names in self.PAIR_REF_ALIASES.items():
            for name in names:
                key = raw.get(name)
                if key:
                    refs.append((slot, key))
                    break
        return refs

    def spare_sources(self, asset, options):
        """Resolve spare_a / spare_b photographs with their own setups."""
        raw = options.raw
        selected = []
        snapshots = raw.get("spare_setups")
        if not isinstance(snapshots, dict):
            snapshots = {}
            raw["spare_setups"] = snapshots
        for slot, key in self.pair_refs(raw):
            if key == asset.key:
                raise EvidenceError(
                    f"Spare {slot.upper()} must be a separate photograph with its own ruler and center.")
            other = self.workspace.asset(key)
            override = snapshots.get(key) or snapshots.get(slot)
            direct = raw.get(f"spare_{slot}_setup") or raw.get(f"candidate_{slot}_setup")
            if override is None and isinstance(direct, dict):
                override = direct
            spare_setup = Setup.parse(other, override, self.workspace.defaults(key))
            snapshots[key] = spare_setup.dump()
            selected.append(SpareSource(slot, other.key, other.title, self.raster(other), spare_setup))
        return selected

    def mate_source(self, asset, options):
        raw = options.raw
        key = (raw.get("mate_asset") or raw.get("driven_asset") or raw.get("spare_asset")
               or raw.get("reference"))
        if not key:
            return None
        if key == asset.key:
            raise EvidenceError("The replacement driven wheel must come from a separate photograph.")
        other = self.workspace.asset(key)
        keyed = raw.get("mate_setups")
        override = keyed.get(key) if isinstance(keyed, dict) else None
        if override is None and isinstance(raw.get("mate_setup"), dict):
            # Only accept a direct snapshot when the caller binds it to this asset.
            if raw.get("mate_setup_asset", key) == key:
                override = raw["mate_setup"]
        mate_setup = Setup.parse(other, override, self.workspace.defaults(key))
        raw["mate_asset"] = other.key
        raw["mate_setup_asset"] = other.key
        raw["mate_setup"] = mate_setup.dump()
        if isinstance(keyed, dict):
            keyed[key] = mate_setup.dump()
        return SpareSource("mate", other.key, other.title, self.raster(other), mate_setup)

    def analyze(self, asset, tool, body):
        _, setup, options = self.input_for(asset, tool, body)
        # Accept common top-level aliases in addition to options-scoped keys.
        if isinstance(body, dict):
            for key in ("spare_a", "spare_b", "reference", "reference_b", "spare_setups",
                        "spare_a_setup", "spare_b_setup", "mate_asset", "driven_asset",
                        "mate_setup", "center_distance_mm", "min_clearance_mm"):
                if key in body and key not in options.raw:
                    options.raw[key] = body[key]
        picture = self.raster(asset)
        if tool in REFERENCE_READERS:
            ref = self.reference(asset, options)
            result = REFERENCE_READERS[tool](picture, self.raster(ref), setup, options, ref.key)
        elif tool == "pair" and self.pair_refs(options.raw):
            sources = self.spare_sources(asset, options)
            result = spare_pair_report(
                picture, setup, options, sources, driver_asset=asset.key, driver_title=asset.title)
        elif tool == "phasecycle" and (options.raw.get("mate_asset") or options.raw.get("driven_asset")
                                       or options.raw.get("spare_asset") or options.raw.get("reference")):
            source = self.mate_source(asset, options)
            result = cross_phase_report(
                picture, setup, options, source, driver_asset=asset.key, driver_title=asset.title)
        else:
            result = ANALYZERS[tool](picture, setup, options)
        return {
            "schema": SCHEMA_VERSION,
            "input": {"asset": asset.key, "tool": tool, "setup": setup.dump(), "options": options.raw},
            "result": result.dump(),
        }

    def saved(self, asset, tool, identity):
        if not identity:
            return None
        entry = self.workspace.observation(identity)
        if entry.asset != asset.key or entry.tool != tool:
            raise GearDeskError("The saved measurement belongs to a different reading.")
        return entry

    def probe(self, asset, tool, body):
        source = self.raster(asset)
        point = Point.parse(body.get("point"), asset.width, asset.height)
        radius = integer(body.get("radius", 1), "Probe radius", 0, 40)
        report = {"original": source.point_sample(point, radius), "measure": None}
        if tool == "pixel":
            return report
        retained = self.saved(asset, tool, body.get("observation"))
        inputs = retained.document["input"] if retained is not None else body
        _, setup, options = self.input_for(asset, tool, inputs)
        if tool == "repeat":
            ref = self.reference(asset, options)
            report["measure"] = difference_point(source, self.raster(ref), setup, options, point)
        elif tool in PROBES:
            report["measure"] = PROBES[tool](source, setup, options, point)
        report["observation"] = retained.key if retained else None
        return report

    def preview(self, asset, tone, orientation, scale):
        image = self.raster(asset)
        return encode_png(display_original(image, tone, orientation, number(scale, "Preview scale", .1, 1)))

    def extract(self, asset, kind, body):
        selected = EXTRA_ROUTES.get(kind)
        if selected is None and kind != "box":
            raise GearDeskError("Choose one of the available image proofs.", 404)
        tool = selected or body.get("tool", "outline")
        saved = self.saved(asset, tool, body.get("observation"))
        query = saved.document["input"] if saved is not None else body
        _, setup, options = self.input_for(asset, tool, query)
        image = self.raster(asset)
        if kind == "box":
            rendered = image.as_image(setup.box)
        elif kind == "contact-mask":
            rendered = layer_image(contact_mask(image, setup, options), [0, 0, 0, 0])
        elif kind == "pit-mask":
            rendered = layer_image(pit_mask(image, setup, options), [0, 0, 0, 0])
        elif kind == "difference":
            reference = self.reference(asset, options)
            rendered = difference_png(image, self.raster(reference), setup, options)
        elif kind == "unroll":
            rendered = unwrapped_image(image, setup, options)
        else:
            raise GearDeskError("This proof does not exist.", 404)
        return encode_png(rendered), "image/png", kind + ".png"
