import csv
from dataclasses import dataclass
from io import BytesIO, StringIO
import re
from zipfile import ZIP_DEFLATED, ZipFile

from .errors import EvidenceError, GearDeskError
from .exports import object_json, proof_image, result_csv, series_csv, write_payload, write_source
from .storage import validate_text

MAX_ORIGINALS = 8
MAX_READINGS = 22
MAX_ATTACHMENT_BYTES = 110 * 1024 * 1024


@dataclass(frozen=True)
class Ticket:
    label: str
    notes: str
    adopted_only: bool
    include_originals: bool
    assets: tuple

    @classmethod
    def parse(cls, body):
        references = body.get("originals")
        if not isinstance(references, list) or not references:
            raise EvidenceError("Select at least one source photograph for the shop dossier.")
        if len(references) > MAX_ORIGINALS or not all(isinstance(key, str) for key in references):
            raise GearDeskError(f"Select up to {MAX_ORIGINALS} original IDs.")
        flags = (body.get("adopted_only", True), body.get("include_originals", False))
        if not all(isinstance(flag, bool) for flag in flags):
            raise GearDeskError("Dossier options must be on or off.")
        label = validate_text(body.get("title"), "Dossier label", 160, "GearDesk inspection")
        notes = validate_text(body.get("note"), "Dossier note", 3200)
        return cls(label, notes, *flags, tuple(dict.fromkeys(references)))

    @property
    def filename(self):
        basic = re.sub(r"[^a-zA-Z0-9-]+", "-", self.label).strip("-").lower()
        return (basic[:55] or "geardesk-inspection") + ".zip"


@dataclass(frozen=True)
class Entry:
    item: object
    readings: tuple

    @property
    def prefix(self):
        return self.item.key[:16]

    def path_for(self, suffix):
        return f"measurements/{self.prefix}/{suffix}"


def _gather(workspace, ticket):
    sources = []
    total_bytes = 0
    total_readings = 0
    for key in ticket.assets:
        asset = workspace.asset(key)
        possible = workspace.observations(asset.key)
        if ticket.adopted_only:
            possible = [reading for reading in possible if reading.adopted]
        total_readings += len(possible)
        readings = tuple(sorted(possible, key=lambda item: (item.tool, item.created, item.key)))
        sources.append(Entry(asset, readings))
        if ticket.include_originals:
            total_bytes += asset.byte_count
    if total_readings == 0:
        raise EvidenceError("Save or adopt at least one reading before downloading this selection.")
    if total_readings > MAX_READINGS:
        raise GearDeskError(f"Export up to {MAX_READINGS} readings at once. Choose fewer originals or adopted readings only.", 413)
    if total_bytes > MAX_ATTACHMENT_BYTES:
        raise GearDeskError("The original attachments exceed 110 MiB. Exclude originals or narrow the selection.", 413)
    return sources


def describe_dossier(workspace, body):
    ticket = Ticket.parse(body)
    sources = _gather(workspace, ticket)
    return {
        "title": ticket.label,
        "original_count": len(sources),
        "reading_count": sum(len(item.readings) for item in sources),
        "original_files_included": ticket.include_originals,
        "selection": [
            {"id": batch.item.key, "title": batch.item.title, "reading_count": len(batch.readings),
             "tools": list(dict.fromkeys(item.tool for item in batch.readings))}
            for batch in sources
        ],
    }


def _safe_cell(value):
    raw = str(value) if value is not None else ""
    if raw[:1] in {"=", "+", "-", "@", "\t", "\r"}:
        return "'" + raw
    return raw


def _inspection_index(sources):
    buffer = StringIO(newline="")
    rows = csv.writer(buffer, lineterminator="\n")
    rows.writerow(("original_sha", "source_title", "reading_id", "reading_title", "status", "measure", "value", "unit"))
    for source in sources:
        for measurement in source.readings:
            metrics = measurement.document["result"].get("metrics", [])
            for reading in metrics:
                rows.writerow([
                    source.item.key, _safe_cell(source.item.title), measurement.key, _safe_cell(measurement.title),
                    "adopted" if measurement.adopted else "draft", _safe_cell(reading["label"]),
                    _safe_cell(reading["value"]), _safe_cell(reading["unit"]),
                ])
    return buffer.getvalue().encode("utf-8")


def _reading_files(archive, source, picture, records):
    entries = []
    for reading in source.readings:
        folder = source.path_for(reading.key)
        paths = {
            "result": f"{folder}/record.json",
            "measures": f"{folder}/measurements.csv",
            "profiles": f"{folder}/profiles.csv",
            "proof": f"{folder}/annotated.png",
        }
        write_payload(archive, paths["result"], object_json(reading.dump()), "application/json", records)
        write_payload(archive, paths["measures"], result_csv(reading), "text/csv", records)
        if reading.document["result"]["traces"]:
            write_payload(archive, paths["profiles"], series_csv(reading), "text/csv", records)
        else:
            paths.pop("profiles")
        write_payload(archive, paths["proof"], proof_image(picture, reading, source.item), "image/png", records)
        entries.append({
            "id": reading.key, "tool": reading.tool, "title": reading.title, "files": paths,
            "adopted": bool(reading.adopted), "created": reading.created, "version": reading.version,
        })
    return entries


def make_dossier(workspace, inspection, body):
    ticket = Ticket.parse(body)
    sources = _gather(workspace, ticket)
    joined = BytesIO()
    records = []
    originals = []
    with ZipFile(joined, "w", compression=ZIP_DEFLATED, compresslevel=4) as archive:
        for source in sources:
            asset = source.item
            picture = inspection.raster(asset)
            original_name = None
            if ticket.include_originals:
                name = re.sub(r"[^a-zA-Z0-9._-]", "_", asset.filename).strip(".") or "original.bin"
                original_name = f"originals/{source.prefix}/{name}"
                write_source(archive, workspace.source_path(asset), original_name, records)
            measured = _reading_files(archive, source, picture, records)
            originals.append({
                "title": asset.title, "sha256": asset.key, "width": asset.width, "height": asset.height,
                "source_file": original_name, "simulated": bool(asset.metadata.get("simulated")), "readings": measured,
            })
        write_payload(archive, "measurements-index.csv", _inspection_index(sources), "text/csv", records)
        archive.writestr("dossier.json", object_json({
            "schema": "geardesk.dossier.v1", "title": ticket.label, "note": ticket.notes,
            "coordinate_origin": "original pixel top-left", "adopted_only": ticket.adopted_only,
            "source_included": ticket.include_originals, "originals": originals, "files": records,
        }))
    return joined.getvalue(), ticket.filename
