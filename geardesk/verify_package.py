from dataclasses import dataclass
import hashlib
from io import BytesIO
import json
from pathlib import PurePosixPath
from zipfile import BadZipFile, ZipFile

from .errors import EvidenceError, GearDeskError


MAX_PACKAGE = 48 * 1024 * 1024
MAX_EXPANDED = 250 * 1024 * 1024
MAX_MEMBER = 68 * 1024 * 1024
MAX_INDEX = 1_100_000
MAX_ITEMS = 200


@dataclass
class Package:
    index: dict
    members: tuple
    original_info: list

    @property
    def title(self):
        return self.index.get("title") or "Inspection reading"

    @property
    def kind(self):
        return "Dossier" if "originals" in self.index else "Single reading"


def _member_path(path):
    if not isinstance(path, str) or not path or "\\" in path:
        raise EvidenceError("The package includes an invalid archive path.")
    value = PurePosixPath(path)
    if value.is_absolute() or ".." in value.parts or str(value) != path:
        raise EvidenceError("The package includes an invalid archive path.")
    return path


def _read_index(archive, name):
    entry = archive.getinfo(name)
    if entry.file_size > MAX_INDEX:
        raise GearDeskError("The index is too large to verify on this desk.", 413)
    try:
        contents = json.loads(archive.read(entry))
    except (UnicodeError, ValueError, RuntimeError) as err:
        raise EvidenceError("The package index cannot be read.") from err
    if not isinstance(contents, dict):
        raise EvidenceError("The packaged index must contain one JSON object.")
    return contents


def _single_reading(archive, entries):
    manifest = _read_index(archive, "manifest.json")
    if manifest.get("format") != "geardesk.artifact-index.v1":
        raise EvidenceError("The single-reading package uses an unsupported index format.")
    files = manifest.get("items")
    reference = {
        "title": "Single original",
        "sha256": manifest.get("original_sha256"),
        "files": [name for name in entries if name.startswith("originals/") or name.startswith("original/")],
    }
    return Package(manifest, files, [reference])


def _dossier_package(archive, entries):
    manifest = _read_index(archive, "dossier.json")
    if manifest.get("schema") != "geardesk.dossier.v1":
        raise EvidenceError("The workspace dossier uses an unsupported index format.")
    originals = manifest.get("originals")
    if not isinstance(originals, list) or not 1 <= len(originals) <= 8:
        raise EvidenceError("The dossier lists an invalid number of originals.")
    checked = []
    for info in originals:
        if not isinstance(info, dict):
            raise EvidenceError("The dossier includes an invalid original entry.")
        file = info.get("source_file")
        if file is not None:
            _member_path(file)
        checked.append({
            "title": info.get("title"),
            "sha256": info.get("sha256"),
            "files": [file] if file is not None else [],
            "readings": len(info.get("readings", [])) if isinstance(info.get("readings"), list) else None,
        })
    return Package(manifest, manifest.get("files"), checked)


def _declared_items(raw):
    if not isinstance(raw, list) or not raw or len(raw) > MAX_ITEMS:
        raise EvidenceError("The index does not list a supported collection of evidence records.")
    records = {}
    for item in raw:
        if not isinstance(item, dict):
            raise EvidenceError("The index includes a malformed file record.")
        name = _member_path(item.get("path"))
        digest = item.get("sha256")
        size = item.get("bytes")
        if name in records or type(size) is not int or size < 0 or not _valid_digest(digest):
            raise EvidenceError("The index includes an invalid file length, hash or duplicate.")
        records[name] = item
    return records


def _valid_digest(value):
    return isinstance(value, str) and len(value) == 64 and all(ch in "0123456789abcdef" for ch in value)


def _inspect_items(archive):
    entries = archive.infolist()
    if len(entries) > MAX_ITEMS + 1 or sum(entry.file_size for entry in entries) > MAX_EXPANDED:
        raise GearDeskError("This package expands beyond the verification limit.", 413)
    collected = {}
    for entry in entries:
        name = _member_path(entry.filename.rstrip("/"))
        if entry.is_dir() or name in collected or entry.file_size > MAX_MEMBER:
            raise EvidenceError("The archive includes a folder, duplicate name or oversized member.")
        collected[name] = entry
    return collected


def _file_check(archive, entry, record):
    if entry is None:
        return "Missing"
    if entry.file_size != record["bytes"]:
        return "Length differs"
    digest = hashlib.sha256()
    try:
        with archive.open(entry) as stream:
            for block in iter(lambda: stream.read(128 * 1024), b""):
                digest.update(block)
    except (BadZipFile, OSError, RuntimeError, NotImplementedError):
        return "Unreadable"
    return "Verified" if digest.hexdigest() == record["sha256"] else "Hash differs"


def verify_package(raw):
    if len(raw) > MAX_PACKAGE:
        raise GearDeskError("Use a package under 48 MiB for in-browser verification.", 413)
    try:
        with ZipFile(BytesIO(raw)) as archive:
            entries = _inspect_items(archive)
            if "dossier.json" in entries:
                names, package = {"dossier.json"}, _dossier_package(archive, entries)
            elif "manifest.json" in entries:
                names, package = {"manifest.json"}, _single_reading(archive, entries)
            else:
                raise EvidenceError("Choose a GearDesk reading or dossier archive.")
            records = _declared_items(package.members)
            marks = {}
            items = []
            for name, record in records.items():
                status = _file_check(archive, entries.get(name), record)
                marks[name] = status
                items.append({"name": name, "bytes": record["bytes"], "status": status})
            for name in sorted(entries.keys() - records.keys() - names):
                items.append({"name": name, "bytes": entries[name].file_size, "status": "Unlisted file"})
            for original in package.original_info:
                hash_ok = _valid_digest(original["sha256"])
                for name in original["files"]:
                    hash_ok &= name in records and records[name]["sha256"] == original["sha256"] and marks.get(name) == "Verified"
                original["status"] = "Unverified" if not hash_ok else "Verified file" if original["files"] else "Reference only"
            return {
                "title": package.title, "kind": package.kind, "items": items, "originals": package.original_info,
                "verified": all(item["status"] == "Verified" for item in items)
                and all(original["status"] != "Unverified" for original in package.original_info),
            }
    except (BadZipFile, OSError, RuntimeError, NotImplementedError) as err:
        raise EvidenceError("This file does not contain a readable GearDesk package.") from err
