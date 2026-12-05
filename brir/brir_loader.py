"""BRIR Set loader and spatial location matcher for TimbreFrame binaural simulation.

Loads Binaural Room Impulse Responses (BRIRs) and their speaker positions from
a JSON manifest file or an explicit list of stereo BRIR audio files.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import soundfile as sf

AUDIO_EXTENSIONS = {".wav", ".flac", ".aiff", ".aif"}


def natural_sort_key(text: str) -> list[Any]:
    """Sort key that orders embedded numbers numerically (e.g. harmonic_2 < harmonic_10)."""
    return [int(part) if part.isdigit() else part.lower() for part in re.split(r"(\d+)", str(text))]


def angular_distance_deg(az1: float, el1: float, az2: float, el2: float) -> float:
    """Compute great-circle angular distance in degrees between two spherical directions."""
    az1_r, el1_r = np.radians(az1), np.radians(el1)
    az2_r, el2_r = np.radians(az2), np.radians(el2)
    v1 = np.array([
        np.cos(el1_r) * np.cos(az1_r),
        np.cos(el1_r) * np.sin(az1_r),
        np.sin(el1_r),
    ])
    v2 = np.array([
        np.cos(el2_r) * np.cos(az2_r),
        np.cos(el2_r) * np.sin(az2_r),
        np.sin(el2_r),
    ])
    dot = float(np.clip(np.dot(v1, v2), -1.0, 1.0))
    return float(np.degrees(np.arccos(dot)))


@dataclass
class BRIREntry:
    """Metadata and file reference for a single stereo BRIR."""

    index: int
    label: str
    sample_rate: int
    source: str
    ir_channels: tuple[int, int] = (0, 1)
    azimuth: float | None = None
    elevation: float | None = None
    radius: float | None = None

    def load_ir(self) -> tuple[np.ndarray, np.ndarray]:
        """Load and return (ir_left, ir_right) as float64 1D numpy arrays."""
        data, _ = sf.read(self.source, dtype="float64", always_2d=True)
        return data[:, self.ir_channels[0]], data[:, self.ir_channels[1]]

    def format_location(self) -> str:
        if self.azimuth is not None and self.elevation is not None:
            if self.radius is not None:
                return f"(az={self.azimuth:.2f}°, el={self.elevation:.2f}°, r={self.radius:.2f}m)"
            return f"(az={self.azimuth:.2f}°, el={self.elevation:.2f}°)"
        return self.label


def _parse_location(spec: Any) -> dict[str, Any]:
    """Normalize [az, el], [az, el, r], dict, int index, or string label."""
    if isinstance(spec, (int, np.integer)):
        return {"index": int(spec)}
    if isinstance(spec, str):
        return {"label": spec.strip()}
    if isinstance(spec, (list, tuple, np.ndarray)):
        if len(spec) == 2:
            return {"azimuth": float(spec[0]), "elevation": float(spec[1]), "radius": None}
        if len(spec) == 3:
            return {"azimuth": float(spec[0]), "elevation": float(spec[1]), "radius": float(spec[2])}
        raise ValueError(f"Location must have 2 or 3 values [az, el(, r)], got: {spec}")
    if isinstance(spec, dict):
        if "index" in spec:
            return {"index": int(spec["index"])}
        if "azimuth" in spec or "az" in spec:
            rad = spec.get("radius", spec.get("r", spec.get("distance")))
            return {
                "azimuth": float(spec.get("azimuth", spec.get("az"))),
                "elevation": float(spec.get("elevation", spec.get("el", 0.0))),
                "radius": float(rad) if rad is not None else None,
            }
        if "label" in spec or "name" in spec:
            return {"label": str(spec.get("label", spec.get("name")))}
    raise ValueError(f"Unsupported location specification: {spec!r}")


class BRIRSet:
    """Collection of spatially indexed BRIR files loaded from JSON or a file list."""

    def __init__(self, entries: list[BRIREntry], source_path: str, format_name: str):
        if not entries:
            raise ValueError(f"No BRIR entries found in '{source_path}'.")
        self.entries = entries
        self.source_path = source_path
        self.format_name = format_name

    def __len__(self) -> int:
        return len(self.entries)

    @classmethod
    def load(cls, path: str | Path, ir_channels: tuple[int, int] = (0, 1)) -> "BRIRSet":
        """Load a BRIR set from a JSON manifest file (or a folder containing one)."""
        p = Path(path)
        if not p.exists():
            raise FileNotFoundError(f"BRIR set path does not exist: {p}")

        if p.is_dir():
            for candidate in ("manifest.json", "locations.json", "brir_manifest.json"):
                manifest = p / candidate
                if manifest.is_file():
                    p = manifest
                    break
            else:
                raise FileNotFoundError(f"No manifest.json or locations.json found in '{p}'.")

        if p.suffix.lower() != ".json":
            raise ValueError(f"Expected a .json BRIR manifest file, got: {p}")

        with open(p, "r", encoding="utf-8") as f:
            data = json.load(f)

        if isinstance(data, dict):
            rows = data.get("brirs") or data.get("locations")
            if rows is None:
                raise ValueError(f"JSON manifest '{p}' must be a list or contain 'brirs' / 'locations'.")
        elif isinstance(data, list):
            rows = data
        else:
            raise ValueError(f"Unsupported JSON manifest structure in '{p}'.")

        base_dir = p.parent
        files: list[Path] = []
        locations: list[Any] = []
        labels: list[str | None] = []

        for idx, row in enumerate(rows):
            rel = row.get("file", row.get("path"))
            if not rel:
                raise ValueError(f"Manifest entry {idx} is missing 'file': {row}")
            files.append((base_dir / str(rel)).resolve())

            if "location" in row:
                locations.append(row["location"])
            elif "azimuth" in row or "az" in row:
                locations.append(row)
            else:
                locations.append(None)

            labels.append(row.get("label"))

        loaded = cls.from_file_list(
            files,
            locations=locations if all(loc is not None for loc in locations) else None,
            ir_channels=ir_channels,
        )
        for entry, label in zip(loaded.entries, labels):
            if label:
                entry.label = str(label)
        loaded.source_path = str(p)
        loaded.format_name = "json"
        return loaded

    @classmethod
    def from_file_list(
        cls,
        files: Sequence[str | Path],
        locations: Sequence[Any] | None = None,
        ir_channels: tuple[int, int] = (0, 1),
    ) -> "BRIRSet":
        """Build a BRIRSet directly from an array of stereo BRIR audio files."""
        if locations is not None and len(locations) != len(files):
            raise ValueError(f"Length mismatch: {len(files)} BRIR files vs {len(locations)} locations.")

        entries: list[BRIREntry] = []
        for idx, item in enumerate(files):
            fp = Path(item)
            if not fp.is_file():
                raise FileNotFoundError(f"BRIR file not found: {fp}")
            info = sf.info(str(fp))
            if info.channels < max(ir_channels) + 1:
                raise ValueError(
                    f"BRIR file '{fp}' has {info.channels} channel(s), need channels {ir_channels}."
                )

            az, el, rad = None, None, None
            label = fp.stem
            if locations is not None:
                norm = _parse_location(locations[idx])
                az = norm.get("azimuth")
                el = norm.get("elevation")
                rad = norm.get("radius")
                label = norm.get("label", label)

            entries.append(
                BRIREntry(
                    index=idx,
                    label=label,
                    sample_rate=int(info.samplerate),
                    source=str(fp),
                    ir_channels=ir_channels,
                    azimuth=az,
                    elevation=el,
                    radius=rad,
                )
            )
        return cls(entries=entries, source_path="<file_list>", format_name="file_list")

    def find_nearest(self, location_spec: Any) -> tuple[BRIREntry, float]:
        """Find the BRIR entry matching or nearest to `location_spec`."""
        norm = _parse_location(location_spec)

        if "index" in norm:
            idx = norm["index"]
            if not 0 <= idx < len(self.entries):
                raise IndexError(f"BRIR index {idx} out of range (0..{len(self.entries) - 1}).")
            return self.entries[idx], 0.0

        if "label" in norm:
            target_label = norm["label"].lower()
            for entry in self.entries:
                if entry.label.lower() == target_label or Path(entry.source).stem.lower() == target_label:
                    return entry, 0.0
            raise KeyError(f"BRIR label '{norm['label']}' not found in '{self.source_path}'.")

        target_az = float(norm["azimuth"])
        target_el = float(norm["elevation"])
        target_rad = norm.get("radius")

        coord_entries = [e for e in self.entries if e.azimuth is not None and e.elevation is not None]
        if not coord_entries:
            raise ValueError(
                f"BRIR set '{self.source_path}' has no coordinate metadata to match {location_spec!r}."
            )

        def _score(entry: BRIREntry) -> tuple[float, float]:
            ang = angular_distance_deg(target_az, target_el, entry.azimuth, entry.elevation)
            rad_diff = abs((entry.radius or 0.0) - target_rad) if (target_rad is not None and entry.radius is not None) else 0.0
            return (round(ang, 6), rad_diff)

        best_entry = min(coord_entries, key=_score)
        ang_err = angular_distance_deg(target_az, target_el, best_entry.azimuth, best_entry.elevation)
        return best_entry, ang_err

    def list_summary(self, limit: int | None = None) -> list[str]:
        """Return human-readable lines describing entries in this BRIR set."""
        items = self.entries if limit is None else self.entries[:limit]
        lines = [
            f"[{e.index:03d}] {e.label:24s} {e.format_location():36s} sr={e.sample_rate}Hz  ({e.source})"
            for e in items
        ]
        if limit is not None and len(self.entries) > limit:
            lines.append(f"... ({len(self.entries) - limit} more entries)")
        return lines
