"""Offline 24-speaker binaural room simulation for TimbreFrame partials.

Loads a set of harmonic partial WAV files (e.g., clarinet_partials/), assigns
each partial to a dedicated speaker location in an array, matches/loads a
stereo BRIR for each speaker, convolves each partial offline with its speaker's
Left/Right BRIR, sums all speakers, and exports a stereo binaural WAV file.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import librosa
import numpy as np
import soundfile as sf
from scipy.signal import fftconvolve

try:
    from brir.brir_loader import AUDIO_EXTENSIONS, BRIREntry, BRIRSet, _parse_location, natural_sort_key
except ImportError:
    from brir_loader import AUDIO_EXTENSIONS, BRIREntry, BRIRSet, _parse_location, natural_sort_key


# =====================================================================
# DEFAULT CONFIGURATION (editable directly or overridden via CLI / JSON)
# =====================================================================
# Default 24-speaker ring around the listener (azimuth in degrees, elevation in degrees)
DEFAULT_SPEAKER_LOCATIONS: list[tuple[float, float]] = [
    (float(i * 15), 0.0) for i in range(24)
]

DEFAULT_CONFIG: dict[str, Any] = {
    "partials_dir": "partials/clarinet_partials",
    "brir_set": None,
    "output": "brir_renderings/clarinet_binaural.wav",
    "target_sr": None,          # None => preserve BRIR sample rate (or partials SR)
    "ir_channels": (0, 1),      # (left_idx, right_idx)
    "normalize_db": None,       # None preserves exact convolved amplitudes; set e.g. -1.0 to peak-normalize
    "subtype": "PCM_24",        # Output WAV encoding: PCM_16, PCM_24, FLOAT
}


@dataclass
class SpeakerAssignment:
    """Resolved input partial, spatial location, and BRIR for one speaker."""

    speaker_index: int
    partial_label: str
    partial_audio: np.ndarray
    partial_sr: int
    target_location: Any
    matched_brir: BRIREntry
    match_error: float


def db_to_linear(db: float) -> float:
    return float(10.0 ** (db / 20.0))


def resample_audio(signal: np.ndarray, src_sr: int, dst_sr: int) -> np.ndarray:
    """Resample a 1D audio signal from src_sr to dst_sr while preserving signal amplitude."""
    arr = np.asarray(signal, dtype=np.float64)
    if src_sr == dst_sr:
        return arr
    return np.asarray(librosa.resample(arr, orig_sr=src_sr, target_sr=dst_sr), dtype=np.float64)


def resample_ir(ir: np.ndarray, src_sr: int, dst_sr: int) -> np.ndarray:
    """Resample an impulse response while preserving its discrete convolution passband gain."""
    arr = np.asarray(ir, dtype=np.float64)
    if src_sr == dst_sr:
        return arr
    return resample_audio(arr, src_sr, dst_sr) * (float(src_sr) / float(dst_sr))


def load_partial_files(
    partials_dir: str | Path | None = None,
    speaker_files: Sequence[str | Path] | None = None,
    target_sr: int | None = None,
) -> list[tuple[str, np.ndarray, int]]:
    """Load mono audio files for each speaker partial in natural harmonic order."""
    if speaker_files:
        paths = [Path(p) for p in speaker_files]
    elif partials_dir:
        d = Path(partials_dir)
        if not d.is_dir() and not d.is_absolute():
            alt = Path("partials") / d
            if alt.is_dir():
                d = alt
        if not d.is_dir():
            raise FileNotFoundError(f"Partials directory not found: {d}")
        paths = sorted(
            [p for p in d.iterdir() if p.is_file() and p.suffix.lower() in AUDIO_EXTENSIONS],
            key=lambda p: natural_sort_key(p.name),
        )
    else:
        raise ValueError("Either 'partials_dir' or 'speaker_files' must be provided.")

    if not paths:
        raise ValueError("No partial audio files found.")

    loaded: list[tuple[str, np.ndarray, int]] = []
    for p in paths:
        if not p.is_file():
            raise FileNotFoundError(f"Partial audio file not found: {p}")
        mono, sr = librosa.load(str(p), sr=target_sr, mono=True, dtype=np.float64)
        loaded.append((p.name, np.asarray(mono, dtype=np.float64), int(sr)))
    return loaded


def load_locations_array(source: str | Path | Sequence[Any]) -> list[Any]:
    """Load an array of speaker locations from a Python list or JSON string/file."""
    if isinstance(source, (list, tuple)):
        return list(source)

    text = str(source).strip()
    path = Path(text)
    if path.is_file():
        if path.suffix.lower() != ".json":
            raise ValueError(f"Unsupported locations file format (expected .json): {path}")
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, dict) and "locations" in data:
            return list(data["locations"])
        if isinstance(data, list):
            return data
        raise ValueError(f"JSON locations file '{path}' must be a list or contain 'locations'.")

    # Inline JSON array string
    try:
        parsed = json.loads(text)
        if isinstance(parsed, list):
            return parsed
    except json.JSONDecodeError as exc:
        raise ValueError(f"Could not parse --locations as file path or JSON array: {source!r}") from exc

    raise ValueError(f"--locations must decode to a JSON list, got: {source!r}")


def build_speaker_assignments(
    partials: list[tuple[str, np.ndarray, int]],
    locations: Sequence[Any],
    brir_set: BRIRSet,
    direct_by_index: bool = False,
) -> list[SpeakerAssignment]:
    """Pair each partial and speaker location with its matched BRIR entry."""
    if len(locations) != len(partials):
        raise ValueError(
            f"Speaker count mismatch: {len(partials)} partials loaded, "
            f"but {len(locations)} speaker locations provided."
        )
    if direct_by_index and len(brir_set) != len(partials):
        raise ValueError(
            f"BRIR file count mismatch: {len(partials)} partials vs {len(brir_set)} BRIR files."
        )

    assignments: list[SpeakerAssignment] = []
    for idx, ((label, audio, sr), loc) in enumerate(zip(partials, locations)):
        if direct_by_index:
            matched_entry, err = brir_set.entries[idx], 0.0
        else:
            matched_entry, err = brir_set.find_nearest(loc)
        assignments.append(
            SpeakerAssignment(
                speaker_index=idx,
                partial_label=label,
                partial_audio=audio,
                partial_sr=sr,
                target_location=loc,
                matched_brir=matched_entry,
                match_error=err,
            )
        )
    return assignments


def render_binaural_mix(
    assignments: Sequence[SpeakerAssignment],
    target_sr: int | None = None,
    normalize_db: float | None = None,
) -> tuple[np.ndarray, int, dict[str, Any]]:
    """Convolve each speaker's partial with its stereo BRIR and sum into a stereo mix.

    Each partial keeps its exact source-analysis amplitude without per-partial scaling.
    Returns (stereo_audio_Nx2, sample_rate, render_stats).
    """
    if not assignments:
        raise ValueError("Cannot render empty speaker assignment list.")

    # Choose sample rate: preserve BRIR SR by default so pinna/room HF cues stay intact
    resolved_sr = int(target_sr) if target_sr is not None else int(assignments[0].matched_brir.sample_rate)

    convolved_left: list[np.ndarray] = []
    convolved_right: list[np.ndarray] = []
    max_len = 0

    for item in assignments:
        partial = resample_audio(item.partial_audio, item.partial_sr, resolved_sr)

        ir_l, ir_r = item.matched_brir.load_ir()
        ir_l = resample_ir(ir_l, item.matched_brir.sample_rate, resolved_sr)
        ir_r = resample_ir(ir_r, item.matched_brir.sample_rate, resolved_sr)

        out_l = fftconvolve(partial, ir_l, mode="full")
        out_r = fftconvolve(partial, ir_r, mode="full")

        max_len = max(max_len, len(out_l), len(out_r))
        convolved_left.append(out_l)
        convolved_right.append(out_r)

    mix_l = np.zeros(max_len, dtype=np.float64)
    mix_r = np.zeros(max_len, dtype=np.float64)

    for out_l, out_r in zip(convolved_left, convolved_right):
        mix_l[: len(out_l)] += out_l
        mix_r[: len(out_r)] += out_r

    raw_peak = float(max(np.max(np.abs(mix_l)), np.max(np.abs(mix_r))))
    norm_factor = 1.0
    if normalize_db is not None and raw_peak > 0.0:
        target_peak = db_to_linear(float(normalize_db))
        norm_factor = target_peak / raw_peak
        mix_l *= norm_factor
        mix_r *= norm_factor

    final_peak = float(max(np.max(np.abs(mix_l)), np.max(np.abs(mix_r))))
    stereo = np.column_stack([mix_l, mix_r])

    stats = {
        "sample_rate": resolved_sr,
        "num_speakers": len(assignments),
        "num_samples": int(stereo.shape[0]),
        "duration_seconds": float(stereo.shape[0] / resolved_sr),
        "raw_peak_linear": raw_peak,
        "normalization_factor": norm_factor,
        "final_peak_linear": final_peak,
        "final_peak_dbfs": float(20.0 * np.log10(final_peak)) if final_peak > 0 else float("-inf"),
    }
    return stereo, resolved_sr, stats


def plot_speaker_array(
    assignments: Sequence[SpeakerAssignment],
    output_path: str | Path | None = None,
    show: bool = False,
) -> Path | None:
    """Plot the speaker array in top-down polar view and front azimuth-vs-elevation view."""
    import matplotlib
    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    target_az, target_el = [], []
    matched_az, matched_el = [], []
    labels = []

    for a in assignments:
        m_az = a.matched_brir.azimuth
        m_el = a.matched_brir.elevation
        if m_az is None or m_el is None:
            continue
        try:
            norm = _parse_location(a.target_location)
            t_az = norm.get("azimuth", m_az)
            t_el = norm.get("elevation", m_el)
        except ValueError:
            t_az, t_el = m_az, m_el

        # Wrap azimuths to [-180, 180] for front-view readability
        t_az_w = ((float(t_az) + 180.0) % 360.0) - 180.0
        m_az_w = ((float(m_az) + 180.0) % 360.0) - 180.0
        target_az.append(t_az_w)
        target_el.append(float(t_el))
        matched_az.append(m_az_w)
        matched_el.append(float(m_el))
        labels.append(f"{a.speaker_index + 1}")

    if not matched_az:
        raise ValueError("No spatial coordinates available to plot.")

    fig = plt.figure(figsize=(12, 5.5))
    colors = plt.cm.viridis(np.linspace(0.05, 0.95, len(matched_az)))

    # 1. Top-down polar view (0 deg = front/top, +90 deg = left)
    ax_polar = fig.add_subplot(1, 2, 1, projection="polar")
    ax_polar.set_theta_zero_location("N")
    ax_polar.set_theta_direction(1)
    t_rad = np.radians(target_az)
    m_rad = np.radians(matched_az)
    t_r = np.cos(np.radians(target_el))
    m_r = np.cos(np.radians(matched_el))

    for idx in range(len(matched_az)):
        if abs(target_az[idx] - matched_az[idx]) > 0.1 or abs(target_el[idx] - matched_el[idx]) > 0.1:
            ax_polar.plot([t_rad[idx], m_rad[idx]], [t_r[idx], m_r[idx]], "--", color="gray", lw=0.8, alpha=0.6)
        ax_polar.scatter(t_rad[idx], t_r[idx], facecolors="none", edgecolors=colors[idx], s=70, linewidths=1.2)
        ax_polar.scatter(m_rad[idx], m_r[idx], color=colors[idx], s=40, zorder=3)
        ax_polar.text(m_rad[idx], m_r[idx] + 0.06, labels[idx], fontsize=7, ha="center", va="center")

    ax_polar.set_ylim(0, 1.18)
    ax_polar.set_rticks([0.5, 1.0])
    ax_polar.set_yticklabels(["el=60°", "el=0°"], fontsize=7)
    ax_polar.set_title("Top-Down View (0°=Front, +90°=Left)")

    # 2. Front azimuth vs elevation view (+az Left on left, -az Right on right)
    ax_front = fig.add_subplot(1, 2, 2)
    for idx in range(len(matched_az)):
        if abs(target_az[idx] - matched_az[idx]) > 0.1 or abs(target_el[idx] - matched_el[idx]) > 0.1:
            ax_front.plot([target_az[idx], matched_az[idx]], [target_el[idx], matched_el[idx]], "--", color="gray", lw=0.8, alpha=0.6)
        ax_front.scatter(
            target_az[idx], target_el[idx], facecolors="none", edgecolors=colors[idx], s=90, linewidths=1.4,
            label="Target speaker" if idx == 0 else None,
        )
        ax_front.scatter(
            matched_az[idx], matched_el[idx], color=colors[idx], s=45, zorder=3,
            label="Matched BRIR" if idx == 0 else None,
        )
        ax_front.annotate(labels[idx], (target_az[idx], target_el[idx]), textcoords="offset points", xytext=(0, 6), ha="center", fontsize=7)

    ax_front.invert_xaxis()
    ax_front.grid(True, linestyle=":", alpha=0.5)
    ax_front.set_xlabel("Azimuth (deg)  [+ Left  |  - Right]")
    ax_front.set_ylabel("Elevation (deg)")
    ax_front.set_title("Front View (Target vs Matched BRIR)")
    ax_front.legend(loc="best", fontsize=8)

    fig.suptitle(f"Speaker Array Layout ({len(matched_az)} speakers)", fontsize=12)
    fig.tight_layout()

    saved_path: Path | None = None
    if output_path is not None:
        saved_path = Path(output_path)
        saved_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(str(saved_path), dpi=150)
    if show:
        plt.show()
    plt.close(fig)
    return saved_path


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Simulate a 24-speaker room binaurally by convolving each partial with a BRIR."
    )
    parser.add_argument("--config", type=str, default=None, help="Optional JSON config file for layout & render settings.")
    parser.add_argument("--partials-dir", type=str, default=None, help="Directory containing partial WAV files.")
    parser.add_argument("--speaker-files", nargs="+", default=None, help="Explicit list of partial WAV files (one per speaker).")

    parser.add_argument("--brir-set", type=str, default=None, help="Path to BRIR JSON manifest file (or directory containing manifest.json / locations.json).")
    parser.add_argument("--brir-files", nargs="+", default=None, help="Explicit list of 24 BRIR files (one per speaker) instead of --brir-set.")
    parser.add_argument("--locations", type=str, default=None, help="Array of speaker locations (JSON array string or .json file).")
    parser.add_argument("--ir-channels", type=int, nargs=2, default=None, metavar=("L", "R"), help="Receiver channel indices in BRIR (default: 0 1).")

    parser.add_argument("--output", "-o", type=str, default=None, help="Output stereo binaural WAV path.")
    parser.add_argument("--sr", type=int, default=None, help="Target sample rate (Hz). Defaults to BRIR sample rate.")
    parser.add_argument("--normalize-db", type=float, default=None, help="Optional: peak-normalize final stereo mix to this dBFS (disabled by default to preserve exact levels).")
    parser.add_argument("--subtype", type=str, default=None, choices=["PCM_16", "PCM_24", "FLOAT"], help="Output WAV sample format.")
    parser.add_argument("--list-brirs", action="store_true", help="List locations in the loaded BRIR set and exit.")
    parser.add_argument("--report", type=str, default=None, help="JSON report path (defaults to reports/<layout_name>_report.json).")
    parser.add_argument("--plot", nargs="?", const="AUTO", default=None, help="Save speaker layout plot PNG (defaults to reports/<layout_name>_layout.png when flag is passed).")
    return parser.parse_args(argv)


def _resolve_path_maybe_relative(raw_path: str, base_dir: Path) -> str:
    p = Path(raw_path)
    if p.is_absolute() or p.exists():
        return str(p)
    candidate = (base_dir / p).resolve()
    return str(candidate) if candidate.exists() else raw_path


def _resolve_run_config(args: argparse.Namespace) -> dict[str, Any]:
    cfg: dict[str, Any] = dict(DEFAULT_CONFIG)
    cfg["locations"] = list(DEFAULT_SPEAKER_LOCATIONS)
    cfg["speaker_files"] = None
    cfg["brir_files"] = None
    cfg["_locations_explicit"] = False

    if args.config:
        cfg_path = Path(args.config)
        with open(cfg_path, "r", encoding="utf-8") as f:
            user_cfg = json.load(f)
        base_dir = cfg_path.parent

        # Support structured "speakers" list: [{"partial": ..., "location": ..., "brir": ...}]
        if "speakers" in user_cfg and isinstance(user_cfg["speakers"], list):
            spk_list = user_cfg["speakers"]
            if spk_list and all("location" in s for s in spk_list):
                cfg["locations"] = [s["location"] for s in spk_list]
                cfg["_locations_explicit"] = True
            if spk_list and all(("partial" in s or "file" in s) for s in spk_list):
                cfg["speaker_files"] = [
                    _resolve_path_maybe_relative(str(s.get("partial", s.get("file"))), base_dir)
                    for s in spk_list
                ]
            if spk_list and all("brir" in s for s in spk_list):
                cfg["brir_files"] = [
                    _resolve_path_maybe_relative(str(s["brir"]), base_dir) for s in spk_list
                ]

        if "locations" in user_cfg and user_cfg["locations"] is not None:
            cfg["_locations_explicit"] = True

        for key in (
            "partials_dir",
            "speaker_files",
            "brir_set",
            "brir_files",
            "locations",
            "output",
            "target_sr",
            "ir_channels",
            "normalize_db",
            "subtype",
        ):
            if key in user_cfg and user_cfg[key] is not None:
                cfg[key] = user_cfg[key]

    # CLI overrides take precedence over config file and DEFAULT_CONFIG
    if args.partials_dir is not None:
        cfg["partials_dir"] = args.partials_dir
        cfg["speaker_files"] = None
    if args.speaker_files is not None:
        cfg["speaker_files"] = list(args.speaker_files)
    if args.brir_set is not None:
        cfg["brir_set"] = args.brir_set
    if args.brir_files is not None:
        cfg["brir_files"] = list(args.brir_files)
    if args.locations is not None:
        cfg["locations"] = load_locations_array(args.locations)
        cfg["_locations_explicit"] = True
    if args.ir_channels is not None:
        cfg["ir_channels"] = tuple(args.ir_channels)
    if args.output is not None:
        cfg["output"] = args.output
    if args.sr is not None:
        cfg["target_sr"] = args.sr
    if args.normalize_db is not None:
        cfg["normalize_db"] = args.normalize_db
    if args.subtype is not None:
        cfg["subtype"] = args.subtype

    return cfg


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    cfg = _resolve_run_config(args)
    ir_channels = (int(cfg["ir_channels"][0]), int(cfg["ir_channels"][1]))

    # 1. Load BRIR Set or explicit per-speaker BRIR file list
    if cfg["brir_files"]:
        brir_set = BRIRSet.from_file_list(
            cfg["brir_files"],
            locations=cfg["locations"] if cfg["_locations_explicit"] and len(cfg["locations"]) == len(cfg["brir_files"]) else None,
            ir_channels=ir_channels,
        )
        # Explicit 1-to-1 --brir-files maps directly by speaker index
        direct_by_index = True
    elif cfg["brir_set"]:
        brir_set = BRIRSet.load(cfg["brir_set"], ir_channels=ir_channels)
        direct_by_index = False
    else:
        raise SystemExit(
            "Error: Specify a BRIR dataset via --brir-set <manifest.json|dir> "
            "or --brir-files <file1.wav ...>."
        )

    print(f"Loaded BRIR set ({brir_set.format_name}): {len(brir_set)} entries from {brir_set.source_path}")

    if args.list_brirs:
        for line in brir_set.list_summary():
            print(line)
        return 0

    # 2. Load partials (from WAV folder or explicit file list)
    resolved_load_sr = int(cfg["target_sr"]) if cfg["target_sr"] is not None else int(brir_set.entries[0].sample_rate)
    partials = load_partial_files(
        partials_dir=cfg["partials_dir"],
        speaker_files=cfg["speaker_files"],
        target_sr=resolved_load_sr,
    )

    # 3. Map each speaker location + partial to its BRIR
    locations = cfg["locations"]
    assignments = build_speaker_assignments(
        partials=partials,
        locations=locations,
        brir_set=brir_set,
        direct_by_index=direct_by_index,
    )

    print("\nSpeaker -> Partial -> BRIR Mapping:")
    for item in assignments:
        print(
            f"  Spk {item.speaker_index + 1:02d} | {item.partial_label:28s} | "
            f"target={item.target_location} -> {item.matched_brir.format_location()} "
            f"(err={item.match_error:.2f} deg) [{item.matched_brir.source}]"
        )

    out_path = Path(cfg["output"])
    if out_path.parent == Path("."):
        out_path = Path("brir_renderings") / out_path.name
    if args.config:
        layout_name = Path(args.config).stem
    elif args.locations and Path(args.locations).is_file():
        layout_name = Path(args.locations).stem
    else:
        layout_name = out_path.stem

    if args.plot is not None:
        plot_path = Path("reports") / f"{layout_name}_layout.png" if args.plot == "AUTO" else Path(args.plot)
        plot_speaker_array(assignments, output_path=plot_path)
        print(f"\nSaved speaker layout plot: {plot_path}")

    # 4. Offline convolution & sum
    stereo, out_sr, stats = render_binaural_mix(
        assignments=assignments,
        target_sr=cfg["target_sr"],
        normalize_db=cfg["normalize_db"],
    )

    # 5. Export output stereo WAV
    if stats["final_peak_linear"] > 1.0 and cfg["subtype"] != "FLOAT":
        print(
            f"Warning: Output peak ({stats['final_peak_dbfs']:.2f} dBFS) exceeds 0 dBFS and will clip "
            f"in {cfg['subtype']}. Use --subtype FLOAT or --normalize-db -1.0 to avoid clipping."
        )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out_path), stereo, out_sr, subtype=cfg["subtype"])

    print(
        f"\nWrote binaural audio: {out_path} "
        f"({stats['duration_seconds']:.3f}s, {out_sr} Hz, {cfg['subtype']}, "
        f"peak={stats['final_peak_dbfs']:.2f} dBFS)"
    )

    report_path = Path(args.report) if args.report is not None else Path("reports") / f"{layout_name}_report.json"

    report_data = {
        "output": str(out_path),
        "stats": stats,
        "brir_set": {"source": brir_set.source_path, "format": brir_set.format_name, "count": len(brir_set)},
        "speakers": [
            {
                "speaker_index": a.speaker_index,
                "partial": a.partial_label,
                "target_location": a.target_location,
                "matched_brir": {
                    "index": a.matched_brir.index,
                    "label": a.matched_brir.label,
                    "azimuth": a.matched_brir.azimuth,
                    "elevation": a.matched_brir.elevation,
                    "radius": a.matched_brir.radius,
                    "source": a.matched_brir.source,
                },
                "match_error": a.match_error,
            }
            for a in assignments
        ],
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report_data, f, indent=2)
    print(f"Wrote render report: {report_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
