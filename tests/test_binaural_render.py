"""Tests for brir_loader.py and binaural_render.py."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import soundfile as sf

from brir.binaural_render import (
    build_speaker_assignments,
    load_partial_files,
    main as cli_main,
    render_binaural_mix,
)
from brir.brir_loader import BRIRSet, angular_distance_deg


REPO_ROOT = Path(__file__).resolve().parent.parent


def _make_synthetic_brir(az_deg: float, el_deg: float, sr: int = 48000, length: int = 2048) -> tuple[np.ndarray, np.ndarray]:
    """Generate a synthetic stereo BRIR with ITD, ILD, and exponential tail."""
    az_rad = np.radians(az_deg)
    pan = float(np.sin(az_rad) * np.cos(np.radians(el_deg)))
    itd_samples = int(round(abs(pan) * 0.00065 * sr))

    delay_l = 10 + (0 if pan >= 0 else itd_samples)
    delay_r = 10 + (itd_samples if pan >= 0 else 0)
    gain_l = 0.6 + 0.35 * pan
    gain_r = 0.6 - 0.35 * pan

    ir_l = np.zeros(length, dtype=np.float64)
    ir_r = np.zeros(length, dtype=np.float64)
    ir_l[delay_l] = gain_l
    ir_r[delay_r] = gain_r

    rng = np.random.default_rng(seed=int(round((az_deg % 360) * 100 + el_deg + 1000)))
    tail_start = 120
    t_tail = np.arange(length - tail_start) / sr
    decay = np.exp(-t_tail / 0.015) * 0.05
    ir_l[tail_start:] += rng.standard_normal(len(t_tail)) * decay
    ir_r[tail_start:] += rng.standard_normal(len(t_tail)) * decay
    return ir_l, ir_r


def _write_json_brir_set(dir_path: Path, coords: list[tuple[float, float]], sr: int = 48000, ir_len: int = 2048) -> Path:
    dir_path.mkdir(parents=True, exist_ok=True)
    manifest = []
    for idx, (az, el) in enumerate(coords):
        ir_l, ir_r = _make_synthetic_brir(az, el, sr=sr, length=ir_len)
        fname = f"brir_{idx:03d}.wav"
        sf.write(str(dir_path / fname), np.column_stack([ir_l, ir_r]), sr, subtype="FLOAT")
        manifest.append({"location": [az, el], "file": fname})
    manifest_path = dir_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest_path


def test_angular_distance_wraparound():
    assert angular_distance_deg(-30, 0, 330, 0) < 1e-9
    assert abs(angular_distance_deg(0, 0, 90, 0) - 90.0) < 1e-9
    assert angular_distance_deg(0, 90, 180, 90) < 1e-9


def test_manifest_json_loading(tmp_path: Path):
    brir_dir = tmp_path / "json_brirs"
    brir_dir.mkdir()
    l, r = _make_synthetic_brir(20, -10, sr=44100, length=256)
    sf.write(str(brir_dir / "spk_a.wav"), np.column_stack([l, r]), 44100, subtype="FLOAT")
    l2, r2 = _make_synthetic_brir(-45, 15, sr=44100, length=256)
    sf.write(str(brir_dir / "spk_b.wav"), np.column_stack([l2, r2]), 44100, subtype="FLOAT")

    manifest = [
        {"label": "front_left_low", "azimuth": 20, "elevation": -10, "file": "spk_a.wav"},
        {"label": "right_high", "location": [-45, 15], "file": "spk_b.wav"},
    ]
    (brir_dir / "locations.json").write_text(json.dumps(manifest), encoding="utf-8")

    bset = BRIRSet.load(brir_dir)
    assert len(bset) == 2

    entry_by_label, err_label = bset.find_nearest("front_left_low")
    assert err_label == 0.0
    assert entry_by_label.azimuth == 20.0

    # Wrapped azimuth 315 == -45
    entry_by_coord, err_coord = bset.find_nearest((315, 15))
    assert err_coord < 1e-6
    assert entry_by_coord.label == "right_high"


def test_convolution_preserves_itd_ild_and_normalization(tmp_path: Path):
    ir_l = np.zeros(64, dtype=np.float64)
    ir_r = np.zeros(64, dtype=np.float64)
    ir_l[3] = 0.8
    ir_r[11] = 0.2
    brir_path = tmp_path / "exact_brir.wav"
    sf.write(str(brir_path), np.column_stack([ir_l, ir_r]), 44100, subtype="FLOAT")

    dry = np.zeros(100, dtype=np.float64)
    dry[0] = 1.0
    dry_path = tmp_path / "impulse.wav"
    sf.write(str(dry_path), dry, 44100, subtype="FLOAT")

    bset = BRIRSet.from_file_list([brir_path], locations=[(0, 0)])
    partials = load_partial_files(speaker_files=[dry_path])
    assignments = build_speaker_assignments(partials, [(0, 0)], bset)

    # Default (normalize_db=None): exact raw amplitudes preserved
    stereo_raw, sr, stats_raw = render_binaural_mix(assignments)
    assert sr == 44100
    assert len(stereo_raw) == 100 + 64 - 1
    assert np.argmax(np.abs(stereo_raw[:, 0])) == 3
    assert np.argmax(np.abs(stereo_raw[:, 1])) == 11
    assert np.isclose(stereo_raw[3, 0], 0.8, atol=1e-6)
    assert np.isclose(stereo_raw[11, 1], 0.2, atol=1e-6)
    assert stats_raw["normalization_factor"] == 1.0

    # Optional explicit peak normalization preserves ILD ratio
    stereo, sr, stats = render_binaural_mix(assignments, normalize_db=-1.0)
    assert np.isclose(stereo[3, 0] / stereo[11, 1], 4.0, rtol=1e-5)
    assert np.isclose(stats["final_peak_dbfs"], -1.0, atol=1e-4)


def test_per_partial_relative_amplitudes_unchanged(tmp_path: Path):
    """Verify two partials with a 10:1 amplitude ratio keep that exact 10:1 ratio after convolution."""
    ir = np.zeros(64, dtype=np.float64)
    ir[0] = 1.0
    brir_path = tmp_path / "unity_brir.wav"
    sf.write(str(brir_path), np.column_stack([ir, ir]), 44100, subtype="FLOAT")

    t = np.arange(0, 0.1, 1.0 / 44100)
    p1 = 0.5 * np.sin(2.0 * np.pi * 200.0 * t)
    p2 = 0.05 * np.sin(2.0 * np.pi * 1000.0 * t)
    p1_path = tmp_path / "p1.wav"
    p2_path = tmp_path / "p2.wav"
    sf.write(str(p1_path), p1, 44100, subtype="FLOAT")
    sf.write(str(p2_path), p2, 44100, subtype="FLOAT")

    bset = BRIRSet.from_file_list([brir_path], locations=[(0, 0)])
    partials = load_partial_files(speaker_files=[p1_path, p2_path])
    assignments = build_speaker_assignments(partials, [(0, 0), (0, 0)], bset)
    stereo, _, stats = render_binaural_mix(assignments)

    assert stats["normalization_factor"] == 1.0
    assert np.allclose(stereo[: len(t), 0], p1 + p2, atol=1e-6)
    assert np.allclose(stereo[: len(t), 1], p1 + p2, atol=1e-6)


def test_clarinet_partials_24_speakers_end_to_end(tmp_path: Path):
    clarinet_dir = REPO_ROOT / "partials" / "clarinet_partials"
    partials = load_partial_files(partials_dir=clarinet_dir)
    assert len(partials) == 24
    assert partials[0][0].startswith("harmonic_01_")
    assert partials[-1][0].startswith("harmonic_24_")

    coords = [
        (float(az), float(el))
        for el in (-30.0, -17.9, 0.0, 30.0)
        for az in range(-180, 180, 15)
    ]
    manifest_path = _write_json_brir_set(tmp_path / "room_48k", coords, sr=48000, ir_len=2400)

    out_wav = tmp_path / "clarinet_wall_binaural.wav"
    report_json = tmp_path / "render_report.json"

    exit_code = cli_main([
        "--brir-set", str(manifest_path),
        "--config", str(REPO_ROOT / "speaker_layouts" / "clarinet_24_wall.json"),
        "--output", str(out_wav),
        "--report", str(report_json),
        "--normalize-db", "-1.0",
    ])
    assert exit_code == 0
    assert out_wav.is_file()
    assert report_json.is_file()

    audio, sr = sf.read(str(out_wav), dtype="float64")
    assert sr == 48000
    assert audio.ndim == 2 and audio.shape[1] == 2
    assert np.all(np.isfinite(audio))
    assert audio.shape[0] > 8 * 48000
    peak_dbfs = 20.0 * np.log10(np.max(np.abs(audio)))
    assert np.isclose(peak_dbfs, -1.0, atol=0.05)

    report = json.loads(report_json.read_text(encoding="utf-8"))
    assert report["stats"]["num_speakers"] == 24
    assert len(report["speakers"]) == 24
    assert report["speakers"][0]["partial"].startswith("harmonic_01_")
    assert report["speakers"][23]["partial"].startswith("harmonic_24_")
    assert all(s["match_error"] <= 7.6 for s in report["speakers"])


def test_explicit_brir_files(tmp_path: Path):
    clarinet_dir = REPO_ROOT / "partials" / "clarinet_partials"
    brir_files = []
    for i in range(24):
        l, r = _make_synthetic_brir(i * 15.0, 0.0, sr=44100, length=512)
        fp = tmp_path / f"spk_{i + 1:02d}.wav"
        sf.write(str(fp), np.column_stack([l, r]), 44100, subtype="FLOAT")
        brir_files.append(str(fp))

    out_wav = tmp_path / "clarinet_explicit_brirs.wav"
    exit_code = cli_main([
        "--partials-dir", str(clarinet_dir),
        "--brir-files", *brir_files,
        "--output", str(out_wav),
        "--subtype", "FLOAT",
        "--report", str(tmp_path / "explicit_report.json"),
    ])
    assert exit_code == 0
    audio, sr = sf.read(str(out_wav), dtype="float64")
    assert sr == 44100
    assert audio.shape == (352800 + 512 - 1, 2)
    assert np.all(np.isfinite(audio))


def test_default_report_uses_layout_name(tmp_path: Path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    brir_dir = tmp_path / "brirs"
    manifest_path = _write_json_brir_set(brir_dir, [(float(i * 15), 0.0) for i in range(24)], sr=44100, ir_len=256)

    exit_code = cli_main([
        "--brir-set", str(manifest_path),
        "--partials-dir", str(REPO_ROOT / "partials" / "clarinet_partials"),
        "--config", str(REPO_ROOT / "speaker_layouts" / "clarinet_24_ring.json"),
        "--output", "out.wav",
        "--plot",
    ])
    assert exit_code == 0
    assert (tmp_path / "brir_renderings" / "out.wav").is_file()
    expected_report = tmp_path / "reports" / "clarinet_24_ring_report.json"
    expected_plot = tmp_path / "reports" / "clarinet_24_ring_layout.png"
    assert expected_report.is_file()
    assert expected_plot.is_file() and expected_plot.stat().st_size > 0
