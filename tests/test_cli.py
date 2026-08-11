"""End-to-end CLI behaviour. WAV only, so these run without ffmpeg installed."""

from __future__ import annotations

import json

import pytest

from avsync.audio import read_wav, write_wav
from avsync.cli import main
from avsync.sample import generate_pair
from avsync.verdict import DEFAULT_FPS, normalize_fps

TRUE_OFFSET_MS = 120.0


@pytest.fixture
def sample_files(tmp_path):
    """A WAV pair on disk with sample_b lagging sample_a by 120 ms."""
    pair = generate_pair(offset_ms=TRUE_OFFSET_MS, duration=6.0)
    first = tmp_path / "a.wav"
    second = tmp_path / "b.wav"
    write_wav(first, pair.samples1, pair.sample_rate1)
    write_wav(second, pair.samples2, pair.sample_rate2)
    return first, second, pair.true_offset_ms


def test_detect_prints_offset_frames_correlation_and_verdict(sample_files, capsys):
    first, second, truth = sample_files
    assert main(["detect", str(first), str(second), "--fps", "30"]) == 0

    lines = capsys.readouterr().out.splitlines()
    assert lines[0].startswith("offset :")
    assert f"({second.name} lags {first.name})" in lines[0]
    assert "frames :" in lines[1] and "@ 30.00 fps" in lines[1]
    assert lines[2].startswith("peak correlation :")
    assert lines[3].startswith("verdict: CRITICAL")

    reported = float(lines[0].split(":")[1].strip().split()[0])
    assert abs(reported - truth) <= 1.0


def test_detect_json_is_machine_readable(sample_files, capsys):
    first, second, truth = sample_files
    assert main(["detect", str(first), str(second), "--fps", "30", "--json"]) == 0

    payload = json.loads(capsys.readouterr().out)
    assert payload["offset_ms"] == pytest.approx(truth, abs=1.0)
    assert payload["offset_frames"] == pytest.approx(truth * 30.0 / 1000.0, abs=0.03)
    assert payload["fps"] == 30.0
    assert payload["fps_source"] == "--fps option"
    assert payload["verdict"] == "CRITICAL"
    assert payload["relation"] == f"{second.name} lags {first.name}"
    assert payload["thresholds"] == {"ok_frames": 1.0, "minor_frames": 3.0}


def test_detect_reverses_the_wording_when_file2_leads(sample_files, capsys):
    first, second, _ = sample_files
    assert main(["detect", str(second), str(first), "--fps", "30"]) == 0
    out = capsys.readouterr().out
    assert f"({first.name} leads {second.name})" in out
    assert "offset : -1" in out  # negative, around -120 ms


def test_audio_only_input_falls_back_to_the_default_fps(sample_files, capsys):
    """WAV files have no frame rate of their own, hence --fps and its default."""
    first, second, _ = sample_files
    assert main(["detect", str(first), str(second), "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["fps"] == pytest.approx(normalize_fps(DEFAULT_FPS), abs=1e-6)
    assert payload["fps_source"] == "default"


def test_custom_thresholds_change_the_verdict(sample_files, capsys):
    first, second, _ = sample_files
    assert main(["detect", str(first), str(second), "--fps", "30",
                 "--ok-frames", "5", "--minor-frames", "10", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["verdict"] == "OK"


@pytest.mark.parametrize(
    ("fail_on", "expected_code"),
    [("never", 0), ("minor", 1), ("critical", 1)],
)
def test_fail_on_controls_the_exit_code(sample_files, fail_on, expected_code, capsys):
    first, second, _ = sample_files
    code = main(["detect", str(first), str(second), "--fps", "30", "--fail-on", fail_on])
    capsys.readouterr()
    assert code == expected_code


def test_missing_file_reports_a_message_not_a_traceback(tmp_path, capsys):
    code = main(["detect", str(tmp_path / "missing.wav"), str(tmp_path / "also_missing.wav")])
    captured = capsys.readouterr()
    assert code == 2
    assert captured.err.startswith("error:")
    assert "Traceback" not in captured.err


def test_generate_sample_writes_a_pair_that_detect_can_measure(tmp_path, capsys):
    out_dir = tmp_path / "sample"
    assert main(["generate-sample", "--out-dir", str(out_dir),
                 "--offset-ms", "-80", "--duration", "5", "--no-video"]) == 0
    capsys.readouterr()

    info = json.loads((out_dir / "sample_info.json").read_text(encoding="utf-8"))
    assert info["true_offset_ms"] == pytest.approx(-80.0, abs=0.05)

    samples, rate = read_wav(out_dir / "sample_a.wav")
    assert rate == 48000 and samples.size == pytest.approx(5 * 48000, rel=0.01)

    assert main(["detect", str(out_dir / "sample_a.wav"), str(out_dir / "sample_b.wav"),
                 "--fps", "30", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["offset_ms"] == pytest.approx(info["true_offset_ms"], abs=1.0)
    assert payload["verdict"] == "MINOR"  # -80 ms is 2.4 frames at 30 fps


def test_visualize_writes_a_png(sample_files, tmp_path, capsys):
    first, second, _ = sample_files
    target = tmp_path / "report" / "result.png"
    assert main(["visualize", str(first), str(second), "--out", str(target), "--fps", "30"]) == 0
    capsys.readouterr()
    assert target.exists()
    assert target.stat().st_size > 10_000
    assert target.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def test_help_documents_the_sign_convention(capsys):
    with pytest.raises(SystemExit):
        main(["detect", "--help"])
    out = capsys.readouterr().out
    assert "file2 lags file1" in out
    assert "file2 leads file1" in out
