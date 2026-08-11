"""Threshold judgement and frame-rate handling (specification case 7)."""

from __future__ import annotations

import pytest

from avsync.verdict import (
    DEFAULT_MINOR_FRAMES,
    DEFAULT_OK_FRAMES,
    Verdict,
    classify,
    ms_to_frames,
    normalize_fps,
    threshold_note,
)

FPS_30 = 30.0
FRAME_MS_30 = 1000.0 / 30.0  # 33.333... ms


@pytest.mark.parametrize(
    ("offset_ms", "expected"),
    [
        (0.0, Verdict.OK),
        (10.0, Verdict.OK),
        (-10.0, Verdict.OK),
        (FRAME_MS_30 - 0.1, Verdict.OK),          # just under 1 frame
        (FRAME_MS_30, Verdict.MINOR),             # exactly 1 frame -> MINOR
        (-FRAME_MS_30, Verdict.MINOR),            # the rule is symmetric
        (FRAME_MS_30 * 2, Verdict.MINOR),
        (FRAME_MS_30 * 3, Verdict.MINOR),         # exactly 3 frames -> still MINOR
        (FRAME_MS_30 * 3 + 0.1, Verdict.CRITICAL),  # just over 3 frames
        (-(FRAME_MS_30 * 3 + 0.1), Verdict.CRITICAL),
        (500.0, Verdict.CRITICAL),
    ],
)
def test_threshold_boundaries_at_30fps(offset_ms, expected):
    assert classify(offset_ms, FPS_30) is expected


def test_boundaries_scale_with_frame_rate():
    """40 ms is under one frame at 24 fps but over one frame at 60 fps."""
    assert classify(40.0, 24.0) is Verdict.OK
    assert classify(40.0, 60.0) is Verdict.MINOR


def test_custom_thresholds_override_the_defaults():
    assert classify(50.0, FPS_30) is Verdict.MINOR
    assert classify(50.0, FPS_30, ok_frames=2.0, minor_frames=4.0) is Verdict.OK
    assert classify(50.0, FPS_30, ok_frames=0.5, minor_frames=1.0) is Verdict.CRITICAL


def test_ms_to_frames_conversion():
    assert ms_to_frames(1000.0, 30.0) == pytest.approx(30.0)
    assert ms_to_frames(-100.0, 30.0) == pytest.approx(-3.0)
    assert ms_to_frames(120.0, 30.0) == pytest.approx(3.6)


@pytest.mark.parametrize(
    ("given", "expected"),
    [
        (29.97, 30000 / 1001),
        (29.970030, 30000 / 1001),
        (59.94, 60000 / 1001),
        (23.98, 24000 / 1001),
        (23.976, 24000 / 1001),
        (30.0, 30.0),      # integer rates are left alone
        (25.0, 25.0),
        (24.0, 24.0),
        (50.0, 50.0),
    ],
)
def test_ntsc_rates_snap_to_exact_rationals(given, expected):
    assert normalize_fps(given) == pytest.approx(expected, abs=1e-9)


def test_normalize_fps_rejects_non_positive_values():
    with pytest.raises(ValueError):
        normalize_fps(0.0)
    with pytest.raises(ValueError):
        normalize_fps(-30.0)


def test_29_97_is_treated_as_a_real_time_rate_not_a_drop_frame_clock():
    """One frame at 29.97 lasts 1001/30000 s; drop-frame labelling changes nothing."""
    one_frame_ms = 1000.0 / normalize_fps(29.97)
    assert one_frame_ms == pytest.approx(1001.0 / 30.0, abs=1e-9)  # 33.3667 ms
    assert classify(33.0, normalize_fps(29.97)) is Verdict.OK
    assert classify(34.0, normalize_fps(29.97)) is Verdict.MINOR


def test_threshold_note_describes_the_rule_that_fired():
    assert threshold_note(Verdict.OK, DEFAULT_OK_FRAMES, DEFAULT_MINOR_FRAMES) == "threshold: <1 frames"
    assert threshold_note(Verdict.MINOR, DEFAULT_OK_FRAMES, DEFAULT_MINOR_FRAMES) == "threshold: 1-3 frames"
    assert threshold_note(Verdict.CRITICAL, DEFAULT_OK_FRAMES, DEFAULT_MINOR_FRAMES) == "threshold: >3 frames"


def test_verdict_labels_are_available_in_both_languages():
    assert Verdict.CRITICAL.label == "CRITICAL"
    assert Verdict.CRITICAL.label_ja == "要修正"
