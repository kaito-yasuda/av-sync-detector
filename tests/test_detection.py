"""Offset estimation accuracy, covering the cases required by the specification."""

from __future__ import annotations

import time

import numpy as np
import pytest

from avsync import AvsyncError
from avsync.sample import MASTER_SR, generate_pair, synthesize_master
from avsync.sync import cross_correlate, detect_offset, parabolic_peak, resample_to

from conftest import TOLERANCE_MS, add_noise, cut_pair

DURATION_S = 8.0


# --- case 1: no offset ------------------------------------------------------

def test_zero_offset_is_detected_as_zero(master):
    take1, take2, truth = cut_pair(master, 0.0, DURATION_S)
    result = detect_offset(take1, MASTER_SR, take2, MASTER_SR)
    assert truth == 0.0
    assert abs(result.offset_ms) <= TOLERANCE_MS
    assert result.peak_correlation > 0.99


# --- cases 2 and 3: positive and negative offsets, i.e. the sign convention ---

@pytest.mark.parametrize("offset_ms", [120.0, -80.0, 33.4, -250.0, 7.5])
def test_offset_is_recovered_within_tolerance(master, offset_ms):
    take1, take2, truth = cut_pair(master, offset_ms, DURATION_S)
    result = detect_offset(take1, MASTER_SR, take2, MASTER_SR)
    assert abs(result.offset_ms - truth) <= TOLERANCE_MS


def test_positive_offset_means_file2_lags_file1(master):
    """+120 ms must mean 'file2 arrives later', not the other way round."""
    take1, take2, truth = cut_pair(master, 120.0, DURATION_S)
    result = detect_offset(take1, MASTER_SR, take2, MASTER_SR)
    assert result.offset_ms > 0
    assert abs(result.offset_ms - truth) <= TOLERANCE_MS


def test_negative_offset_means_file2_leads_file1(master):
    take1, take2, truth = cut_pair(master, -80.0, DURATION_S)
    result = detect_offset(take1, MASTER_SR, take2, MASTER_SR)
    assert result.offset_ms < 0
    assert abs(result.offset_ms - truth) <= TOLERANCE_MS


def test_swapping_the_inputs_flips_the_sign(master):
    """detect(a, b) and detect(b, a) must be mirror images of each other."""
    take1, take2, _ = cut_pair(master, 120.0, DURATION_S)
    forward = detect_offset(take1, MASTER_SR, take2, MASTER_SR)
    backward = detect_offset(take2, MASTER_SR, take1, MASTER_SR)
    assert forward.offset_ms == pytest.approx(-backward.offset_ms, abs=TOLERANCE_MS)


def test_shifting_file2_by_minus_offset_aligns_the_pair(master):
    """The documented correction ('shift file2 by -offset') must actually work."""
    take1, take2, _ = cut_pair(master, 120.0, DURATION_S)
    result = detect_offset(take1, MASTER_SR, take2, MASTER_SR)

    shift = int(round(result.offset_ms * MASTER_SR / 1000.0))
    corrected = take2[shift:]
    length = min(take1.size, corrected.size)
    residual = detect_offset(take1[:length], MASTER_SR, corrected[:length], MASTER_SR)
    assert abs(residual.offset_ms) <= TOLERANCE_MS


# --- case 4: noisy material -------------------------------------------------

@pytest.mark.parametrize("offset_ms", [120.0, -80.0])
def test_offset_survives_10db_snr_noise(master, offset_ms):
    take1, take2, truth = cut_pair(master, offset_ms, DURATION_S)
    noisy1 = add_noise(take1, 10.0, seed=11)
    noisy2 = add_noise(take2, 10.0, seed=22)  # independent noise on each rig
    result = detect_offset(noisy1, MASTER_SR, noisy2, MASTER_SR)
    assert abs(result.offset_ms - truth) <= TOLERANCE_MS


# --- case 5: mismatched sample rates ---------------------------------------

def test_mismatched_sample_rates_44100_and_48000(master):
    take1, take2, truth = cut_pair(master, 120.0, DURATION_S)
    at_48k = take1
    at_44k = resample_to(take2, MASTER_SR, 44100)
    result = detect_offset(at_48k, 48000, at_44k, 44100)
    assert abs(result.offset_ms - truth) <= TOLERANCE_MS


def test_generated_sample_pair_round_trips():
    """The shipped generator and the detector must agree end to end."""
    pair = generate_pair(offset_ms=120.0, duration=6.0)
    result = detect_offset(pair.samples1, pair.sample_rate1, pair.samples2, pair.sample_rate2)
    assert abs(result.offset_ms - pair.true_offset_ms) <= TOLERANCE_MS


# --- case 6: material containing silence ------------------------------------

def test_offset_with_long_silent_passages(master):
    """Silence in the middle of the take must not drag the peak off target."""
    silent = master.copy()
    for start_s, end_s in [(2.0, 5.0), (9.0, 11.5)]:
        silent[int(start_s * MASTER_SR): int(end_s * MASTER_SR)] = 0.0

    take1, take2, truth = cut_pair(silent, 120.0, DURATION_S)
    result = detect_offset(take1, MASTER_SR, take2, MASTER_SR)
    assert abs(result.offset_ms - truth) <= TOLERANCE_MS


def test_fully_silent_input_raises_a_readable_error():
    silence = np.zeros(MASTER_SR * 2)
    tone = synthesize_master(2.0, MASTER_SR)
    with pytest.raises(AvsyncError, match="無音"):
        detect_offset(silence, MASTER_SR, tone, MASTER_SR)


def test_too_short_input_raises_a_readable_error():
    tiny = np.ones(16)
    with pytest.raises(AvsyncError, match="短すぎます"):
        detect_offset(tiny, MASTER_SR, tiny, MASTER_SR)


# --- multi-channel, search bounds, and the interpolation itself -------------

def test_stereo_input_is_mixed_down(master):
    take1, take2, truth = cut_pair(master, 120.0, DURATION_S)
    stereo = np.column_stack([take2, take2 * 0.5])
    result = detect_offset(take1, MASTER_SR, stereo, MASTER_SR)
    assert abs(result.offset_ms - truth) <= TOLERANCE_MS


def test_max_offset_bound_is_respected(master):
    """A search window that excludes the true peak must not report it anyway."""
    take1, take2, _ = cut_pair(master, 400.0, DURATION_S)
    result = detect_offset(take1, MASTER_SR, take2, MASTER_SR, max_offset_ms=50.0)
    assert abs(result.offset_ms) <= 51.0


def test_parabolic_interpolation_beats_the_bin_grid(master):
    """A sub-millisecond offset must not simply snap to the nearest 1 ms bin."""
    offset_ms = 40.5  # deliberately between two envelope bins
    take1, take2, truth = cut_pair(master, offset_ms, DURATION_S)
    result = detect_offset(take1, MASTER_SR, take2, MASTER_SR)
    assert abs(result.offset_ms - truth) <= 0.25
    assert abs(result.offset_ms - round(result.offset_ms)) > 1e-6


def test_parabolic_peak_finds_the_apex_of_a_known_parabola():
    apex = 3.3
    x = np.arange(7.0)
    y = -((x - apex) ** 2) + 5.0
    shift, value = parabolic_peak(y, int(np.argmax(y)))
    assert 3 + shift == pytest.approx(apex, abs=1e-9)
    assert value == pytest.approx(5.0, abs=1e-9)


def test_parabolic_peak_at_array_edge_is_not_extrapolated():
    values = np.array([5.0, 1.0, 0.0])
    shift, value = parabolic_peak(values, 0)
    assert shift == 0.0
    assert value == 5.0


def test_cross_correlation_lag_axis_is_centred():
    signal = np.array([0.0, 1.0, 0.0, 0.0, 0.0])
    delayed = np.array([0.0, 0.0, 0.0, 1.0, 0.0])  # same event, two bins later
    lags, correlation = cross_correlate(signal, delayed)
    assert lags[int(np.argmax(correlation))] == 2


# --- performance ------------------------------------------------------------

def test_thirty_seconds_at_44khz_completes_within_five_seconds():
    long_master = synthesize_master(34.0, 44100, seed=99)
    take1, take2, truth = cut_pair(long_master, 120.0, 30.0, sample_rate=44100)

    started = time.perf_counter()
    result = detect_offset(take1, 44100, take2, 44100)
    elapsed = time.perf_counter() - started

    assert abs(result.offset_ms - truth) <= TOLERANCE_MS
    assert elapsed < 5.0, f"detection took {elapsed:.2f}s"
