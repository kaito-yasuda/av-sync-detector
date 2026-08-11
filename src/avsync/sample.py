"""Synthetic test material with a known, exact offset.

The point of ``generate-sample`` is that anyone can evaluate the tool without
having to supply real footage. The two files are cut from one common "master"
signal at two different start positions, so the ground-truth offset is known to
the sample: exactly what a detector should be measured against.

Everything that makes the pair look like it came from two different rigs
(different sample rate, different gain, different high-frequency roll-off,
independent noise floor) is applied *after* the cut, and the filtering is
zero-phase, so none of it moves the ground truth.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.signal import butter, sosfiltfilt

from .audio import make_sample_video, write_wav
from .sync import resample_to

MASTER_SR = 48000


@dataclass
class SamplePair:
    """Two takes of the same source with a known relative offset."""

    samples1: np.ndarray
    sample_rate1: int
    samples2: np.ndarray
    sample_rate2: int
    true_offset_ms: float


def synthesize_master(duration_s: float, sample_rate: int = MASTER_SR, seed: int = 20240501) -> np.ndarray:
    """A transient-rich signal: hand-clap-like bursts over a syllable-paced tone.

    Transients are what an envelope correlator locks onto, so this stands in for
    the slate/clap that a real shoot would use.
    """
    rng = np.random.default_rng(seed)
    total = int(round(duration_s * sample_rate))
    time = np.arange(total) / sample_rate
    signal = np.zeros(total)

    burst_length = int(0.18 * sample_rate)
    decay = np.exp(-np.linspace(0.0, 9.0, burst_length))
    for onset in rng.uniform(0.0, max(duration_s - 0.2, 0.01), max(4, int(duration_s * 2))):
        start = int(onset * sample_rate)
        end = min(start + burst_length, total)
        signal[start:end] += rng.normal(0.0, 1.0, end - start) * decay[: end - start]

    # A voice-like carrier so the material is not purely percussive. The
    # amplitude modulation is band-limited noise at a syllabic rate rather than a
    # fixed tremolo: a periodic modulator would make the cross-correlation
    # periodic too, producing side lobes as tall as the true peak.
    carrier = np.sin(2 * np.pi * 196.0 * time) + 0.5 * np.sin(2 * np.pi * 392.0 * time)
    syllables = np.abs(_lowpass(rng.normal(0.0, 1.0, total), sample_rate, 5.0))
    syllables /= max(float(syllables.max()), 1e-12)
    signal += 0.5 * carrier * syllables

    peak = float(np.abs(signal).max())
    return signal / peak if peak > 0 else signal


def _add_noise(signal: np.ndarray, snr_db: float, rng: np.random.Generator) -> np.ndarray:
    """Add white noise at the requested signal-to-noise ratio."""
    signal_rms = float(np.sqrt(np.mean(signal**2)))
    if signal_rms <= 0:
        return signal
    noise_rms = signal_rms / (10.0 ** (snr_db / 20.0))
    return signal + rng.normal(0.0, noise_rms, signal.size)


def _lowpass(signal: np.ndarray, sample_rate: int, cutoff_hz: float, order: int = 4) -> np.ndarray:
    """Zero-phase low-pass filter.

    ``sosfiltfilt`` is deliberate on both counts: second-order sections stay
    numerically stable at the very low cutoffs used for the syllabic modulator,
    and the forward-backward pass has no group delay - a causal filter would
    shift the signal and silently corrupt the ground-truth offset.
    """
    sections = butter(order, min(cutoff_hz / (sample_rate / 2.0), 0.99), btype="low", output="sos")
    return sosfiltfilt(sections, signal)


def generate_pair(
    offset_ms: float = 120.0,
    duration: float = 10.0,
    *,
    sample_rate1: int = 48000,
    sample_rate2: int = 44100,
    seed: int = 20240501,
    snr_db: float = 25.0,
) -> SamplePair:
    """Cut two takes out of one master, offset by (approximately) ``offset_ms``.

    A positive ``offset_ms`` makes file 2 *lag* file 1, matching the sign
    convention in :mod:`avsync.sync`. The realised offset is quantised to whole
    master samples and returned as ``true_offset_ms``.
    """
    if duration <= 0:
        raise ValueError("duration must be positive")
    rng = np.random.default_rng(seed)

    pad_s = max(1.0, abs(offset_ms) / 1000.0 * 2.0)
    master = synthesize_master(duration + 2 * pad_s, MASTER_SR, seed)

    offset_samples = int(round(offset_ms * MASTER_SR / 1000.0))
    length = int(round(duration * MASTER_SR))
    start1 = int(round(pad_s * MASTER_SR))
    start2 = start1 - offset_samples  # file2 starts earlier => its copy arrives later

    take1 = master[start1: start1 + length]
    take2 = master[start2: start2 + length]

    # Rig A: brighter condenser mic, healthy level.
    take1 = _add_noise(_lowpass(take1, MASTER_SR, 12000.0), snr_db, rng) * 0.9
    # Rig B: duller camera mic, recorded ~9 dB quieter, noisier preamp.
    take2 = _add_noise(_lowpass(take2, MASTER_SR, 6000.0), snr_db - 6.0, rng) * 0.32

    return SamplePair(
        samples1=resample_to(take1, MASTER_SR, sample_rate1),
        sample_rate1=sample_rate1,
        samples2=resample_to(take2, MASTER_SR, sample_rate2),
        sample_rate2=sample_rate2,
        true_offset_ms=offset_samples / MASTER_SR * 1000.0,
    )


def write_sample_files(out_dir: Path, pair: SamplePair, *, with_video: bool = True) -> dict[str, Path]:
    """Write the pair to disk as WAV (always) and MP4 (when ffmpeg is available)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    written: dict[str, Path] = {}
    wav1 = out_dir / "sample_a.wav"
    wav2 = out_dir / "sample_b.wav"
    write_wav(wav1, pair.samples1, pair.sample_rate1)
    write_wav(wav2, pair.samples2, pair.sample_rate2)
    written["wav1"], written["wav2"] = wav1, wav2

    if with_video:
        duration1 = pair.samples1.size / pair.sample_rate1
        duration2 = pair.samples2.size / pair.sample_rate2
        mp4_1 = out_dir / "sample_a.mp4"
        mp4_2 = out_dir / "sample_b.mp4"
        make_sample_video(mp4_1, wav1, duration1, "avsync sample A")
        make_sample_video(mp4_2, wav2, duration2, "avsync sample B")
        written["mp4_1"], written["mp4_2"] = mp4_1, mp4_2

    info = out_dir / "sample_info.json"
    info.write_text(
        json.dumps(
            {
                "true_offset_ms": round(pair.true_offset_ms, 6),
                "meaning": "sample_b lags sample_a by true_offset_ms (negative means it leads)",
                "sample_rate_a": pair.sample_rate1,
                "sample_rate_b": pair.sample_rate2,
                "duration_sec": round(pair.samples1.size / pair.sample_rate1, 6),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    written["info"] = info
    return written
