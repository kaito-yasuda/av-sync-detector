"""Reproduce the measurements quoted in the README's accuracy section.

Run with:  python tools/benchmark.py

Everything here is synthetic and seeded, so the numbers are reproducible on any
machine (timings excepted, obviously).
"""

from __future__ import annotations

import time

import numpy as np
from scipy.signal import fftconvolve

from avsync.sample import MASTER_SR, synthesize_master
from avsync.sync import detect_offset, resample_to

OFFSETS_MS = [0.0, 5.0, -12.5, 33.4, -80.0, 120.0, -250.0, 500.0]
DURATION_S = 20.0


def cut(master: np.ndarray, offset_ms: float, duration_s: float, sample_rate: int = MASTER_SR):
    offset_samples = int(round(offset_ms * sample_rate / 1000.0))
    length = int(round(duration_s * sample_rate))
    start1 = int(round(max(1.0, abs(offset_ms) / 1000.0 * 2.0) * sample_rate))
    start2 = start1 - offset_samples
    return (master[start1: start1 + length],
            master[start2: start2 + length],
            offset_samples / sample_rate * 1000.0)


def noisy(signal: np.ndarray, snr_db: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    rms = float(np.sqrt(np.mean(signal**2)))
    return signal + rng.normal(0.0, rms / (10.0 ** (snr_db / 20.0)), signal.size)


def reverberate(signal: np.ndarray, rt60_s: float, sample_rate: int, seed: int) -> np.ndarray:
    """Convolve with a synthetic exponentially decaying impulse response."""
    rng = np.random.default_rng(seed)
    length = int(rt60_s * sample_rate)
    impulse = rng.normal(0.0, 1.0, length) * np.exp(-6.9 * np.arange(length) / length)
    impulse[0] += 3.0  # direct sound on top of the reverberant tail
    impulse /= np.abs(impulse).sum()
    return fftconvolve(signal, impulse)[: signal.size]


def stretch(signal: np.ndarray, ppm: float) -> np.ndarray:
    """Resample as if the recorder's clock ran ``ppm`` parts-per-million fast."""
    factor = 1.0 + ppm * 1e-6
    source = np.arange(signal.size)
    target = np.arange(signal.size) * factor
    return np.interp(target, source, signal, left=0.0, right=0.0)


def heading(text: str) -> None:
    print(f"\n{text}\n" + "-" * len(text))


def main() -> None:
    master = synthesize_master(DURATION_S + 4.0, MASTER_SR, seed=1234)

    heading("1. Accuracy vs offset magnitude (clean, 48 kHz, 20 s)")
    errors = []
    for offset_ms in OFFSETS_MS:
        take1, take2, truth = cut(master, offset_ms, DURATION_S)
        result = detect_offset(take1, MASTER_SR, take2, MASTER_SR)
        error = result.offset_ms - truth
        errors.append(abs(error))
        print(f"  true {truth:+8.3f} ms -> measured {result.offset_ms:+8.3f} ms  "
              f"(error {error:+.3f} ms, r = {result.peak_correlation:.3f})")
    print(f"  max |error| = {max(errors):.3f} ms")

    heading("2. Accuracy vs noise (independent white noise on both inputs, 120 ms offset)")
    for snr_db in [40, 20, 10, 5, 0, -5, -10]:
        take1, take2, truth = cut(master, 120.0, DURATION_S)
        result = detect_offset(noisy(take1, snr_db, 1), MASTER_SR, noisy(take2, snr_db, 2), MASTER_SR)
        print(f"  SNR {snr_db:+4d} dB -> error {result.offset_ms - truth:+8.3f} ms  "
              f"(r = {result.peak_correlation:.3f})")

    heading("3. Accuracy vs reverberation (reverb on file 2 only, 120 ms offset)")
    for rt60 in [0.0, 0.3, 0.8, 1.5]:
        take1, take2, truth = cut(master, 120.0, DURATION_S)
        wet = take2 if rt60 == 0.0 else reverberate(take2, rt60, MASTER_SR, seed=5)
        result = detect_offset(take1, MASTER_SR, wet, MASTER_SR)
        print(f"  RT60 {rt60:.1f} s -> error {result.offset_ms - truth:+8.3f} ms  "
              f"(r = {result.peak_correlation:.3f})")

    heading("4. Clock drift (file 2 clock runs fast; single-offset model, 120 ms offset)")
    for ppm in [0, 10, 100, 1000]:
        take1, take2, truth = cut(master, 120.0, DURATION_S)
        result = detect_offset(take1, MASTER_SR, stretch(take2, ppm), MASTER_SR)
        end_drift_ms = ppm * 1e-6 * DURATION_S * 1000.0
        print(f"  {ppm:5d} ppm -> reported {result.offset_ms:+8.3f} ms  "
              f"(error {result.offset_ms - truth:+7.3f} ms, r = {result.peak_correlation:.3f}, "
              f"true drift across the take = {end_drift_ms:.1f} ms)")

    heading("5. Small offsets (can it see less than one frame?)")
    for offset_ms in [0.5, 1.0, 2.0, 5.0, 16.7]:
        take1, take2, truth = cut(master, offset_ms, DURATION_S)
        result = detect_offset(take1, MASTER_SR, take2, MASTER_SR)
        print(f"  true {truth:+7.3f} ms -> measured {result.offset_ms:+7.3f} ms  "
              f"(error {result.offset_ms - truth:+.3f} ms)")

    heading("6. Runtime (44.1 kHz input, includes resampling)")
    for duration in [10.0, 30.0, 60.0, 300.0]:
        long_master = synthesize_master(duration + 4.0, 44100, seed=99)
        take1, take2, truth = cut(long_master, 120.0, duration, sample_rate=44100)
        started = time.perf_counter()
        result = detect_offset(take1, 44100, take2, 44100)
        elapsed = time.perf_counter() - started
        print(f"  {duration:6.0f} s of audio -> {elapsed:5.2f} s  "
              f"(error {result.offset_ms - truth:+.3f} ms)")

    heading("7. Mismatched sample rates (48 kHz vs 44.1 kHz, 120 ms offset)")
    take1, take2, truth = cut(master, 120.0, DURATION_S)
    result = detect_offset(take1, 48000, resample_to(take2, MASTER_SR, 44100), 44100)
    print(f"  error {result.offset_ms - truth:+.3f} ms  (r = {result.peak_correlation:.3f})")


if __name__ == "__main__":
    main()
