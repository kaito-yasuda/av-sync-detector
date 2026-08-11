"""Shared helpers.

Every fixture here is pure numpy: the test suite must never need ffmpeg or any
other external binary, so that ``pytest`` is a meaningful check on a machine
where only the Python dependencies are installed.
"""

from __future__ import annotations

import numpy as np
import pytest

from avsync.sample import MASTER_SR, synthesize_master

#: Accuracy requirement from the specification.
TOLERANCE_MS = 1.0


def cut_pair(
    master: np.ndarray,
    offset_ms: float,
    duration_s: float,
    sample_rate: int = MASTER_SR,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Cut two takes out of one master signal, ``offset_ms`` apart.

    A positive offset means take 2 *lags* take 1, i.e. take 2 is cut from an
    earlier point in the master so that any given event arrives later within
    take 2's own timeline. Returns ``(take1, take2, realised_offset_ms)``; the
    realised offset is quantised to whole samples.
    """
    offset_samples = int(round(offset_ms * sample_rate / 1000.0))
    length = int(round(duration_s * sample_rate))
    start1 = int(round(max(1.0, abs(offset_ms) / 1000.0 * 2.0) * sample_rate))
    start2 = start1 - offset_samples
    assert start2 >= 0 and start1 + length <= master.size, "master is too short for this cut"
    return (
        master[start1: start1 + length],
        master[start2: start2 + length],
        offset_samples / sample_rate * 1000.0,
    )


def add_noise(signal: np.ndarray, snr_db: float, seed: int) -> np.ndarray:
    """Add independent white noise at a given signal-to-noise ratio."""
    rng = np.random.default_rng(seed)
    noise_rms = float(np.sqrt(np.mean(signal**2))) / (10.0 ** (snr_db / 20.0))
    return signal + rng.normal(0.0, noise_rms, signal.size)


@pytest.fixture(scope="session")
def master() -> np.ndarray:
    """A 20 s transient-rich master signal, shared by most tests."""
    return synthesize_master(20.0, MASTER_SR, seed=1234)
