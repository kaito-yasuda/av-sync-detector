"""Offset estimation by cross-correlating short-time energy envelopes.

Sign convention (see also README, section "符号の規約")
------------------------------------------------------
``offset_ms`` is the time shift of **file2 relative to file1**:

    positive  ->  file2 lags  file1  (the same event happens LATER in file2)
    negative  ->  file2 leads file1  (the same event happens EARLIER in file2)

Formally, the estimate is the ``d`` that best satisfies ``x2(t) = x1(t - d)``.
To align the pair you shift file2 by ``-offset_ms``.

Pipeline
--------
1. mix down to mono
2. resample both inputs to a common 8 kHz rate (cheap, and it throws away the
   high band where two different microphones disagree most)
3. short-time RMS envelope, 32 ms window / 1 ms hop
4. z-normalise each envelope (mean 0, variance 1) so gain differences cancel
5. FFT-based cross-correlation (``scipy.signal.fftconvolve``)
6. parabolic interpolation around the peak -> sub-bin (sub-millisecond) resolution
"""

from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction

import numpy as np
from scipy.signal import fftconvolve, resample_poly

from . import AvsyncError

#: Common rate both inputs are resampled to before analysis.
TARGET_SR = 8000
#: Envelope sampling rate in Hz; 1000 Hz == one envelope bin per millisecond.
ENVELOPE_RATE = 1000.0
#: Length of the RMS window. Wide enough that the envelope (and therefore the
#: correlation peak) is smooth, which is what makes parabolic interpolation work.
WINDOW_MS = 32.0


@dataclass
class DetectionResult:
    """Everything ``detect`` and ``visualize`` need, in one object."""

    offset_ms: float
    peak_correlation: float
    envelope_rate: float
    window_ms: float
    envelope1: np.ndarray = field(repr=False)
    envelope2: np.ndarray = field(repr=False)
    lags_ms: np.ndarray = field(repr=False)
    correlation: np.ndarray = field(repr=False)

    @property
    def offset_seconds(self) -> float:
        return self.offset_ms / 1000.0

    def envelope_times_ms(self, envelope: np.ndarray) -> np.ndarray:
        """Time axis (ms) for an envelope, measured at the centre of each window."""
        return np.arange(envelope.size) / self.envelope_rate * 1000.0 + self.window_ms / 2.0


def to_mono(samples: np.ndarray) -> np.ndarray:
    """Mix a possibly multi-channel array down to a 1-D float64 signal."""
    data = np.asarray(samples, dtype=np.float64)
    if data.ndim == 1:
        return data
    if data.ndim == 2:
        return data.mean(axis=1)
    raise AvsyncError(f"想定外の音声データ形状です: {data.shape}")


def resample_to(samples: np.ndarray, sample_rate: int, target_sr: int = TARGET_SR) -> np.ndarray:
    """Polyphase-resample a mono signal to ``target_sr``."""
    if sample_rate == target_sr:
        return samples
    if sample_rate <= 0:
        raise AvsyncError(f"サンプルレートが不正です: {sample_rate}")
    # Exact integer up/down factors, e.g. 44100 -> 8000 becomes 80/441.
    ratio = Fraction(int(target_sr), int(sample_rate)).limit_denominator(10000)
    return resample_poly(samples, ratio.numerator, ratio.denominator)


def envelope(
    samples: np.ndarray,
    sample_rate: int = TARGET_SR,
    envelope_rate: float = ENVELOPE_RATE,
    window_ms: float = WINDOW_MS,
) -> tuple[np.ndarray, float]:
    """Short-time RMS envelope. Returns ``(values, actual_envelope_rate)``.

    Computed from a cumulative sum of squares, so the cost is O(n) regardless of
    the window length.
    """
    hop = max(1, int(round(sample_rate / envelope_rate)))
    window = max(hop, int(round(window_ms * sample_rate / 1000.0)))
    if samples.size < window:
        raise AvsyncError(
            f"素材が短すぎます（{samples.size / sample_rate:.3f} 秒）。"
            f"少なくとも {window / sample_rate:.3f} 秒必要です。"
        )
    cumulative = np.concatenate(([0.0], np.cumsum(samples.astype(np.float64) ** 2)))
    starts = np.arange(0, samples.size - window + 1, hop)
    energy = cumulative[starts + window] - cumulative[starts]
    return np.sqrt(energy / window), sample_rate / hop


def znormalize(values: np.ndarray) -> np.ndarray:
    """Zero mean, unit variance. This is what removes level/gain differences."""
    centred = values - values.mean()
    deviation = float(np.sqrt(np.mean(centred**2)))
    if deviation <= 1e-12:
        raise AvsyncError(
            "音声が無音、または一定レベルのため相関が計算できません。"
            "（共通の音源を含む素材ペアを指定してください）"
        )
    return centred / deviation


def cross_correlate(env1: np.ndarray, env2: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Normalised cross-correlation of two z-normalised envelopes.

    Returns ``(lags, correlation)`` where ``lags`` is in envelope bins and a
    **positive** lag means env2 lags env1 (see the module docstring).

    ``fftconvolve(a, b[::-1])`` is the FFT-based form of ``correlate(a, b)``;
    each value is divided by the number of overlapping bins so that the result
    is an (approximate) Pearson correlation coefficient rather than a raw sum
    that would peak wherever the overlap happens to be largest.
    """
    n1, n2 = env1.size, env2.size
    raw = fftconvolve(env2, env1[::-1], mode="full")
    lags = np.arange(raw.size) - (n1 - 1)
    overlap = np.minimum(n2, n1 + lags) - np.maximum(0, lags)
    return lags, raw / np.maximum(overlap, 1)


def parabolic_peak(values: np.ndarray, index: int) -> tuple[float, float]:
    """Refine a discrete peak with a 3-point parabola.

    Returns ``(sub_bin_shift, interpolated_peak_value)``. The shift is in bins
    and lies in [-0.5, 0.5] for a genuine local maximum.
    """
    if index <= 0 or index >= values.size - 1:
        return 0.0, float(values[index])
    left, centre, right = (float(values[index - 1]), float(values[index]), float(values[index + 1]))
    denominator = left - 2.0 * centre + right
    if denominator == 0.0:
        return 0.0, centre
    shift = 0.5 * (left - right) / denominator
    shift = float(np.clip(shift, -1.0, 1.0))
    return shift, centre - 0.25 * (left - right) * shift


def detect_offset(
    samples1: np.ndarray,
    sample_rate1: int,
    samples2: np.ndarray,
    sample_rate2: int,
    *,
    target_sr: int = TARGET_SR,
    envelope_rate: float = ENVELOPE_RATE,
    window_ms: float = WINDOW_MS,
    max_offset_ms: float | None = None,
) -> DetectionResult:
    """Estimate how far file2 is shifted relative to file1.

    ``max_offset_ms`` bounds the search; by default it is half of the shorter
    input, which keeps every candidate lag backed by a decent overlap.
    """
    prepared = []
    for samples, sample_rate in ((samples1, sample_rate1), (samples2, sample_rate2)):
        mono = to_mono(samples)
        resampled = resample_to(mono, sample_rate, target_sr)
        values, actual_rate = envelope(resampled, target_sr, envelope_rate, window_ms)
        prepared.append((znormalize(values), actual_rate))

    (env1, rate), (env2, _) = prepared
    lags, correlation = cross_correlate(env1, env2)

    limit = min(env1.size, env2.size) // 2
    if max_offset_ms is not None:
        limit = min(limit, max(1, int(round(max_offset_ms * rate / 1000.0))))
    searchable = np.where(np.abs(lags) <= limit, correlation, -np.inf)
    if not np.isfinite(searchable).any():
        raise AvsyncError("探索範囲内に有効な相関ピークがありません。--max-offset-ms を見直してください。")

    peak_index = int(np.argmax(searchable))
    shift, peak_value = parabolic_peak(correlation, peak_index)
    offset_bins = float(lags[peak_index]) + shift

    return DetectionResult(
        offset_ms=offset_bins / rate * 1000.0,
        peak_correlation=float(np.clip(peak_value, -1.0, 1.0)),
        envelope_rate=rate,
        window_ms=window_ms,
        envelope1=env1,
        envelope2=env2,
        lags_ms=lags / rate * 1000.0,
        correlation=correlation,
    )
