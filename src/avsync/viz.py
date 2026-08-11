"""PNG report: the two envelopes before and after correction, plus the correlation.

All text in the figure is English on purpose - matplotlib's default font cannot
render Japanese and would produce tofu boxes.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # never try to open a window; this is a CLI tool

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .sync import DetectionResult  # noqa: E402
from .verdict import Verdict  # noqa: E402

COLOR1 = "#1f77b4"
COLOR2 = "#d62728"
VERDICT_COLORS = {Verdict.OK: "#2ca02c", Verdict.MINOR: "#ff7f0e", Verdict.CRITICAL: "#d62728"}


def _focus_window(values: np.ndarray, rate: float, window_sec: float) -> tuple[float, float]:
    """Pick the busiest ``window_sec`` of the envelope, in seconds.

    Showing the whole take at once turns 30 s of transients into an unreadable
    smear; zooming on the loudest passage is where alignment is actually visible.
    """
    width = int(round(window_sec * rate))
    if width >= values.size:
        return 0.0, values.size / rate
    cumulative = np.concatenate(([0.0], np.cumsum(np.maximum(values, 0.0))))
    start = int(np.argmax(cumulative[width:] - cumulative[:-width]))
    return start / rate, (start + width) / rate


def render_comparison(
    result: DetectionResult,
    out_path: Path,
    *,
    label1: str,
    label2: str,
    fps: float,
    verdict: Verdict,
    frames: float,
    window_sec: float = 3.0,
    dpi: int = 130,
) -> Path:
    """Write the three-panel comparison figure and return its path."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    times1 = result.envelope_times_ms(result.envelope1) / 1000.0
    times2 = result.envelope_times_ms(result.envelope2) / 1000.0
    start, end = _focus_window(result.envelope1, result.envelope_rate, window_sec)

    figure, axes = plt.subplots(3, 1, figsize=(11.0, 9.0))
    figure.suptitle(
        f"avsync - offset of '{label2}' relative to '{label1}'",
        fontsize=14, fontweight="bold",
    )

    direction = "lags" if result.offset_ms > 0 else ("leads" if result.offset_ms < 0 else "matches")
    summary = (
        f"offset {result.offset_ms:+.1f} ms  |  {frames:+.2f} frames @ {fps:.2f} fps  |  "
        f"peak correlation {result.peak_correlation:.3f}  |  verdict: {verdict.label}"
    )
    figure.text(0.5, 0.945, summary, ha="center", fontsize=10.5,
                color=VERDICT_COLORS.get(verdict, "#333333"))

    # Panel 1: as recorded.
    axes[0].plot(times1, result.envelope1, color=COLOR1, linewidth=0.9, label=label1)
    axes[0].plot(times2, result.envelope2, color=COLOR2, linewidth=0.9, alpha=0.8, label=label2)
    axes[0].set_title(f"1. Before correction - as recorded ({label2} {direction} {label1})", fontsize=11)

    # Panel 2: file2 pulled back by the detected offset; the traces should now overlap.
    axes[1].plot(times1, result.envelope1, color=COLOR1, linewidth=0.9, label=label1)
    axes[1].plot(times2 - result.offset_seconds, result.envelope2, color=COLOR2,
                 linewidth=0.9, alpha=0.8, label=f"{label2} shifted by {-result.offset_ms:+.1f} ms")
    axes[1].set_title("2. After correction - file 2 shifted by the detected offset", fontsize=11)

    for axis in axes[:2]:
        axis.set_xlim(start, end)
        axis.set_xlabel("time [s]")
        axis.set_ylabel("normalised envelope")
        axis.legend(loc="upper right", fontsize=9)
        axis.grid(alpha=0.25)

    # Panel 3: the correlation curve the estimate came from.
    span = max(300.0, abs(result.offset_ms) * 4.0)
    visible = np.abs(result.lags_ms - result.offset_ms) <= span
    axes[2].plot(result.lags_ms[visible], result.correlation[visible], color="#555555", linewidth=1.0)
    axes[2].axvline(result.offset_ms, color=VERDICT_COLORS.get(verdict, "#d62728"),
                    linestyle="--", linewidth=1.2)
    axes[2].annotate(
        f"peak: {result.offset_ms:+.1f} ms\nr = {result.peak_correlation:.3f}",
        xy=(result.offset_ms, result.peak_correlation),
        xytext=(8, -28), textcoords="offset points", fontsize=9,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "white", "alpha": 0.85, "edgecolor": "#999999"},
    )
    axes[2].set_title("3. Envelope cross-correlation (peak = estimated offset)", fontsize=11)
    axes[2].set_xlabel("lag [ms]   (positive = file 2 lags file 1)")
    axes[2].set_ylabel("correlation")
    axes[2].grid(alpha=0.25)

    figure.tight_layout(rect=(0.0, 0.0, 1.0, 0.93))
    figure.savefig(out_path, dpi=dpi)
    plt.close(figure)
    return out_path
