"""Frame-rate handling and the OK / MINOR / CRITICAL judgement.

Why the thresholds are where they are
-------------------------------------
ITU-R BT.1359-1 puts the limit of *acceptability* for audio/video sync error at
audio 45 ms early / 125 ms late relative to video. At 29.97 fps one frame is
33.4 ms, so:

* below 1 frame (< 33.4 ms) we are inside the ITU acceptability range in both
  directions -> OK
* 1-3 frames (33.4-100 ms) straddles the 45 ms "audio early" limit but stays
  under the 125 ms "audio late" limit; noticeable in the worst direction, still
  recoverable -> MINOR
* above 3 frames (> 100 ms) we approach or exceed the 125 ms limit in every
  direction -> CRITICAL

Both boundaries are overridable from the CLI (``--ok-frames`` / ``--minor-frames``).
"""

from __future__ import annotations

from enum import Enum
from fractions import Fraction

#: Used when neither ``--fps`` nor ffprobe supplies a frame rate.
DEFAULT_FPS = 29.97
DEFAULT_OK_FRAMES = 1.0
DEFAULT_MINOR_FRAMES = 3.0

# 29.97 / 59.94 / 23.98 are colloquial names for exact NTSC rationals. We snap to
# the rational because that is the *real* rate, and a 0.0001 fps error compounds
# to a visible frame count over a long take.
#
# Drop-frame vs non-drop-frame: this is a timecode *labelling* convention (DF
# skips certain timecode numbers so that the clock tracks wall time), and it does
# not change how long a frame lasts. Since this tool converts milliseconds to a
# frame *count* - never to a timecode string - the distinction has no effect on
# our arithmetic. We therefore treat 29.97 as non-drop-frame, i.e. a plain
# 30000/1001 fps real-time rate.
_NTSC_RATES = [Fraction(24000, 1001), Fraction(30000, 1001),
               Fraction(48000, 1001), Fraction(60000, 1001),
               Fraction(120000, 1001)]


def normalize_fps(fps: float) -> float:
    """Snap colloquial NTSC rates (29.97, 59.94, ...) to their exact values."""
    if fps <= 0:
        raise ValueError(f"fps must be positive, got {fps}")
    for exact in _NTSC_RATES:
        if abs(fps - float(exact)) < 0.01:
            return float(exact)
    return float(fps)


def ms_to_frames(offset_ms: float, fps: float) -> float:
    """Convert a duration in milliseconds to a (fractional, signed) frame count."""
    return offset_ms * fps / 1000.0


class Verdict(Enum):
    """Judgement of how bad a measured offset is."""

    OK = ("OK", "ズレなし")
    MINOR = ("MINOR", "軽微なズレ")
    CRITICAL = ("CRITICAL", "要修正")

    def __init__(self, label: str, label_ja: str) -> None:
        self.label = label
        self.label_ja = label_ja


def classify(
    offset_ms: float,
    fps: float,
    ok_frames: float = DEFAULT_OK_FRAMES,
    minor_frames: float = DEFAULT_MINOR_FRAMES,
) -> Verdict:
    """OK below ``ok_frames``, MINOR up to and including ``minor_frames``, else CRITICAL."""
    frames = abs(ms_to_frames(offset_ms, fps))
    if frames < ok_frames:
        return Verdict.OK
    if frames <= minor_frames:
        return Verdict.MINOR
    return Verdict.CRITICAL


def threshold_note(verdict: Verdict, ok_frames: float, minor_frames: float) -> str:
    """Human-readable reminder of which rule fired, for the CLI output."""
    if verdict is Verdict.OK:
        return f"threshold: <{ok_frames:g} frames"
    if verdict is Verdict.MINOR:
        return f"threshold: {ok_frames:g}-{minor_frames:g} frames"
    return f"threshold: >{minor_frames:g} frames"
