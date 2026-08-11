"""Audio I/O: reading waveforms out of media files, and the ffmpeg glue.

Design notes
------------
* ``.wav`` files are read directly with ``scipy.io.wavfile`` so that the core of
  the tool - and the whole test suite - works without any external binary.
  ffmpeg is only required for container/codec formats (mp4, mov, mp3, ...).
* Every ``subprocess`` call passes an argument list (never ``shell=True``) and
  every path is a ``pathlib.Path``, so the tool behaves identically on
  Windows 11 and on POSIX systems.
"""

from __future__ import annotations

import shutil
import subprocess
import tempfile
from fractions import Fraction
from pathlib import Path

import numpy as np
from scipy.io import wavfile

from . import AvsyncError, FFmpegNotFoundError

#: Extensions we can decode ourselves, without ffmpeg.
NATIVE_SUFFIXES = {".wav"}

FFMPEG_INSTALL_HINT = (
    "ffmpeg が見つかりません。インストール方法は README を参照してください。\n"
    "  ffmpeg was not found on PATH. See the README for installation instructions\n"
    "  (Windows: winget install Gyan.FFmpeg, then reopen the terminal)."
)


def require_ffmpeg(tool: str = "ffmpeg") -> str:
    """Return the full path to ``tool`` or raise a friendly error."""
    found = shutil.which(tool)
    if found is None:
        raise FFmpegNotFoundError(FFMPEG_INSTALL_HINT)
    return found


def has_ffmpeg(tool: str = "ffmpeg") -> bool:
    return shutil.which(tool) is not None


def _run(args: list[str]) -> subprocess.CompletedProcess[str]:
    """Run a command with no shell involved, capturing text output."""
    return subprocess.run(args, capture_output=True, text=True, encoding="utf-8", errors="replace")


def _to_float(samples: np.ndarray) -> np.ndarray:
    """Convert whatever dtype ``scipy.io.wavfile`` handed us to float64 in [-1, 1]."""
    if np.issubdtype(samples.dtype, np.floating):
        return samples.astype(np.float64)
    if samples.dtype == np.uint8:  # 8-bit PCM is unsigned and centred on 128
        return (samples.astype(np.float64) - 128.0) / 128.0
    info = np.iinfo(samples.dtype)
    return samples.astype(np.float64) / float(-info.min)


def read_wav(path: Path) -> tuple[np.ndarray, int]:
    """Read a WAV file as ``(samples, sample_rate)``; samples may be 2-D (n, channels)."""
    try:
        sample_rate, samples = wavfile.read(path)
    except Exception as exc:  # unreadable / truncated / exotic WAV
        raise AvsyncError(f"WAV ファイルを読み込めませんでした: {path} ({exc})") from exc
    return _to_float(samples), int(sample_rate)


def decode_with_ffmpeg(path: Path) -> tuple[np.ndarray, int]:
    """Decode the audio track of any media file by shelling out to ffmpeg."""
    ffmpeg = require_ffmpeg("ffmpeg")
    with tempfile.TemporaryDirectory(prefix="avsync-") as tmp:
        out = Path(tmp) / "decoded.wav"
        proc = _run([ffmpeg, "-v", "error", "-y", "-i", str(path),
                     "-vn", "-c:a", "pcm_s16le", str(out)])
        if proc.returncode != 0 or not out.exists():
            raise AvsyncError(
                f"音声トラックを抽出できませんでした: {path}\n"
                f"  (音声を持たない素材か、対応していない形式の可能性があります)\n"
                f"  ffmpeg: {proc.stderr.strip()}"
            )
        return read_wav(out)


def load_audio(path: Path) -> tuple[np.ndarray, int]:
    """Load the audio track of ``path`` as ``(samples, sample_rate)``."""
    path = Path(path)
    if not path.exists():
        raise AvsyncError(f"ファイルが見つかりません: {path}")
    if path.suffix.lower() in NATIVE_SUFFIXES:
        return read_wav(path)
    return decode_with_ffmpeg(path)


def write_wav(path: Path, samples: np.ndarray, sample_rate: int) -> None:
    """Write float samples in [-1, 1] as 16-bit PCM."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    clipped = np.clip(samples, -1.0, 1.0)
    wavfile.write(path, int(sample_rate), (clipped * 32767.0).astype(np.int16))


def probe_fps(path: Path) -> float | None:
    """Return the real frame rate of the first video stream, or ``None``.

    ``None`` means "this file has no video stream, or ffprobe is unavailable" -
    both are non-fatal, the caller then falls back to the ``--fps`` option.
    ffprobe reports rates as exact rationals (e.g. ``30000/1001``), which is
    what we want: see ``verdict.normalize_fps`` for the NTSC discussion.
    """
    path = Path(path)
    if path.suffix.lower() in NATIVE_SUFFIXES or not has_ffmpeg("ffprobe"):
        return None
    proc = _run([shutil.which("ffprobe") or "ffprobe", "-v", "error",
                 "-select_streams", "v:0", "-show_entries", "stream=r_frame_rate",
                 "-of", "default=noprint_wrappers=1:nokey=1", str(path)])
    text = proc.stdout.strip().splitlines()
    if proc.returncode != 0 or not text:
        return None
    try:
        value = float(Fraction(text[0]))
    except (ValueError, ZeroDivisionError):
        return None
    return value if value > 0 else None


def make_sample_video(out_path: Path, wav_path: Path, duration: float, label: str) -> None:
    """Mux a synthetic colour-bars video with ``wav_path`` into an mp4.

    Used only by ``generate-sample``; the detector itself never needs this.
    """
    ffmpeg = require_ffmpeg("ffmpeg")
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    proc = _run([
        ffmpeg, "-v", "error", "-y",
        "-f", "lavfi", "-i", f"testsrc=size=640x360:rate=30:duration={duration:.3f}",
        "-i", str(wav_path),
        "-map", "0:v:0", "-map", "1:a:0", "-shortest",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "30", "-pix_fmt", "yuv420p",
        "-metadata", f"title={label}",
        "-c:a", "aac", "-b:a", "128k",
        str(out_path),
    ])
    if proc.returncode != 0:
        raise AvsyncError(f"サンプル動画の生成に失敗しました: {out_path}\n  ffmpeg: {proc.stderr.strip()}")
