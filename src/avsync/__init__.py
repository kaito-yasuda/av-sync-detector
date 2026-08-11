"""avsync - detect the time offset between two media files via their audio tracks."""

__version__ = "0.1.0"


class AvsyncError(Exception):
    """Base class for errors that should be shown to the user as a plain message.

    The CLI catches this and prints ``error: <message>`` instead of dumping a
    stack trace, so that a missing ffmpeg or a soundless video does not look
    like a crash.
    """


class FFmpegNotFoundError(AvsyncError):
    """Raised when the ffmpeg/ffprobe binaries are not on PATH."""
