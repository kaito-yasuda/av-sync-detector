"""Command line interface: ``avsync generate-sample | detect | visualize``."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import AvsyncError, __version__
from .audio import has_ffmpeg, load_audio, probe_fps
from .sync import detect_offset
from .verdict import (
    DEFAULT_FPS,
    DEFAULT_MINOR_FRAMES,
    DEFAULT_OK_FRAMES,
    Verdict,
    classify,
    ms_to_frames,
    normalize_fps,
    threshold_note,
)

SIGN_HELP = (
    "符号の規約 / sign convention:\n"
    "  offset > 0 : file2 が file1 より遅れている (file2 lags file1)\n"
    "  offset < 0 : file2 が file1 より進んでいる (file2 leads file1)\n"
    "  file2 を offset の符号だけ逆方向にずらすと同期します。"
)

EXIT_OK = 0
EXIT_FAIL_ON = 1
EXIT_ERROR = 2


def _add_analysis_options(parser: argparse.ArgumentParser) -> None:
    """Options shared by ``detect`` and ``visualize``."""
    parser.add_argument("file1", type=Path, help="基準となる素材 / reference file")
    parser.add_argument("file2", type=Path, help="比較する素材 / file measured against file1")
    parser.add_argument(
        "--fps", type=float, default=None,
        help=f"フレーム換算に使うフレームレート (既定: 動画なら ffprobe の実測値、なければ {DEFAULT_FPS})",
    )
    parser.add_argument("--ok-frames", type=float, default=DEFAULT_OK_FRAMES,
                        help=f"OK と判定する上限フレーム数 (既定: {DEFAULT_OK_FRAMES:g})")
    parser.add_argument("--minor-frames", type=float, default=DEFAULT_MINOR_FRAMES,
                        help=f"MINOR と判定する上限フレーム数 (既定: {DEFAULT_MINOR_FRAMES:g})")
    parser.add_argument("--max-offset-ms", type=float, default=None,
                        help="探索するオフセットの絶対値の上限 (既定: 短い方の素材長の半分)")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="avsync",
        description="音声トラックを手掛かりに、2つの素材間の時間オフセットを検出します。",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=SIGN_HELP,
    )
    parser.add_argument("--version", action="version", version=f"avsync {__version__}")
    subparsers = parser.add_subparsers(dest="command", required=True)

    generate = subparsers.add_parser(
        "generate-sample", help="既知のズレを持つテスト用素材を生成する",
        description="既知のズレを持つ音声(WAV)と映像(MP4)のペアを生成します。",
        formatter_class=argparse.RawDescriptionHelpFormatter, epilog=SIGN_HELP,
    )
    generate.add_argument("--out-dir", type=Path, default=Path("sample"), help="出力先ディレクトリ (既定: sample)")
    generate.add_argument("--offset-ms", type=float, default=120.0,
                          help="sample_b を sample_a に対して遅らせる量 [ms] (既定: 120.0)")
    generate.add_argument("--duration", type=float, default=10.0, help="長さ [秒] (既定: 10.0)")
    generate.add_argument("--seed", type=int, default=20240501, help="乱数シード (既定: 20240501)")
    generate.add_argument("--no-video", action="store_true", help="MP4 を生成せず WAV のみ出力する")

    detect = subparsers.add_parser(
        "detect", help="2素材間の時間オフセットを検出する",
        description="2素材間の時間オフセットを検出し、フレーム数とミリ秒で表示します。",
        formatter_class=argparse.RawDescriptionHelpFormatter, epilog=SIGN_HELP,
    )
    _add_analysis_options(detect)
    detect.add_argument("--json", action="store_true", help="機械可読な JSON で出力する (CI 組み込み用)")
    detect.add_argument("--fail-on", choices=["never", "minor", "critical"], default="never",
                        help="指定した判定以上で終了コード 1 を返す (既定: never)")

    visualize = subparsers.add_parser(
        "visualize", help="補正前後の波形を重ねた PNG を出力する",
        description="補正前・補正後の包絡線と相関曲線を 1 枚の PNG にまとめます。",
        formatter_class=argparse.RawDescriptionHelpFormatter, epilog=SIGN_HELP,
    )
    _add_analysis_options(visualize)
    visualize.add_argument("--out", type=Path, required=True, help="出力する PNG のパス")
    visualize.add_argument("--window-sec", type=float, default=3.0,
                           help="波形パネルに表示する時間幅 [秒] (既定: 3.0)")
    return parser


def resolve_fps(explicit: float | None, file1: Path, file2: Path) -> tuple[float, str]:
    """Decide which frame rate to use for the ms -> frames conversion.

    Priority: explicit ``--fps`` > ffprobe's real rate for a video input >
    the 29.97 default. Audio-only inputs have no frame rate of their own, which
    is exactly why ``--fps`` exists.
    """
    if explicit is not None:
        if explicit <= 0:
            raise AvsyncError(f"--fps は正の値を指定してください: {explicit}")
        return normalize_fps(explicit), "--fps option"
    for path in (file1, file2):
        probed = probe_fps(path)
        if probed:
            return normalize_fps(probed), f"ffprobe ({path.name})"
    return normalize_fps(DEFAULT_FPS), "default"


def _analyse(args: argparse.Namespace):
    """Shared body of ``detect`` and ``visualize``."""
    fps, fps_source = resolve_fps(args.fps, args.file1, args.file2)
    samples1, rate1 = load_audio(args.file1)
    samples2, rate2 = load_audio(args.file2)
    result = detect_offset(samples1, rate1, samples2, rate2, max_offset_ms=args.max_offset_ms)
    frames = ms_to_frames(result.offset_ms, fps)
    verdict = classify(result.offset_ms, fps, args.ok_frames, args.minor_frames)
    return result, fps, fps_source, frames, verdict


def _relation(offset_ms: float, label1: str, label2: str) -> str:
    if offset_ms > 0:
        return f"{label2} lags {label1}"
    if offset_ms < 0:
        return f"{label2} leads {label1}"
    return f"{label2} is in sync with {label1}"


def command_generate_sample(args: argparse.Namespace) -> int:
    from .sample import generate_pair, write_sample_files

    with_video = not args.no_video
    if with_video and not has_ffmpeg("ffmpeg"):
        print("note: ffmpeg が見つからないため、WAV のみを生成します。", file=sys.stderr)
        with_video = False

    pair = generate_pair(args.offset_ms, args.duration, seed=args.seed)
    written = write_sample_files(args.out_dir, pair, with_video=with_video)

    print(f"generated in : {args.out_dir}")
    for path in written.values():
        print(f"  - {path.name}")
    print(f"true offset  : {pair.true_offset_ms:+.3f} ms  "
          f"({_relation(pair.true_offset_ms, 'sample_a', 'sample_b')})")
    print(f"sample rates : sample_a {pair.sample_rate1} Hz / sample_b {pair.sample_rate2} Hz")
    print()
    print("next:")
    print(f"  avsync detect {written['wav1']} {written['wav2']} --fps 30")
    return EXIT_OK


def command_detect(args: argparse.Namespace) -> int:
    result, fps, fps_source, frames, verdict = _analyse(args)
    label1, label2 = args.file1.name, args.file2.name

    if args.json:
        payload = {
            "avsync_version": __version__,
            "file1": str(args.file1),
            "file2": str(args.file2),
            "offset_ms": round(result.offset_ms, 3),
            "offset_frames": round(frames, 3),
            "fps": round(fps, 6),
            "fps_source": fps_source,
            "peak_correlation": round(result.peak_correlation, 4),
            "verdict": verdict.label,
            "relation": _relation(result.offset_ms, label1, label2),
            "thresholds": {"ok_frames": args.ok_frames, "minor_frames": args.minor_frames},
        }
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        source = "" if fps_source == "--fps option" else f" (from {fps_source})"
        print(f"offset : {result.offset_ms:+.1f} ms  ({_relation(result.offset_ms, label1, label2)})")
        print(f"frames : {frames:+.2f} frames @ {fps:.2f} fps{source}")
        print(f"peak correlation : {result.peak_correlation:.3f}")
        print(f"verdict: {verdict.label}  ({verdict.label_ja} / "
              f"{threshold_note(verdict, args.ok_frames, args.minor_frames)})")

    triggered = {
        "never": set(),
        "minor": {Verdict.MINOR, Verdict.CRITICAL},
        "critical": {Verdict.CRITICAL},
    }[args.fail_on]
    return EXIT_FAIL_ON if verdict in triggered else EXIT_OK


def command_visualize(args: argparse.Namespace) -> int:
    from .viz import render_comparison

    result, fps, _, frames, verdict = _analyse(args)
    out = render_comparison(
        result, args.out,
        label1=args.file1.name, label2=args.file2.name,
        fps=fps, verdict=verdict, frames=frames, window_sec=args.window_sec,
    )
    print(f"offset : {result.offset_ms:+.1f} ms  "
          f"({_relation(result.offset_ms, args.file1.name, args.file2.name)})")
    print(f"verdict: {verdict.label}  ({verdict.label_ja})")
    print(f"written: {out}")
    return EXIT_OK


def _configure_stdio() -> None:
    """Keep Japanese output readable when stdout is redirected on Windows.

    A real Windows console renders Unicode natively (Python writes through
    WriteConsoleW), but a pipe or a file falls back to the locale encoding -
    cp932 on a Japanese Windows install - which mangles the verdict labels and
    can even raise UnicodeEncodeError. Force UTF-8 for the redirected case only.
    """
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is None:
            continue
        try:
            if stream.isatty():
                reconfigure(errors="replace")
            else:
                reconfigure(encoding="utf-8", errors="replace")
        except (ValueError, OSError):  # detached or already-wrapped stream
            pass


def main(argv: list[str] | None = None) -> int:
    _configure_stdio()
    parser = build_parser()
    args = parser.parse_args(argv)
    handlers = {
        "generate-sample": command_generate_sample,
        "detect": command_detect,
        "visualize": command_visualize,
    }
    try:
        return handlers[args.command](args)
    except AvsyncError as error:
        print(f"error: {error}", file=sys.stderr)
        return EXIT_ERROR
    except KeyboardInterrupt:
        print("interrupted", file=sys.stderr)
        return EXIT_ERROR


if __name__ == "__main__":
    raise SystemExit(main())
