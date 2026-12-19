"""Inspect a short soundtrack or compare an export against its source. No files written."""
import argparse
from fractions import Fraction
import json
import os
import re
import shutil
import subprocess


def executable():
    path = os.getenv("IMAGEIO_FFMPEG_EXE") or shutil.which("ffmpeg")
    if path:
        return path
    try:
        from imageio_ffmpeg import get_ffmpeg_exe
        return get_ffmpeg_exe()
    except (ImportError, RuntimeError) as exc:
        raise ValueError("Provide FFmpeg on PATH, IMAGEIO_FFMPEG_EXE, or imageio-ffmpeg") from exc


def run(filename, *args):
    cmd = [executable(), "-hide_banner", "-nostdin", "-nostats", "-xerror",
           "-copyts", "-i", filename, *args]
    proc = subprocess.run(cmd, capture_output=True)
    log = proc.stderr.decode("utf-8", errors="replace")
    if proc.returncode:
        raise ValueError(log[-1400:] or "FFmpeg failed")
    return proc.stdout, log


def beats(filename, gap):
    """Find local attacks, reporting bright onsets and low-frequency rises separately."""
    import numpy as np

    sr, win, hop = 12000, 600, 48
    raw, _ = run(filename, "-map", "0:a:0", "-ac", "1", "-ar", str(sr), "-f", "f32le", "-")
    x = np.frombuffer(raw, "<f4")
    if not x.size:
        raise ValueError("Empty soundtrack")
    frames = np.lib.stride_tricks.sliding_window_view(np.pad(x, win // 2), win)[::hop]
    window = np.hanning(win)
    low, flux, last = [], [], np.zeros((1, win // 2 + 1))
    for i in range(0, len(frames), 2048):
        spec = np.abs(np.fft.rfft(frames[i:i + 2048] * window))
        low.append(np.linalg.norm(spec[:, 1:7], axis=1))
        mag = np.sqrt(spec)
        change = np.diff(mag, axis=0, prepend=last)
        flux.append(np.maximum(change[:, 7:], 0).sum(axis=1))
        last = mag[-1:]
    bass = np.concatenate(low)
    rise = np.maximum(0, bass - np.pad(bass, (5, 0))[:len(bass)])
    print(f"Decoded duration {len(x) / sr:.4f}s. Candidates relative to the first audio sample.")
    print("The two bands are normalized separately. Check each important attack by ear.")
    print("time_s,band,relative_strength")
    rows = []
    for name, energy in [("bass", rise), ("attack", np.concatenate(flux))]:
        if energy.max() < 1e-8:
            continue
        scaled = energy / energy.max()
        peaks = np.flatnonzero((scaled >= 0.15) & (scaled > np.r_[-1, scaled[:-1]])
                               & (scaled >= np.r_[scaled[1:], -1]))
        radius = max(1, round(gap * sr / hop))
        covered = np.zeros(len(scaled), bool)
        for k in peaks[np.argsort(-scaled[peaks])]:
            if covered[k]:
                continue
            covered[max(0, k - radius + 1):k + radius] = True
            # The low-band difference spans 20 ms. Report its center.
            time = max(0, k * hop / sr - (0.010 if name == "bass" else 0.002))
            if time < len(x) / sr:
                rows.append((time, name, scaled[k]))
    for time, name, strength in sorted(rows):
        print(f"{time:.4f},{name},{strength:.3f}")


def audio_info(filename):
    data, log = run(filename, "-map", "0:a:0", "-af", "ashowinfo",
                    "-c:a", "pcm_s32le", "-f", "hash", "-hash", "sha256", "-")
    rows = re.findall(r"ashowinfo[^\n]*?\bpts:\s*(-?\d+).*?\bchannels:(\d+).*?"
                      r"\brate:(\d+).*?\bnb_samples:(\d+)", log)
    if not rows:
        raise ValueError("No decoded audio frames with timestamps")
    pts, channels, rate, count = zip(*(map(int, row) for row in rows))
    if len(set(rate)) != 1 or len(set(channels)) != 1:
        raise ValueError("Audio format changed within a stream")
    rate = rate[0]
    steps = [b - a - n for a, b, n in zip(pts, pts[1:], count)]
    return dict(rate=rate, channels=channels[0], samples=sum(count),
                start_s=pts[0] / rate, end_s=(pts[-1] + count[-1]) / rate,
                max_gap_samples=max(map(abs, steps), default=0),
                pcm_s32le=data.decode("ascii").strip().split("=")[-1])


def video_info(filename):
    _, log = run(filename, "-map", "0:v:0", "-vf", "showinfo=checksum=0",
                 "-fps_mode", "passthrough", "-f", "null", "-")
    meta = re.search(r"config in time_base:\s*(\d+/\d+),\s*frame_rate:\s*(\d+/\d+)", log)
    rows = re.findall(r"showinfo[^\n]*?\bn:\s*\d+\s+pts:\s*(-?\d+).*?\bs:(\d+x\d+)", log)
    if not meta or not rows:
        raise ValueError("No decoded video frames with readable FFmpeg timestamps")
    tb, fps = map(Fraction, meta.groups())
    if fps <= 0:
        raise ValueError("Cannot determine nominal frame rate")
    pts = [int(row[0]) * tb for row in rows]
    errors = [abs(b - a - 1 / fps) for a, b in zip(pts, pts[1:])]
    return dict(size=sorted({row[1] for row in rows}), frames=len(pts), nominal_fps=str(fps),
                start_s=float(pts[0]), estimated_end_s=float(pts[-1] + 1 / fps),
                max_interval_error_ms=round(float(max(errors, default=0)) * 1000, 6))


def check(source, export):
    a, b = audio_info(source), audio_info(export)
    v = video_info(export)
    same = all(a[key] == b[key] for key in ("pcm_s32le", "rate", "channels", "samples"))
    print(json.dumps(dict(source_audio=a, export_audio=b, export_video=v,
                          same_decoded_audio=same,
                          audio_start_delta_ms=round(1000 * (b["start_s"] - a["start_s"]), 6),
                          audio_end_delta_ms=round(1000 * (b["end_s"] - a["end_s"]), 6)),
                     indent=2))
    print("Decode completed. Check timestamps, picture, beat sync and playback separately.")
    if not same:
        print("Decoded audio differs. Check any intentional transcoding or speed changes.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    find = modes.add_parser("beats", help="Candidate accents for short edits, requires NumPy")
    find.add_argument("source")
    find.add_argument("--gap", type=float, default=0.16, help="Minimum seconds between peaks per band")
    compare = modes.add_parser("check", help="Decode export and compare first audio streams")
    compare.add_argument("source")
    compare.add_argument("export")
    args = parser.parse_args()
    try:
        if args.mode == "beats":
            if args.gap <= 0:
                parser.error("Gap must be positive")
            beats(args.source, args.gap)
        else:
            check(args.source, args.export)
    except (ValueError, ImportError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
