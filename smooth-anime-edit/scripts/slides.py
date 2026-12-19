"""Monotone two-panel slide and optional optical-flow measurements of short shots."""
import argparse
import math


def slide(t, start, peak, end, distance):
    """Return outgoing and incoming origins. Use -width for a slide to the left.

    All times use the same unit. Peak is the time of maximum velocity.
    The integral of smoothstep gives continuous velocity and acceleration.
    Round the outgoing position once, then subtract distance for the second layer.
    """
    if not start < peak < end:
        raise ValueError("Expected start < peak < end")

    def ramp(u):
        return u**3 * (2.0 - u)

    ratio = (peak - start) / (end - start)
    if t <= start:
        p = 0.0
    elif t >= end:
        p = 1.0
    elif t <= peak:
        p = ratio * ramp((t - start) / (peak - start))
    else:
        p = 1 - (1 - ratio) * ramp((end - t) / (end - peak))
    x = distance * p
    return x, x - distance


def trace(cap, start, end, fps):
    """Estimate dominant motion across a short constant-frame-rate interval."""
    import cv2 as cv
    import numpy as np

    lo, hi = round(start * fps), round(end * fps)
    if not 0 <= lo < hi:
        raise ValueError("Choose an interval of at least one frame")
    cap.set(cv.CAP_PROP_POS_FRAMES, lo)
    prev = None
    steps = []
    for _ in range(lo, hi + 1):
        ok, frame = cap.read()
        if not ok:
            raise ValueError("Interval outside video or decode failure")
        h, w = frame.shape[:2]
        k = 360 / max(h, w)
        gray = cv.resize(cv.cvtColor(frame, cv.COLOR_BGR2GRAY),
                         (round(w * k), round(h * k)), interpolation=cv.INTER_AREA)
        h, w = gray.shape
        old, prev = prev, gray
        if old is None:
            continue
        p = cv.goodFeaturesToTrack(old, 150, 0.015, 7)
        if p is None or len(p) < 8:
            continue
        q, good, err = cv.calcOpticalFlowPyrLK(old, gray, p, None, winSize=(25, 25))
        if q is None:
            continue
        mask = (good[:, 0] > 0) & (err[:, 0] < 35)
        if mask.sum() < 8:
            continue
        m, inliers = cv.estimateAffinePartial2D(p[mask], q[mask], ransacReprojThreshold=2.5)
        if m is None or inliers.sum() < max(6, 0.45 * mask.sum()):
            continue
        scale = math.hypot(m[0, 0], m[1, 0])
        angle = math.degrees(math.atan2(m[1, 0], m[0, 0]))
        if abs(angle) > 9 or not 0.6 < scale < 1.65:
            continue
        delta = m @ [w / 2, h / 2, 1] - [w / 2, h / 2]
        steps.append([*(100 * delta / [w, h]), angle, 100 * math.log(scale)])
    print(f"{start:.3f}-{end:.3f}s  tracked {len(steps)}/{hi - lo} frame pairs")
    if not steps:
        print("  No reliable motion. Inspect manually.")
        return
    a = np.array(steps)
    dx, dy, angle, log_zoom = a.sum(axis=0)
    bx, by = (abs(a[:, :2]).sum(axis=0) - abs(a[:, :2].sum(axis=0))) / 2
    print(f"  dx {dx:+.1f}% width, dy {dy:+.1f}% height, reverse travel {bx:.1f}%, {by:.1f}%")
    print(f"  net rotation {angle:+.1f} deg, scale x{math.exp(log_zoom / 100):.2f}")
    if len(steps) < 0.8 * (hi - lo):
        print("  Low coverage. Inspect manually or choose a shorter interval.")


def main():
    parser = argparse.ArgumentParser(description="Estimate apparent motion. Cuts and moving subjects can mislead.")
    parser.add_argument("video")
    parser.add_argument("intervals", nargs="+", help="start:end in seconds, e.g. 1.3:1.65")
    args = parser.parse_args()
    try:
        import cv2 as cv
    except ImportError:
        parser.error("Motion analysis requires opencv-python or opencv-python-headless and NumPy")
    cap = cv.VideoCapture(args.video)
    try:
        fps = cap.get(cv.CAP_PROP_FPS)
        if not cap.isOpened() or not fps > 0:
            parser.error("Cannot open video or read its frame rate")
        for interval in args.intervals:
            start, end = map(float, interval.split(":"))
            trace(cap, start, end, fps)
    except ValueError as exc:
        parser.error(str(exc))
    finally:
        cap.release()


if __name__ == "__main__":
    main()
