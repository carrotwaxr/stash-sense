"""Frame check for a duplicate pair (#130): are the two files the same picture where their audio lines up?

Different scenes can share a soundtrack (one production's DJ music under different footage), so audio alone calls
them copies. At a few points of the aligned stretch, one frame of file a is compared with every frame of file b in a
3 s window around the aligned moment, by an 8x8 difference hash after cropping black bars. The distance at a point
is the closest b frame's Hamming distance (of 64). Real copies land at 0-11, different footage at 16-34 (production,
2026-12-04); ``verdict`` sets the thresholds.

Commands run one after another under the user's nice and thread settings (``media_exec.media_job_command``), so a
spinning disk is never seeked in parallel.
"""
from __future__ import annotations

import re
from typing import Awaitable, Callable

import numpy as np

from media_exec import media_job_command, run_command

TIMEOUT = 120            # one 2-3 s decode after a seek
MIN_SPAN_S = 30.0        # a shorter aligned stretch is not checked
CROP_SECONDS = 2.0       # cropdetect runs over this much from the decode start
A_SECONDS, A_FPS = 0.5, 2     # file a: the first frame at the point
B_WINDOW, B_FPS = 1.5, 4      # file b: frames from this far either side of the aligned moment
_CROP = re.compile(r"crop=(\d+:\d+:\d+:\d+)")

# (exit code, stdout bytes, stderr text)
Run = Callable[[list], Awaitable[tuple]]


async def _default_run(args: list) -> tuple:
    try:
        res = await run_command(media_job_command(args), timeout=TIMEOUT)
    except TimeoutError:
        return 1, b"", "timed out"
    except OSError as e:
        return 1, b"", f"could not run {args[0]}: {e}"
    return res.returncode, res.stdout, res.stderr.decode("utf-8", "replace")


def dhash(raw: bytes) -> np.ndarray:
    """(n, 64) bool difference hashes from raw 9x8 gray frames: is each pixel darker than its right neighbour."""
    a = np.frombuffer(raw, dtype=np.uint8)
    n = len(a) // 72
    g = a[:n * 72].reshape(n, 8, 9).astype(np.int16)
    return (g[:, :, 1:] > g[:, :, :-1]).reshape(n, 64)


async def _crop(path: str, start: float, run: Run) -> str | None:
    """cropdetect's last crop (w:h:x:y) over CROP_SECONDS from ``start``, or None."""
    _, _, err = await run(["ffmpeg", "-nostdin", "-ss", f"{start:.2f}", "-i", path, "-t", f"{CROP_SECONDS:g}", "-an",
                           "-vf", "cropdetect=limit=24:round=2:reset=0", "-f", "null", "-"])
    found = _CROP.findall(err or "")
    return found[-1] if found else None


async def _hashes(path: str, start: float, length: float, fps: int, run: Run) -> np.ndarray:
    start = max(0.0, start)
    crop = await _crop(path, start, run)
    vf = (f"crop={crop}," if crop else "") + f"fps={fps},scale=9:8:flags=area,format=gray"
    code, out, _ = await run(["ffmpeg", "-nostdin", "-v", "error", "-ss", f"{start:.2f}", "-i", path,
                              "-t", f"{length:g}", "-an", "-vf", vf, "-f", "rawvideo", "-"])
    return dhash(out or b"") if not code else dhash(b"")


async def frame_distances(path_a: str, path_b: str, span_a, offset_s: float, run: Run | None = None,
                          points: int = 4) -> list[int]:
    """Distances (of 64) at ``points`` moments spread evenly inside ``span_a`` ([start, end] seconds of file a),
    where b time = a time + ``offset_s``. A point where either file decodes no frame is skipped, so the list can be
    shorter; it is empty when the span is under MIN_SPAN_S.

    Paths are local to the sidecar. ``run`` takes an argv list and returns ``(exit code, stdout bytes, stderr
    text)``; it defaults to running the command under the media job nice and thread settings.
    """
    run = run or _default_run
    lo, hi = float(span_a[0]), float(span_a[1])
    if hi - lo < MIN_SPAN_S:
        return []
    out = []
    for k in range(1, points + 1):
        t = lo + (hi - lo) * k / (points + 1)
        ha = await _hashes(path_a, t, A_SECONDS, A_FPS, run)
        if not len(ha):
            continue
        hb = await _hashes(path_b, t + offset_s - B_WINDOW, 2 * B_WINDOW, B_FPS, run)
        if not len(hb):
            continue
        out.append(int((hb != ha[0]).sum(axis=1).min()))
    return out
