"""The frame check for #130 duplicate pairs, run against a fake ffmpeg."""
import numpy as np

from duplicates import frames


def _picture(seed):
    """A 9x8 gray frame for one second of a fake video."""
    return np.random.default_rng(seed).integers(0, 256, (8, 9), dtype=np.uint8)


class FakeFfmpeg:
    """Each path is a video whose picture changes every second: second s of ``path`` shows _picture(seed(path, s)).

    ``crop`` is what cropdetect prints per path; ``empty`` paths decode no frames."""

    def __init__(self, seeds, crop=None, empty=()):
        self.seeds, self.crop, self.empty = seeds, crop or {}, set(empty)
        self.calls = []

    async def __call__(self, args):
        self.calls.append(args)
        path = args[args.index("-i") + 1]
        start = float(args[args.index("-ss") + 1])
        length = float(args[args.index("-t") + 1])
        vf = args[args.index("-vf") + 1]
        if "cropdetect" in vf:
            c = self.crop.get(path)
            return 0, b"", f"[Parsed_cropdetect_0 @ 0x1] x1:0 crop={c}\n" if c else ""
        if path in self.empty:
            return 1, b"", "decode error"
        fps = int(vf.split("fps=")[1].split(",")[0])
        out = b"".join(_picture(self.seeds[path](int(start + i / fps))).tobytes() for i in range(int(length * fps)))
        return 0, out, ""

    def hash_calls(self):
        return [c for c in self.calls if "cropdetect" not in c[c.index("-vf") + 1]]


async def test_the_same_picture_at_an_offset_is_distance_zero():
    # b is a with 100 s of something else in front
    run = FakeFfmpeg({"a": lambda s: s, "b": lambda s: s - 100})
    d = await frames.frame_distances("a", "b", [0, 500], 100.0, run=run)
    assert d == [0, 0, 0, 0]
    starts = [(c[c.index("-i") + 1], float(c[c.index("-ss") + 1])) for c in run.hash_calls()]
    # 4 points at 20/40/60/80% of the span; b searched from 1.5 s before the aligned moment
    assert starts == [("a", 100.0), ("b", 198.5), ("a", 200.0), ("b", 298.5),
                      ("a", 300.0), ("b", 398.5), ("a", 400.0), ("b", 498.5)]


async def test_different_footage_is_far():
    run = FakeFfmpeg({"a": lambda s: s, "b": lambda s: 10_000 + s})
    d = await frames.frame_distances("a", "b", [0, 500], 0.0, run=run)
    assert len(d) == 4 and min(d) >= 15


async def test_crop_from_cropdetect_goes_into_the_decode():
    run = FakeFfmpeg({"a": lambda s: s, "b": lambda s: s}, crop={"a": "640:352:0:64"})
    await frames.frame_distances("a", "b", [0, 500], 0.0, run=run, points=1)
    vf = {c[c.index("-i") + 1]: c[c.index("-vf") + 1] for c in run.hash_calls()}
    assert vf["a"].startswith("crop=640:352:0:64,") and vf["b"].startswith("fps=")


async def test_a_point_without_frames_is_skipped():
    run = FakeFfmpeg({"a": lambda s: s, "b": lambda s: s}, empty={"b"})
    assert await frames.frame_distances("a", "b", [0, 500], 0.0, run=run) == []


async def test_a_short_span_is_not_checked():
    run = FakeFfmpeg({"a": lambda s: s, "b": lambda s: s})
    assert await frames.frame_distances("a", "b", [10, 20], 0.0, run=run) == []
    assert run.calls == []


def test_dhash_bits():
    g = np.tile(np.arange(9, dtype=np.uint8), (8, 1))        # brightness rising left to right: every bit set
    assert frames.dhash(g.tobytes()).tolist() == [[True] * 64]
    assert frames.dhash(g.tobytes() + g[:, ::-1].tobytes())[1].sum() == 0
    assert frames.dhash(b"").shape == (0, 64)


async def test_seek_never_goes_negative():
    run = FakeFfmpeg({"a": lambda s: s, "b": lambda s: s + 40})
    # the point is 30 s into a, the aligned moment 10 s before b starts
    await frames.frame_distances("a", "b", [0, 60], -40.0, run=run, points=1)
    assert [float(c[c.index("-ss") + 1]) for c in run.hash_calls()] == [30.0, 0.0]
