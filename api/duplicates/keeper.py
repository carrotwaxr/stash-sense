"""Pairwise keeper rules for duplicate detection v2 (#130).

`better(a, b)` says which of two files is the better one to keep and why. The rules, in order: a rip loses;
an AI upscale loses to the original (unless the upscale policy is "none"); more effective detail; a disfavored
codec or container loses a near tie; bits per pixel; frame rate; duration (duplicates only); container. Reasons
are short plain sentences and only the disfavored rule may name a codec.

How upscales are found and treated comes from `UpscaleRules`, built from the user's curation settings.
"""

import functools
import os
import re
from collections.abc import Iterable
from dataclasses import dataclass

# Relative compression efficiency against h264 (a kb/s of hevc carries 1.6x the detail of a kb/s of h264).
CODEC_EFF = {"hevc": 1.6, "av1": 1.7, "vp9": 1.4, "h264": 1.0, "vc1": 0.8, "wmv3": 0.8, "mpeg4": 0.6, "msmpeg4v3": 0.6,
             "msmpeg4v2": 0.55, "wmv2": 0.55, "wmv1": 0.5, "rv40": 0.7, "rv30": 0.6, "mpeg2video": 0.5, "mpeg1video": 0.4}
UNKNOWN_CODEC_EFF = 0.8
ENCODER_RE = re.compile(r"topaz|tvai|video ai", re.I)  # always on, whatever the patterns say
GOOD_CONTAINERS = {"mp4", "m4v", "mkv"}
UPSCALE_CODECS = {"av1"}  # the size/pixel guess is only trusted for av1; hevc and vp9 releases at HD are real

DETAIL_BAND = 1.15
BPP_BAND = 1.25
FPS_RATIO = 1.2
DURATION_GAP = 60.0
BITS_PER_PIXEL_FLOOR = 0.08  # bits per pixel per frame a file needs to hold its resolution
SPLIT_FIRST_RATIO = 1.5  # a contained pair whose long file is this much longer than the short one is a multi-scene file
UPSCALE_PIXEL_RATIO = 1.2

# How the keeper treats an AI upscale:
#   none           an upscale is just another copy; quality alone decides
#   keep_original  an upscale always loses to an original, and only the winner is kept
#   keep_both      an upscale loses to an original, and the best original and the best upscale are both kept
UPSCALE_POLICIES = ("none", "keep_original", "keep_both")
DEFAULT_UPSCALE_POLICY = "none"
# Each pattern is a case-insensitive regex searched in the file name, or in the whole path when it contains a
# "/". A pattern that is not a valid regex is matched as plain text. `_\d{3,4}p_\d{8}` is the Topaz Video AI
# stamp (`_2160p_20240131`), `_scale_\d+(\.\d+)?x` the older Topaz Video Enhance AI one (`_scale_2x_ahq-12`).
# The last one is the folder rule: an "/upscaled/" folder, unless "/originals" is in the path too.
DEFAULT_UPSCALE_PATTERNS = (
    "upscal", "topaz", "tvai", "starlight", "proteus", r"\bai[ -]?enhanced", r"_\d{3,4}p_\d{8}",
    r"_scale_\d+(\.\d+)?x", r"^(?!.*/originals).*/upscaled/",
)


def split_patterns(value) -> tuple[str, ...]:
    """Patterns from a comma-separated string (or a list). A comma inside (), [] or {} belongs to its pattern,
    as does a comma after a backslash, so `_\\d{3,4}p` stays whole. Blanks and repeats are dropped."""
    if value is None:
        return ()
    if isinstance(value, (list, tuple)):
        items = [str(v) for v in value]
    else:
        items, buf, depth, escaped = [], [], 0, False
        for ch in str(value):
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch in "([{":
                depth += 1
            elif ch in ")]}":
                depth = max(0, depth - 1)
            elif ch == "," and depth == 0:
                items.append("".join(buf))
                buf = []
                continue
            buf.append(ch)
        items.append("".join(buf))
        # an unclosed bracket swallowed later commas: such a piece is no regex, so split it plainly
        items = [part for item in items for part in (item.split(",") if "," in item and not _valid(item)
                                                     else [item])]
    out: list[str] = []
    for item in items:
        s = item.strip()
        if s and s not in out:
            out.append(s)
    return tuple(out)


def _valid(pattern: str) -> bool:
    try:
        re.compile(pattern)
    except re.error:
        return False
    return True


@functools.lru_cache(maxsize=32)
def _compiled(patterns: tuple[str, ...]) -> tuple[tuple[re.Pattern, ...], tuple[re.Pattern, ...]]:
    """(file name patterns, path patterns)."""
    name, path = [], []
    for p in patterns:
        try:
            rx = re.compile(p, re.I)
        except re.error:
            rx = re.compile(re.escape(p), re.I)
        (path if "/" in p else name).append(rx)
    return tuple(name), tuple(path)


@dataclass(frozen=True)
class UpscaleRules:
    """The user's upscale settings: the policy, the name patterns and the codec-and-size guess."""

    policy: str = DEFAULT_UPSCALE_POLICY
    patterns: tuple[str, ...] = DEFAULT_UPSCALE_PATTERNS
    codec_guess: bool = False

    def name_match(self, basename: str) -> bool:
        return any(rx.search(basename) for rx in _compiled(self.patterns)[0])

    def path_match(self, path: str) -> bool:
        return any(rx.search(path) for rx in _compiled(self.patterns)[1])


DEFAULT_UPSCALE_RULES = UpscaleRules()


@dataclass(frozen=True)
class FileFeatures:
    key: str  # oshash; the identity a pick is stored by
    codec: str
    width: int
    height: int
    bit_rate: int
    fps: float
    duration: float
    size: int
    ext: str
    upscale_name: bool = False
    upscale_path: bool = False
    encoder: str = ""
    rip: bool = False  # filled by #133

    @classmethod
    def from_stash_file(cls, f: dict, upscale: UpscaleRules = DEFAULT_UPSCALE_RULES) -> "FileFeatures":
        """Features of a Stash file; `upscale.patterns` decide the two upscale flags."""
        path = f.get("path") or ""
        base = f.get("basename") or os.path.basename(path)
        key = ""
        for fp in f.get("fingerprints") or []:
            if fp.get("type") == "oshash":
                key = fp.get("value") or ""
                break
        return cls(
            key=key,
            codec=(f.get("video_codec") or "").lower(),
            width=int(f.get("width") or 0),
            height=int(f.get("height") or 0),
            bit_rate=int(f.get("bit_rate") or 0),
            fps=float(f.get("frame_rate") or 0),
            duration=float(f.get("duration") or 0),
            size=int(f.get("size") or 0),
            ext=os.path.splitext(base)[1].lstrip(".").lower(),
            upscale_name=upscale.name_match(base),
            upscale_path=upscale.path_match(path),
            encoder=f.get("encoder") or "",
        )


def _px(f: FileFeatures) -> int:
    return (f.width or 0) * (f.height or 0)


def is_upscale(f: FileFeatures, siblings: list[FileFeatures], *, codec_guess: bool = False) -> bool:
    """Whether `f` looks like an AI upscale of one of its siblings (`f` itself in the list is ignored).

    The name and path flags and the encoder tag always count. `codec_guess` adds the guess from codec and size:
    an av1 file with 1.2x the pixels of every non-av1 sibling, or larger than every sibling."""
    if f.upscale_name or f.upscale_path or (f.encoder and ENCODER_RE.search(f.encoder)):
        return True
    if not codec_guess or f.codec not in UPSCALE_CODECS:
        return False
    others = [s for s in siblings if s is not f and not (f.key and s.key == f.key)]
    plain = [s for s in others if s.codec not in UPSCALE_CODECS]
    if not plain:
        return False
    px = _px(f)
    return all(px >= UPSCALE_PIXEL_RATIO * _px(s) for s in plain) or all(f.size > s.size for s in others)


def _detail(f: FileFeatures) -> tuple[float, float]:
    """(effective detail in pixels, bits per pixel per frame). A file with no bitrate counts at its pixels."""
    px = _px(f)
    fps = f.fps or 30.0
    kb = (f.bit_rate or 0) / 1000 * CODEC_EFF.get(f.codec, UNKNOWN_CODEC_EFF)
    if not kb:
        return float(px), 0.0
    eff = min(px, kb * 1000 / (fps * BITS_PER_PIXEL_FLOOR))
    return eff, (kb * 1000 / (px * fps) if px else 0.0)


def effective_detail(f: FileFeatures) -> tuple[float, float]:
    """Public name for `_detail`: (effective detail in pixels, bits per pixel per frame)."""
    return _detail(f)


def _describe(f: FileFeatures) -> str:
    rate = f"{f.bit_rate / 1e6:.1f} Mbps" if f.bit_rate else "unknown bitrate"
    return f"{f.width}x{f.height} at {rate}"


def better(
    a: FileFeatures,
    b: FileFeatures,
    *,
    kind: str = "duplicate",
    disfavored_codecs: frozenset[str] | set[str] = frozenset(),
    disfavored_containers: frozenset[str] | set[str] = frozenset(),
    siblings: list[FileFeatures] | None = None,
    upscale: UpscaleRules = DEFAULT_UPSCALE_RULES,
) -> tuple[str, str]:
    """Which of two files to keep: ("a" | "b" | "tie", reason). `siblings` is the whole set for `is_upscale`."""

    def win(a_wins: bool, reason: str) -> tuple[str, str]:
        return ("a" if a_wins else "b"), reason

    # 1. a rip loses
    if a.rip != b.rip:
        return win(b.rip, "keeps the clean file: the other file is a rip")

    # 2. an upscale loses to the original (not under the "none" policy)
    if upscale.policy != "none":
        ua = is_upscale(a, siblings if siblings is not None else [b], codec_guess=upscale.codec_guess)
        ub = is_upscale(b, siblings if siblings is not None else [a], codec_guess=upscale.codec_guess)
        if ua != ub:
            return win(ub, "keeps the original: the other file is an AI upscale")

    # 3. effective detail
    (ea, ba), (eb, bb) = _detail(a), _detail(b)
    if max(ea, eb) > DETAIL_BAND * min(ea, eb):
        w, lo = (a, b) if ea > eb else (b, a)
        return win(w is a, f"more effective detail ({_describe(w)} beats {_describe(lo)})")

    # 4. disfavored codec or container, inside the detail band only
    da, db = a.codec in disfavored_codecs, b.codec in disfavored_codecs
    if da != db:
        loser = a if da else b
        return win(db, f"avoids {loser.codec}: the other file has about the same detail")
    ca, cb = a.ext in disfavored_containers, b.ext in disfavored_containers
    if ca != cb:
        loser = a if ca else b
        return win(cb, f"avoids the .{loser.ext} container: the other file has about the same detail")

    # 5. bits per pixel
    if ba > 0 and bb > 0 and max(ba, bb) > BPP_BAND * min(ba, bb):
        return win(ba > bb, "more bits per pixel at about the same detail (cleaner, fewer blocks)")

    # 6. frame rate
    if a.fps > 0 and b.fps > 0 and max(a.fps, b.fps) >= FPS_RATIO * min(a.fps, b.fps):
        w = a if a.fps > b.fps else b
        return win(w is a, f"same picture at a higher frame rate ({w.fps:g} fps)")

    # 7. duration (a contained file inside a longer one says nothing about length)
    if kind == "duplicate" and abs(a.duration - b.duration) > DURATION_GAP:
        w = a if a.duration > b.duration else b
        return win(w is a, f"same picture, {abs(a.duration - b.duration) / 60:.1f} min longer (more complete)")

    # 8. container
    ga, gb = a.ext in GOOD_CONTAINERS, b.ext in GOOD_CONTAINERS
    if ga != gb:
        return win(ga, "same picture; the better container")

    return "tie", "practically equal: either is fine"


@dataclass
class KeeperSuggestion:
    keep: list[str]  # FileFeatures.key, best first
    delete: list[str]
    reason: str  # one sentence shown on the card
    flags: list[str]  # supercut_candidate, longer_kept, upscale_pair, held_unhealthy, tie, split_first, excerpt
    held: bool = False


BAD_HEALTH = frozenset({"suspect", "missing"})
SUPERCUT_MIN_GAP = 60.0
SUPERCUT_FRACTION = 0.05

# What to do when the best file is clearly shorter than another copy (the "longer copy" setting):
#   keep_both    keep the best file and the longest, since the longest may hold extra content
#   keep_longer  keep the longest alone unless the best file has LONGER_DETAIL_RATIO times its detail
LONGER_COPY_POLICIES = ("keep_both", "keep_longer")
DEFAULT_LONGER_COPY = "keep_both"
LONGER_DETAIL_RATIO = 2.0   # 124846: 432p wmv2 vs 352p h264 is 1.51x, and the owner keeps the longer

# A long file whose scene has a stash-box ID is one known scene, not an unsplit multi-scene file, so a shorter file
# inside it is an excerpt (card 124869: a 310 s clip of a 2886 s scene). StashDB sometimes lists a whole movie as one
# "scene", so the file must also be no longer than this. Job 532 (2026-12-05) at 90 minutes made 38 excerpt cards:
# the longest real scenes ran 3417 s, while 13 long files were movies of 3700 to 5370 s whose scenes would have merged
# into the movie and been deleted.
# The stash-box ID is required: job 536 (2026-12-07) ran without it and made 22 excerpt cards whose long files had
# none, among them full movies just under the cap (Anal Vision 26, 3590 s, 124713; Black Teen Punishment #2 Part 1,
# 3526 s, holding two scenes, 117539/124707), a compilation (BBC Destruction Mix, 117538), a file holding another
# performer's scene (117467) and short files only 60% inside the long one (124568, 124602, 124688).
EXCERPT_MAX_LONG_S = 3600.0
# A shorter file in a stash-curator split group was cut on purpose, so it is never an excerpt (cards 124626, 124682)
SPLIT_CUT_GROUP = "[curator] Split Cuts"


def known_single_scene(scene: dict, duration: float) -> bool:
    """Whether a file of this Stash scene (review shape, with ``stash_ids``) is one known scene."""
    has_id = any(s.get("stash_id") for s in scene.get("stash_ids") or [])
    return has_id and 0 < duration <= EXCERPT_MAX_LONG_S


def single_scene_keys(files: Iterable[tuple[FileFeatures, dict]]) -> frozenset[str]:
    """Keys of the (file, its scene) pairs whose file is one known scene: ``suggest``'s ``single_scene``."""
    return frozenset(f.key for f, scene in files if known_single_scene(scene, f.duration))


def is_split_cut(scene: dict) -> bool:
    """Whether this Stash scene (review shape, with ``groups``) is a split cut made by stash-curator."""
    return any((g.get("group") or {}).get("name") == SPLIT_CUT_GROUP for g in scene.get("groups") or [])


def split_cut_keys(files: Iterable[tuple[FileFeatures, dict]]) -> frozenset[str]:
    """Keys of the (file, its scene) pairs whose scene is a split cut: ``suggest``'s ``split_cuts``."""
    return frozenset(f.key for f, scene in files if is_split_cut(scene))


def _sentence(why: str) -> str:
    if why.startswith(("keeps", "avoids")):
        return why[0].upper() + why[1:]
    return f"Keeps the best copy: {why}"


def suggest(
    files: list[FileFeatures],
    *,
    kind: str = "duplicate",
    health: dict[str, str] | None = None,
    disfavored_codecs: frozenset[str] | set[str] = frozenset(),
    disfavored_containers: frozenset[str] | set[str] = frozenset(),
    upscale: UpscaleRules = DEFAULT_UPSCALE_RULES,
    longer_copy: str = DEFAULT_LONGER_COPY,
    single_scene: frozenset[str] = frozenset(),
    split_cuts: frozenset[str] = frozenset(),
) -> KeeperSuggestion:
    """Which files of a duplicate set to keep. Sorted by key first, so the card order never matters.

    ``single_scene`` holds the keys of files known to be one scene (``single_scene_keys``): a contained set whose
    long file is one of them deletes its shorter files as excerpts instead of waiting for a split, unless one of the
    shorter files is in ``split_cuts`` (``split_cut_keys``)."""
    fs = sorted(files, key=lambda f: f.key)
    health = health or {}
    kw = dict(kind=kind, disfavored_codecs=disfavored_codecs, disfavored_containers=disfavored_containers,
              siblings=fs, upscale=upscale)

    def failed(f: FileFeatures) -> bool:
        return health.get(f.key, "ok") in BAD_HEALTH

    def fold(pool: list[FileFeatures]) -> FileFeatures:
        champ = pool[0]
        for f in pool[1:]:
            if better(champ, f, **kw)[0] == "b":  # a tie keeps the current champion
                champ = f
        return champ

    def result(keep: list[FileFeatures], reason: str, flags: list[str]) -> KeeperSuggestion:
        kept = {f.key for f in keep}
        return KeeperSuggestion([f.key for f in keep], [f.key for f in fs if f.key not in kept], reason, flags)

    def _excerpt(long_: FileFeatures, shorts: list[FileFeatures]) -> KeeperSuggestion:
        """The long file is one known scene: every shorter file is an excerpt of it and goes, unless the best one is
        clearly better (twice the detail under keep_longer, the plain rules under keep_both); then nothing goes."""
        pool = [f for f in shorts if not failed(f)]
        if pool:
            best = fold(pool)
            if longer_copy == "keep_longer":
                better_short = _detail(best)[0] >= LONGER_DETAIL_RATIO * _detail(long_)[0]
            else:
                better_short = better(best, long_, **kw)[0] == "a"
            if better_short:
                return result([long_, *shorts], "The shorter file is an excerpt of a single scene but better "
                                                "quality, so every file is kept.", ["excerpt"])
        if len(shorts) > 1:
            reason = ("The shorter files are excerpts of a single scene: they merge into the longer scene and are "
                      "deleted.")
        else:
            reason = "The shorter file is an excerpt of a single scene: it merges into the longer scene and is deleted."
        return result([long_], reason, ["excerpt"])

    healthy =[f for f in fs if not failed(f)]
    if not healthy:
        return KeeperSuggestion([f.key for f in fs], [], "No file passed its health check, so nothing is deleted.",
                                ["held_unhealthy"], held=True)

    # contained: the long file holds extra content and is never deleted. Any number of files: the short scene may
    # hold an original and its upscale (card 124557, 2026-12-04, fell through to the duplicate rules and offered to
    # delete both files of a split scene in favour of the full movie).
    if kind == "contained" and len(fs) >= 2:
        by_length = sorted(fs, key=lambda f: (f.duration, f.key))
        long_, short = by_length[-1], by_length[-2]
        if failed(long_):
            return result(fs, "The longer file failed its health check, so every file is kept.", [])
        shorts = [f for f in fs if f is not long_]
        if (long_.duration >= SPLIT_FIRST_RATIO * short.duration and long_.key in single_scene
                and not any(f.key in split_cuts for f in shorts)):
            return _excerpt(long_, shorts)
        if long_.duration >= SPLIT_FIRST_RATIO * short.duration:
            return result(fs, "Split the longer file first: it probably holds several scenes. "
                              "Every file is kept until then.", ["split_first"])
        if len(fs) > 2:
            return result(fs, "A re-cut with several shorter copies: nothing is deleted, pick the files to keep.",
                          [])
        if failed(short):
            return result([long_], "Its content is inside the longer file, and the shorter file failed its health "
                                   "check.", [])
        if better(short, long_, **kw)[0] == "a":
            return result([short, long_], "The shorter file is better quality and the longer one holds extra "
                                          "content, so both are kept.", [])
        return result([long_], "Its content is inside the longer file at equal or better quality.", [])

    flags: list[str] = []
    prefix = ""
    best_overall = fold(fs)

    if upscale.policy == "keep_both":
        ups = [f for f in healthy if is_upscale(f, fs, codec_guess=upscale.codec_guess)]
        originals = [f for f in healthy if f not in ups]
    else:
        ups = originals = []
    if ups and originals:
        keep = [fold(originals), fold(ups)]
        flags.append("upscale_pair")
        reason = "Keeps the best original and the best AI upscale; the other copies are worse."
        return result(keep, reason, flags)

    champ = fold(healthy)
    if champ is not best_overall:
        prefix = "The best file failed its health check, so the next best is kept. "
    others = [f for f in healthy if f is not champ]
    if others:
        runner = fold(others)
        who, why = better(champ, runner, **kw)
        if any(better(champ, o, **kw)[0] == "tie" for o in others):
            flags.append("tie")
        reason = _sentence(why) if who != "tie" else "Practically equal files: keeps one, either is fine."
    else:
        reason = "Keeps the only file that passed its health check."
    keep = [champ]

    if kind == "duplicate":
        longest = max(healthy, key=lambda f: f.duration)  # first by key on equal durations
        if champ.duration < longest.duration - max(SUPERCUT_MIN_GAP, SUPERCUT_FRACTION * longest.duration):
            if longer_copy == "keep_longer" and _detail(champ)[0] < LONGER_DETAIL_RATIO * _detail(longest)[0]:
                flags.append("longer_kept")
                reason = ("Keeps the longer file alone: it holds more content and the shorter copy is not much "
                          "better.")
                return result([longest], reason, flags)
            keep.append(longest)
            flags.append("supercut_candidate")
            reason += " The longest file is kept too because it may hold extra content."
    return result(keep, prefix + reason, flags)
