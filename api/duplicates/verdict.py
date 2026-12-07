"""Verdict and pair class from audio, sprite, keyframe and frame evidence (#130).

``verdict`` is stash-curator's ``dupecheck.verdict`` (SAME / DIFFERENT / REVIEW), with the
content index's keyframe match fraction and a matching frame check counted as picture
evidence next to the sprite score. ``pair_class`` adds what the verdict alone cannot say: a
re-scored or dubbed copy, a scene inside a longer file, a pair whose metadata contradicts the
files, different footage under one soundtrack.
"""
from dataclasses import asdict, dataclass
from statistics import median
from urllib.parse import urlparse

from duplicates.keeper import SPLIT_FIRST_RATIO
from duplicates.sprites import SPRITE_STRONG, SPRITE_WEAK

# Audio bit-error rate over the best offset (measured on the owner's library, 2026-10):
# the same recording 0.04-0.2, unrelated 0.45+, and 0.3-0.4 is grey: often different scenes
# of one production sharing a music bed. Values are dupecheck's, validated 2026-10-13.
AUDIO_STRONG = 0.20      # below this audio alone decides SAME
AUDIO_SAME = 0.30        # 0.20-0.30 needs some picture support
AUDIO_DIFF = 0.40        # above this the audio is foreign

# Keyframe match fraction (content index video match): duplicates 0.25-1.0, other scenes
# from the same studio <= 0.03. Set between those, at the same tiers as the sprite score.
KEYFRAME_STRONG = 0.15   # counts like strong sprites
KEYFRAME_WEAK = 0.05     # counts like weak sprites
# The fraction is matched / comparable keyframes, so on sparse-keyframe rips one shared frame scores 1.0. Consecutive
# cuts of one DVD share a few frames at the seam, at an offset of about one file's length (2026-11-20 run: 195 of
# 218 metadata-sourced language_variant cards). Keyframes count only over a real overlap.
KEYFRAME_MIN_WINDOW = 0.5    # the offset must line up at least this much of the shorter file
KEYFRAME_MIN_MATCHED = 3
# Keyframes that disagree: this many comparable over a real window, almost none matching (114799: 1 of ~111).
KEYFRAME_MIN_COMPARABLE = 20

# A partial index overlap (see _partial_class); vetted against the 180 partial pairs of 2026-11-20.
RECUT_COVER = 0.6            # both files at least this much shared: one scene
PARTIAL_SHORT_COVER = 0.5    # with strong evidence, this much of the shorter file shared: one scene
SAME_RUNTIME = 0.98          # with strong evidence, runtimes this close and ...
SAME_RUNTIME_COVER = 0.25    # ... this much shared: the same file (a series' long intro shares ~15% at 0.94)
CONTAINED_RATIO = 1 / SPLIT_FIRST_RATIO   # a longer file than this holds the scene: split first

# Frame check (duplicates.frames): the median 8x8 dHash distance (of 64) between aligned frames of the two files.
# Measured 2026-12-04: real copies 0-11, a 4:3 original vs its zoom-cropped upscale 16-22 (median 21 on the index
# alignment), different footage under one shared soundtrack (Party Hardcore DJ music, Czech Bitch) medians 22-34.
# The veto sits at 24 so a cropped copy goes to review, never away.
FRAME_SAME = 10          # at or below: the same picture, strong picture evidence
FRAME_DIFF = 24          # at or above: different footage, whatever the audio says
FRAME_MIN_POINTS = 3     # fewer compared points say nothing
FRAME_CLASSES = frozenset({"duplicate", "contained", "mislabel", "language_variant"})   # classes the check can veto


@dataclass
class PairEvidence:
    ber: float | None = None
    ber_offset_s: float | None = None
    sprite: tuple[int, int] | None = None        # (d85, d80)
    keyframe_fraction: float | None = None       # content index video match
    keyframe_offset_s: float | None = None
    keyframe_matched: int | None = None          # keyframes behind the fraction
    keyframe_window: float | None = None         # share of the shorter file the offset lines up with the other
    overlap: dict | None = None                  # classify() output when the index has it
    frame_dist: list[int] | None = None          # dHash distances at aligned points (duplicates.frames)
    keyframe_comparable: int | None = None       # keyframes the fraction was taken over
    indexed: bool | None = None                  # both files' whole audio is in the content index and was matched

    def to_dict(self) -> dict:
        return asdict(self)


def frame_median(ev: PairEvidence) -> float | None:
    """The median frame distance over at least FRAME_MIN_POINTS points, else None."""
    if not ev.frame_dist or len(ev.frame_dist) < FRAME_MIN_POINTS:
        return None
    return float(median(ev.frame_dist))


def keyframe_window(dur_a: float | None, dur_b: float | None, offset_s: float) -> float | None:
    """Share of the shorter file that overlaps the other when b time = a time + offset_s; None without durations."""
    if not dur_a or not dur_b:
        return None
    overlap = min(dur_a + offset_s, dur_b) - max(offset_s, 0.0)
    return round(max(0.0, overlap) / min(dur_a, dur_b), 3)


def keyframes(ev: PairEvidence) -> float | None:
    """The keyframe fraction when it measures a real overlap, else None (evidence without a window keeps it)."""
    if ev.keyframe_fraction is None:
        return None
    if ev.keyframe_window is not None and ev.keyframe_window < KEYFRAME_MIN_WINDOW:
        return None
    if ev.keyframe_matched is not None and ev.keyframe_matched < KEYFRAME_MIN_MATCHED:
        return None
    return ev.keyframe_fraction


def _picture(ev: PairEvidence) -> str:
    """'strong', 'weak' or 'none' from the sprite score, the keyframe fraction and the frame check."""
    kf = keyframes(ev)
    if ev.sprite and (ev.sprite[0] >= SPRITE_STRONG[0] or ev.sprite[1] >= SPRITE_STRONG[1]):
        return "strong"
    if kf is not None and kf >= KEYFRAME_STRONG:
        return "strong"
    fm = frame_median(ev)
    if fm is not None and fm <= FRAME_SAME:
        return "strong"
    if ev.sprite and (ev.sprite[0] >= SPRITE_WEAK[0] or ev.sprite[1] >= SPRITE_WEAK[1]):
        return "weak"
    if kf is not None and kf >= KEYFRAME_WEAK:
        return "weak"
    return "none"


def _keyframes_disagree(ev: PairEvidence) -> bool:
    """Enough keyframes compared over a real window, and almost none match: different pictures."""
    f = ev.keyframe_fraction
    if f is None or f >= KEYFRAME_WEAK or (ev.keyframe_window or 0.0) < KEYFRAME_MIN_WINDOW:
        return False
    comparable = ev.keyframe_comparable
    if comparable is None and f > 0 and ev.keyframe_matched:
        comparable = round(ev.keyframe_matched / f)     # evidence from before the count was kept
    return (comparable or 0) >= KEYFRAME_MIN_COMPARABLE


def _index_disagrees(ev: PairEvidence) -> bool:
    """Both files are in the content index, which compared their whole audio and found nothing shared, and the
    picture doesn't show a match: a head match is a shared intro or music bed. Cards 115058-115064 (grey head audio
    between scenes of one DVD) and 114799 (a shared intro at BER 0.151 over keyframes matching 1 of ~111)."""
    if not ev.indexed or ev.overlap or ev.ber is None or _picture(ev) != "none":
        return False
    return ev.ber >= AUDIO_STRONG or _keyframes_disagree(ev)


def _no_video_evidence(ev: PairEvidence) -> bool:
    """No sprite tile matched at all, the frames don't match and the keyframes show nothing (absent, unusable or
    below the weak tier)."""
    if ev.sprite and (ev.sprite[0] > 0 or ev.sprite[1] > 0):
        return False
    fm = frame_median(ev)
    if fm is not None and fm <= FRAME_SAME:
        return False
    kf = keyframes(ev)
    return kf is None or kf < KEYFRAME_WEAK


def verdict(ev: PairEvidence) -> str:
    """SAME / DIFFERENT / REVIEW; audio decides when it can."""
    s = _picture(ev)
    ber = ev.ber
    if ber is not None and ber < AUDIO_STRONG:
        return "SAME"
    if ber is not None and ber < AUDIO_SAME:
        # one production's shared music bed lands here too; with no picture match it is a REVIEW
        return "SAME" if s != "none" else "REVIEW"
    if ber is not None and ber > AUDIO_DIFF:
        return "REVIEW" if s == "strong" else "DIFFERENT"   # strong pictures + foreign audio: re-scored, long intro
    if s == "strong":
        return "SAME"                                       # grey or missing audio, strong pictures
    return "REVIEW"


_ENDPOINT_NAMES = {"stashdb.org": "StashDB", "pmvstash.org": "PMVStash", "fansdb.cc": "FansDB"}


def _endpoint_name(endpoint: str) -> str:
    host = urlparse(endpoint).netloc or endpoint
    return _ENDPOINT_NAMES.get(host, host)


def metadata_conflict(scene_a: dict, scene_b: dict) -> str | None:
    """Why two scenes' metadata cannot describe the same scene, or None. Missing data is not a conflict."""
    ids_a: dict[str, set] = {}
    ids_b: dict[str, set] = {}
    for scene, ids in ((scene_a, ids_a), (scene_b, ids_b)):
        for sid in scene.get("stash_ids") or []:
            if sid.get("endpoint") and sid.get("stash_id"):
                ids.setdefault(sid["endpoint"], set()).add(sid["stash_id"])
    for endpoint in sorted(ids_a.keys() & ids_b.keys()):
        if not ids_a[endpoint] & ids_b[endpoint]:
            return f"different {_endpoint_name(endpoint)} ids"
    studio_a = (scene_a.get("studio") or {}).get("id")
    studio_b = (scene_b.get("studio") or {}).get("id")
    if studio_a and studio_b and str(studio_a) != str(studio_b):
        return "different studios"
    perf_a = {str(p["id"]) for p in scene_a.get("performers") or [] if p.get("id")}
    perf_b = {str(p["id"]) for p in scene_b.get("performers") or [] if p.get("id")}
    if perf_a and perf_b and not perf_a & perf_b:
        return "no performer in common"
    return None


def pair_class(ev: PairEvidence, scene_a: dict, scene_b: dict) -> str:
    """duplicate | contained | language_variant | mislabel | review | different | unverified.

    A partial index overlap resolves to duplicate, contained or different (``_partial_class``); older cards
    may still hold the ``partial`` class until the job runs again.

    ``unverified``: no evidence of any kind (no audio, sprites, keyframes or index overlap), so
    there is nothing for a reviewer to judge and the pair makes no recommendation.

    The frame check outranks the audio and the index: different footage (median >= FRAME_DIFF) under one shared
    soundtrack is ``different``, and a grey median turns a class that would merge or relabel into ``review``.
    """
    if ev.ber is None and ev.sprite is None and ev.keyframe_fraction is None and not ev.overlap:
        return "unverified"
    fm = frame_median(ev)
    if fm is not None and fm >= FRAME_DIFF:
        return "different"
    cls = _class(ev, scene_a, scene_b)
    if fm is not None and fm > FRAME_SAME and cls in FRAME_CLASSES:
        return "review"
    return cls


def _class(ev: PairEvidence, scene_a: dict, scene_b: dict) -> str:
    """pair_class without the frame check's veto."""
    kind = (ev.overlap or {}).get("kind")
    if kind == "incidental" and _no_video_evidence(ev):
        return "different"
    # The index matched long stretches of shared audio; the 5-minute head check cannot overrule that, since a
    # full movie's head is another scene.
    # A contained scene keeps its own metadata whatever the long file says (a compilation, another studio's
    # re-release), and the split runs first anyway.
    if kind == "partial":
        kind = _partial_class(ev)
    if kind == "duplicate":
        return "mislabel" if metadata_conflict(scene_a, scene_b) else kind
    if kind in ("contained", "different"):
        return kind
    if _index_disagrees(ev):
        return "different"
    v = verdict(ev)
    if v == "DIFFERENT":
        return "different"
    if _picture(ev) == "strong" and ev.ber is not None and ev.ber > AUDIO_DIFF:
        return "language_variant"
    if ev.ber is not None and AUDIO_SAME <= ev.ber <= AUDIO_DIFF and _no_video_evidence(ev):
        return "different"          # a shared music bed, not a copy
    if v == "SAME" and metadata_conflict(scene_a, scene_b):
        return "mislabel"
    return "duplicate" if v == "SAME" else "review"


def _partial_class(ev: PairEvidence) -> str:
    """duplicate, contained or different for a pair the index found only partly shared.

    A partial card changed nothing, and most of the 180 in the first production run (2026-11-20) were either
    one scene the index matched only in part, or a series' shared music. Both coverages measure the same
    shared span, so their ratio is the runtime ratio (the longer file has the lower coverage).
    """
    o = ev.overlap or {}
    short_cover = max(o.get("cover_a") or 0.0, o.get("cover_b") or 0.0)
    long_cover = min(o.get("cover_a") or 0.0, o.get("cover_b") or 0.0)
    if short_cover <= 0:
        return "different"
    ratio = long_cover / short_cover
    strong = (ev.ber is not None and ev.ber < AUDIO_STRONG) or _picture(ev) == "strong"
    if ratio >= CONTAINED_RATIO:
        if long_cover >= RECUT_COVER:
            return "duplicate"       # most of both files: one scene with another intro or outro
        if strong and (short_cover >= PARTIAL_SHORT_COVER
                       or (ratio >= SAME_RUNTIME and short_cover >= SAME_RUNTIME_COVER)):
            return "duplicate"       # the same file or a re-cut that the index matched only in part
        return "different"
    if strong and short_cover >= PARTIAL_SHORT_COVER:
        return "contained"           # a long file holds it: the split runs first, the long file is never deleted
    return "different"               # a compilation reusing part of a scene
