"""Verdict and pair class for #130 duplicate evidence."""
import pytest

from duplicates.verdict import PairEvidence, keyframe_window, metadata_conflict, pair_class, verdict

STRONG = (9, 5)
WEAK = (3, 1)
SDB = "https://stashdb.org/graphql"


def scene(studio=None, performers=(), ids=()):
    return {
        "studio": {"id": studio} if studio else None,
        "performers": [{"id": p} for p in performers],
        "stash_ids": [{"endpoint": e, "stash_id": s} for e, s in ids],
        "title": "t",
    }


A = scene("1", ["p1"], [(SDB, "x")])
B = scene("1", ["p1"], [(SDB, "x")])


@pytest.mark.parametrize("ev, want_verdict, want_class", [
    (PairEvidence(ber=0.1), "SAME", "duplicate"),
    (PairEvidence(ber=0.25, sprite=WEAK), "SAME", "duplicate"),
    (PairEvidence(ber=0.25), "REVIEW", "review"),
    (PairEvidence(ber=0.5, sprite=STRONG), "REVIEW", "language_variant"),
    (PairEvidence(ber=0.5, keyframe_fraction=0.3), "REVIEW", "language_variant"),
    (PairEvidence(ber=0.35), "REVIEW", "different"),
    (PairEvidence(ber=0.35, sprite=(0, 0), keyframe_fraction=0.02), "REVIEW", "different"),
    (PairEvidence(ber=0.35, keyframe_fraction=0.3), "SAME", "duplicate"),
    (PairEvidence(ber=0.35, sprite=(1, 2)), "REVIEW", "review"),
    (PairEvidence(ber=0.5), "DIFFERENT", "different"),
    (PairEvidence(sprite=STRONG), "SAME", "duplicate"),
    (PairEvidence(), "REVIEW", "unverified"),
    (PairEvidence(sprite=(0, 0)), "REVIEW", "review"),
])
def test_table(ev, want_verdict, want_class):
    assert verdict(ev) == want_verdict
    assert pair_class(ev, A, B) == want_class


def test_keyframe_thresholds_match_sprite_tiers():
    assert verdict(PairEvidence(ber=0.25, keyframe_fraction=0.05)) == "SAME"
    assert verdict(PairEvidence(ber=0.25, keyframe_fraction=0.04)) == "REVIEW"
    assert verdict(PairEvidence(ber=0.5, keyframe_fraction=0.15)) == "REVIEW"
    assert verdict(PairEvidence(ber=0.5, keyframe_fraction=0.14)) == "DIFFERENT"


def test_overlap_kinds():
    for kind in ("contained", "duplicate"):
        ev = PairEvidence(overlap={"kind": kind, "shared_s": 900.0, "cover_a": 1.0, "cover_b": 0.3})
        assert pair_class(ev, A, B) == kind


def _partial(cover_a, cover_b, **kw):
    return PairEvidence(overlap={"kind": "partial", "shared_s": 900.0, "cover_a": cover_a, "cover_b": cover_b}, **kw)


@pytest.mark.parametrize("ev, want", [
    # one scene with a different intro: most of both files shared, grey head audio (owner library, 2026-11-20)
    (_partial(0.78, 0.80, ber=0.317, keyframe_fraction=0.083), "duplicate"),
    (_partial(0.72, 0.75, ber=0.274, keyframe_fraction=0.029), "duplicate"),
    # the same file the index only partly matched: equal runtimes, strong head audio or keyframes
    (_partial(0.36, 0.36, ber=0.091), "duplicate"),
    (_partial(0.26, 0.26, ber=0.063, keyframe_fraction=0.437), "duplicate"),
    # a re-cut: half the shorter file shared, strong audio, runtimes within 1.5x
    (_partial(0.52, 0.64, ber=0.094, keyframe_fraction=0.015), "duplicate"),
    # the long cut is 1.6x the short one: contained, so the long file is never deleted
    (_partial(0.71, 0.44, ber=0.028, keyframe_fraction=0.011), "contained"),
    # a scene inside a file over 1.5x longer: contained, so the split runs first
    (_partial(0.18, 0.79, ber=0.201, keyframe_fraction=0.344), "contained"),
    (_partial(0.64, 0.13, ber=0.08, keyframe_fraction=0.987), "contained"),
    # one series' shared music or credits: equal runtimes, grey audio, no strong picture
    (_partial(0.36, 0.36, ber=0.279), "different"),
    (_partial(0.21, 0.21, ber=0.271, keyframe_fraction=0.053), "different"),
    # a compilation reusing part of a scene: little of either file, no strong evidence
    (_partial(0.11, 0.41, ber=0.134), "different"),
    (_partial(0.23, 0.20, ber=0.087, keyframe_fraction=0.5), "different"),
    # episodes of one series behind the same long intro: strong head audio and keyframes, little else
    (_partial(0.14, 0.149, ber=0.101, keyframe_fraction=0.449, keyframe_window=1.0, keyframe_matched=71), "different"),
    (_partial(0.18, 0.18, ber=0.083, keyframe_fraction=0.363), "different"),
])
def test_partial_overlap_resolves_to_an_actionable_class(ev, want):
    assert pair_class(ev, A, B) == want


def test_partial_overlap_with_conflicting_metadata():
    other = scene("1", ["p2"], [(SDB, "x")])
    # one scene under two casts: a mislabel (She wants more! vs Michelle Sucks Dick, 2026-11-20)
    assert pair_class(_partial(0.702, 0.716, ber=0.231, keyframe_fraction=0.265, keyframe_window=1.0,
                               keyframe_matched=159), A, other) == "mislabel"
    # two parts of one film sharing a stretch: still nothing
    assert pair_class(_partial(0.69, 0.57, ber=0.275), A, other) == "different"
    # a scene inside another studio's compilation: contained, its own metadata stands
    assert pair_class(_partial(0.64, 0.13, ber=0.08, keyframe_fraction=0.987), A, other) == "contained"


def test_incidental_overlap_is_different_without_video_evidence():
    ev = PairEvidence(overlap={"kind": "incidental", "shared_s": 20.0, "cover_a": 0.1, "cover_b": 0.1})
    assert pair_class(ev, A, B) == "different"
    ev.keyframe_fraction = 0.3
    assert pair_class(ev, A, B) == "duplicate"


def test_mislabel_on_stash_ids_and_studio():
    same = PairEvidence(ber=0.1)
    c = scene("1", ["p1"], [(SDB, "y")])
    assert pair_class(same, A, c) == "mislabel"
    d = scene("2", ["p1"], [(SDB, "x")])
    assert pair_class(same, A, d) == "mislabel"
    # a conflict does not matter when the pair is not the same file
    assert pair_class(PairEvidence(ber=0.6), A, d) == "different"


def test_metadata_conflict_reasons():
    assert metadata_conflict(A, B) is None
    assert metadata_conflict(A, scene("1", ["p1"], [(SDB, "y")])) == "different StashDB ids"
    assert metadata_conflict(A, scene("2", ["p1"], [(SDB, "x")])) == "different studios"
    assert metadata_conflict(A, scene("1", ["p9"], [(SDB, "x")])) == "no performer in common"
    # missing data is not a conflict
    assert metadata_conflict(A, scene()) is None
    # other endpoints, or one shared id among several, are not conflicts
    assert metadata_conflict(A, scene("1", ["p1"], [("https://pmv.example/graphql", "z")])) is None
    assert metadata_conflict(scene(ids=[(SDB, "x"), (SDB, "y")]), scene(ids=[(SDB, "y")])) is None


def test_to_dict_round_trips_fields():
    ev = PairEvidence(ber=0.1, ber_offset_s=2.5, sprite=(9, 5))
    d = ev.to_dict()
    assert d["ber"] == 0.1 and d["ber_offset_s"] == 2.5 and d["sprite"] == (9, 5) or d["sprite"] == [9, 5]
    assert d["keyframe_fraction"] is None and d["overlap"] is None


@pytest.mark.parametrize("window, matched, want", [
    (0.007, 10, "different"),   # consecutive DVD cuts share a few frames at the seam (Gangland #22 Sc 01 vs Sc 03)
    (0.09, 5, "different"),     # part 1 vs part 2, the seam again
    (0.99, 74, "language_variant"),   # the same picture with another soundtrack
    (0.99, 2, "different"),     # a shared logo on two sparse-keyframe files is not the same picture
    (None, None, "language_variant"),  # evidence from before the window was recorded keeps its old meaning
])
def test_keyframes_count_only_over_a_real_overlap(window, matched, want):
    ev = PairEvidence(ber=0.45, keyframe_fraction=1.0, keyframe_window=window, keyframe_matched=matched)
    assert pair_class(ev, A, B) == want


@pytest.mark.parametrize("kind", ["duplicate", "contained"])
def test_index_overlap_outranks_a_foreign_head(kind):
    # the 5-minute head of a full movie is another scene; the index matched the whole short file inside it
    ev = PairEvidence(ber=0.453, keyframe_fraction=0.481, keyframe_window=1.0, keyframe_matched=40,
                      overlap={"kind": kind, "shared_s": 950.0, "cover_a": 0.203, "cover_b": 0.997})
    assert pair_class(ev, A, B) == kind
    ev.keyframe_fraction = None
    assert pair_class(ev, A, B) == kind


def test_index_overlap_with_conflicting_metadata():
    other = scene("2", ["p1"], [(SDB, "x")])
    ev = PairEvidence(ber=0.45, overlap={"kind": "duplicate", "shared_s": 1500.0, "cover_a": 0.95, "cover_b": 0.96})
    assert pair_class(ev, A, other) == "mislabel"
    ev.overlap = {"kind": "contained", "shared_s": 830.0, "cover_a": 0.995, "cover_b": 0.163}
    assert pair_class(ev, A, other) == "contained"


def test_partial_with_a_foreign_head_is_judged_on_the_index():
    # Lesson Learned: 75% of the scene inside a 66-minute part of a full movie, whose head is another scene
    ev = _partial(0.753, 0.206, ber=0.452, keyframe_fraction=0.263, keyframe_window=1.0, keyframe_matched=30)
    assert pair_class(ev, A, B) == "contained"


def test_keyframe_window():
    assert keyframe_window(1387, 1787, -1377) == pytest.approx(10 / 1387, abs=0.001)   # a's last 10 s
    assert keyframe_window(919, 1436, 1352) == pytest.approx(84 / 919, abs=0.001)      # a's first 84 s
    assert keyframe_window(1631, 1617, -12) == pytest.approx(1.0)
    assert keyframe_window(958, 4703, 2000) == 1.0                                      # a scene inside a movie
    assert keyframe_window(4703, 958, -2000) == 1.0
    assert keyframe_window(600, 600, 900) == 0.0
    assert keyframe_window(None, 600, 0) is None


def _index_dup(**kw):
    return PairEvidence(overlap={"kind": "duplicate", "shared_s": 1500.0, "cover_a": 0.83, "cover_b": 1.0}, **kw)


def _index_contained(**kw):
    return PairEvidence(overlap={"kind": "contained", "shared_s": 900.0, "cover_a": 1.0, "cover_b": 0.3}, **kw)


# 8x8 dHash distances of 64 at 4 points of the aligned overlap, measured in production 2026-12-04
@pytest.mark.parametrize("ev, want", [
    # one DJ track under different footage (owner-confirmed false card #117560): the picture overrules the audio
    (_index_dup(ber=0.042, frame_dist=[24, 34, 22, 24]), "different"),
    (_index_dup(ber=0.4, frame_dist=[27, 28, 27, 29]), "different"),           # 117586, owner-confirmed
    (_index_contained(ber=0.1, frame_dist=[26, 30, 31, 25]), "different"),     # 117521
    (PairEvidence(ber=0.05, frame_dist=[31, 34, 31, 22]), "different"),        # 124860 (Czech Bitch), no index overlap
    # medians 22-24 stay grey: a cropped copy may land there
    (_index_dup(ber=0.03, frame_dist=[30, 17, 24, 20]), "review"),             # 124770, median 22
    (_index_dup(ber=0.03, frame_dist=[7, 17, 16, 13]), "review"),              # 124848 on the index alignment
    (_index_contained(ber=0.1, frame_dist=[15, 13, 15, 15]), "review"),        # 118096 on the index alignment
    # a 4:3 original against its zoom-cropped upscale: grey, so a person looks
    (_index_dup(ber=0.025, frame_dist=[16, 19, 21, 19]), "review"),
    (_index_dup(ber=0.025, frame_dist=[22, 22, 20, 15]), "review"),            # the same pair, index alignment
    (PairEvidence(ber=0.5, sprite=STRONG, frame_dist=[16, 19, 21, 19]), "review"),   # would be language_variant
    # real copies keep their class
    (_index_contained(ber=0.1, frame_dist=[0, 3, 2, 3]), "contained"),         # 117503
    (_index_dup(ber=0.1, frame_dist=[6, 11, 6, 8]), "duplicate"),              # 124627
    # too few points say nothing
    (_index_dup(ber=0.042, frame_dist=[24, 34]), "duplicate"),
    (_index_dup(ber=0.042, frame_dist=[]), "duplicate"),
])
def test_frame_check(ev, want):
    assert pair_class(ev, A, B) == want


def test_frame_check_review_keeps_mislabel_out():
    other = scene("2", ["p1"], [(SDB, "x")])
    assert pair_class(_index_dup(ber=0.45), A, other) == "mislabel"
    assert pair_class(_index_dup(ber=0.45, frame_dist=[16, 19, 21, 19]), A, other) == "review"


def test_matching_frames_are_strong_picture_evidence():
    # grey audio with no other picture: a review, unless the frames match
    assert verdict(PairEvidence(ber=0.25)) == "REVIEW"
    assert verdict(PairEvidence(ber=0.25, frame_dist=[1, 6, 1, 1])) == "SAME"
    assert pair_class(PairEvidence(ber=0.25, frame_dist=[1, 6, 1, 1]), A, B) == "duplicate"
    assert verdict(PairEvidence(ber=0.25, frame_dist=[1, 6])) == "REVIEW"


# ---------------- both files in the content index, no shared audio found ----------------

def test_grey_head_audio_without_an_index_match_is_different():
    # cards 115058-115064 (Gangland #33 Sc01 vs Sc02, Gangbang Girl 9 Sc03 vs Sc02 ...): one DVD's scenes, head BER
    # 0.22-0.30 from a shared music bed, no picture evidence; the index compared their whole audio and found nothing
    for ber in (0.22, 0.257, 0.297):
        assert pair_class(PairEvidence(ber=ber, indexed=True), A, B) == "different"
        # without knowing both files were indexed it stays a review
        assert pair_class(PairEvidence(ber=ber), A, B) == "review"
        assert pair_class(PairEvidence(ber=ber, indexed=False), A, B) == "review"
    # seam keyframes over no real window are no picture evidence (115058: 1 keyframe, window 0.002)
    ev = PairEvidence(ber=0.257, keyframe_fraction=1.0, keyframe_matched=1, keyframe_window=0.002, indexed=True)
    assert pair_class(ev, A, B) == "different"


def test_strong_head_audio_with_disagreeing_keyframes_and_no_index_match_is_different():
    # card 114799 (Gangbang Auditions #3 Sc01 vs Sc03, accepted 2026-12-04 and Sc01's file deleted): a shared DVD intro
    # gave head BER 0.151, while the keyframes over 94% of the shorter file matched 1 of ~111
    ev = PairEvidence(ber=0.151, keyframe_fraction=0.009, keyframe_matched=1, keyframe_window=0.936,
                      keyframe_comparable=111, indexed=True)
    assert pair_class(ev, A, B) == "different"
    # the old evidence without the comparable count still reads it from matched / fraction
    ev.keyframe_comparable = None
    assert pair_class(ev, A, B) == "different"
    # not indexed: the head audio still decides
    assert pair_class(PairEvidence(ber=0.151, keyframe_fraction=0.009, keyframe_matched=1, keyframe_window=0.936,
                                   keyframe_comparable=111), A, B) == "duplicate"


def test_an_index_miss_does_not_overrule_the_picture_or_thin_keyframes():
    # strong audio, no keyframes to compare: a copy whose audio the index missed stays a duplicate
    assert pair_class(PairEvidence(ber=0.03, indexed=True), A, B) == "duplicate"
    # too few comparable keyframes to disagree
    assert pair_class(PairEvidence(ber=0.1, keyframe_fraction=0.0, keyframe_matched=0, keyframe_window=1.0,
                                   keyframe_comparable=8, indexed=True), A, B) == "duplicate"
    # the keyframes line up only briefly
    assert pair_class(PairEvidence(ber=0.1, keyframe_fraction=0.01, keyframe_matched=1, keyframe_window=0.3,
                                   keyframe_comparable=100, indexed=True), A, B) == "duplicate"
    # any picture match keeps the old class
    assert pair_class(PairEvidence(ber=0.25, sprite=WEAK, indexed=True), A, B) == "duplicate"
    assert pair_class(PairEvidence(ber=0.25, frame_dist=[6, 8, 9, 7], indexed=True), A, B) == "duplicate"
    assert pair_class(PairEvidence(ber=0.1, keyframe_fraction=0.4, keyframe_matched=40, keyframe_window=1.0,
                                   keyframe_comparable=100, indexed=True), A, B) == "duplicate"
    # an index overlap is the index speaking: its class stands
    ov = {"kind": "duplicate", "cover_a": 0.99, "cover_b": 0.99}
    assert pair_class(PairEvidence(ber=0.25, overlap=ov, indexed=True), A, B) == "duplicate"
