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
