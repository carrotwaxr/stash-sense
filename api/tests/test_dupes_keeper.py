"""Pairwise keeper rules (#130): one test per rule, each checks the winner and that the reason names the rule."""

import dataclasses
import itertools
import re

from duplicates.keeper import (
    DEFAULT_UPSCALE_PATTERNS,
    EXCERPT_MAX_LONG_S,
    SPLIT_CUT_GROUP,
    LONGER_DETAIL_RATIO,
    FileFeatures,
    UpscaleRules,
    better,
    effective_detail,
    is_upscale,
    single_scene_keys,
    split_cut_keys,
    split_patterns,
    suggest,
)

CODEC_NAMES = ("h264", "hevc", "av1", "vp9", "mpeg4", "wmv", "vc1", "mpeg2")
# The owner's settings: the behavior from before the upscale settings existed.
OWNER = UpscaleRules(policy="keep_both", codec_guess=True)


def mk(key, **kw):
    base = dict(codec="h264", width=1920, height=1080, bit_rate=8_000_000, fps=30.0,
                duration=1200.0, size=1_000_000_000, ext="mp4")
    base.update(kw)
    return FileFeatures(key=key, **base)


def test_original_beats_named_upscale():
    up = mk("up", codec="av1", width=3840, height=2160, bit_rate=20_000_000, upscale_name=True)
    orig = mk("orig", codec="h264", width=1920, height=1080)
    assert better(up, orig, upscale=OWNER)[0] == "b"
    who, why = better(orig, up, upscale=OWNER)
    assert who == "a"
    assert "upscale" in why and "original" in why


def test_upscale_detected_by_file():
    h264 = mk("h", codec="h264", width=1920, height=1080, size=1_000_000_000)
    av1_big = mk("x", codec="av1", width=3840, height=2160, size=600_000_000)
    assert is_upscale(av1_big, [h264], codec_guess=True)
    assert not is_upscale(h264, [av1_big], codec_guess=True)
    # same pixels, smaller file: a space re-encode
    av1_same = mk("y", codec="av1", size=400_000_000)
    assert not is_upscale(av1_same, [h264], codec_guess=True)
    # a studio 4K h264 is never flagged by pixels alone
    studio = mk("s", codec="h264", width=3840, height=2160)
    assert not is_upscale(studio, [h264], codec_guess=True)
    # an av1 with no non-av1 sibling has nothing to be an upscale of
    assert not is_upscale(av1_big, [mk("z", codec="av1")], codec_guess=True)
    # flags and encoder tag
    assert is_upscale(mk("n", upscale_name=True), [h264])
    assert is_upscale(mk("p", upscale_path=True), [h264])
    assert is_upscale(mk("e", encoder="Lavf; Topaz Video AI 3.4"), [h264])
    assert not is_upscale(mk("e2", encoder="Lavf58.76"), [h264])
    # the file itself in the sibling list is ignored
    assert not is_upscale(h264, [h264, av1_same], codec_guess=True)


def test_upscale_by_file_decides_a_pair():
    h264 = mk("h")
    av1_big = mk("x", codec="av1", width=3840, height=2160, bit_rate=30_000_000, size=900_000_000)
    who, why = better(av1_big, h264, upscale=OWNER)
    assert who == "b" and "upscale" in why


def test_effective_detail_beats_resolution():
    starved = mk("s", width=1920, height=1080, bit_rate=1_500_000)
    solid = mk("p", width=1280, height=720, bit_rate=4_000_000)
    who, why = better(starved, solid)
    assert who == "b"
    assert "effective detail" in why
    assert "1280x720 at 4.0 Mbps" in why and "1920x1080 at 1.5 Mbps" in why
    assert better(solid, starved)[0] == "a"


def test_bpp_then_fps_then_container():
    # bits per pixel: both at 720p carry the full picture, one has far more bits
    lean = mk("l", width=1280, height=720, bit_rate=5_000_000)
    rich = mk("r", width=1280, height=720, bit_rate=8_000_000)
    who, why = better(lean, rich)
    assert who == "b" and "bits per pixel" in why

    # fps, with bpp inside its band; fps beats a longer duration and a better container
    hi = mk("hi", width=1280, height=720, bit_rate=7_000_000, fps=60.0, duration=1000.0, ext="avi")
    lo = mk("lo", width=1280, height=720, bit_rate=4_000_000, fps=30.0, duration=1200.0)
    who, why = better(lo, hi)
    assert who == "b" and "frame rate" in why

    # duration, with fps equal; beats the container
    short = mk("sh", duration=1000.0, ext="mp4")
    long_ = mk("lg", duration=1200.0, ext="avi")
    who, why = better(short, long_)
    assert who == "b" and "longer" in why
    # not for a contained file, and not within 60 s
    assert better(short, long_, kind="contained")[0] == "a"
    near = mk("nr", duration=1030.0, ext="avi")
    assert better(short, near)[0] == "a"

    # container
    mp4 = mk("m")
    wmv = mk("w", ext="wmv")
    who, why = better(wmv, mp4)
    assert who == "b" and "container" in why

    # nothing left
    assert better(mk("t1"), mk("t2"))[0] == "tie"


def test_disfavored_codec_loses_near_tie_only():
    hevc = mk("hv", codec="hevc", bit_rate=4_000_000)
    h264 = mk("h2", codec="h264", bit_rate=5_000_000)
    who, why = better(hevc, h264, disfavored_codecs=frozenset({"hevc"}))
    assert who == "b" and "hevc" in why
    assert better(h264, hevc, disfavored_codecs=frozenset({"hevc"}))[0] == "a"
    # without the setting the near tie falls to bits per pixel (here h264 has more bits)
    assert "hevc" not in better(hevc, h264)[1]
    # over the 1.15 band on effective detail, hevc still wins
    thin = mk("th", codec="h264", bit_rate=2_500_000)
    who, why = better(hevc, thin, disfavored_codecs=frozenset({"hevc"}))
    assert who == "a" and "effective detail" in why
    # a disfavored container is the same kind of near-tie loss
    avi = mk("av", ext="avi")
    mkv = mk("mk", ext="mkv")
    who, why = better(avi, mkv, disfavored_containers=frozenset({"avi"}))
    assert who == "b" and "avi" in why


def test_no_codec_mention_when_lists_empty():
    pairs = [
        (mk("a", codec="hevc", bit_rate=4_000_000), mk("b", bit_rate=5_000_000)),
        (mk("a", codec="av1", upscale_name=True), mk("b")),
        (mk("a", codec="hevc", bit_rate=1_000_000), mk("b", codec="mpeg4", bit_rate=1_000_000)),
        (mk("a", codec="vp9", bit_rate=3_000_000, fps=60.0), mk("b", codec="h264", bit_rate=3_000_000)),
        (mk("a", codec="h264", rip=True), mk("b", codec="wmv2", width=640, height=480)),
        (mk("a", codec="hevc", duration=900.0), mk("b", codec="h264", duration=1200.0)),
        (mk("a", codec="hevc", ext="avi"), mk("b", codec="h264", ext="mkv")),
        (mk("a", codec="hevc"), mk("b", codec="h264")),
        (mk("a", codec="av1", width=3840, height=2160), mk("b", codec="h264")),
    ]
    for a, b in pairs:
        for x, y in ((a, b), (b, a)):
            why = better(x, y, upscale=OWNER)[1].lower()
            assert why
            assert not any(c in why for c in CODEC_NAMES), why


def test_rip_loses():
    rip = mk("r", rip=True)  # 1080p at 8 Mbps
    clean = mk("c", width=640, height=480, bit_rate=1_000_000, ext="avi")
    who, why = better(rip, clean)
    assert who == "b" and "rip" in why
    assert better(clean, rip)[0] == "a"
    # both rips: the rule does not apply
    assert better(rip, mk("r2", rip=True, width=640, height=480, bit_rate=1_000_000))[0] == "a"


def test_from_stash_file():
    f = FileFeatures.from_stash_file({
        "video_codec": "av1", "width": 3840, "height": 2160, "bit_rate": 9_000_000, "frame_rate": 29.97,
        "duration": 600.5, "size": 123, "basename": "Scene_upscaled.MKV", "path": "/data/x/Scene_upscaled.MKV",
        "fingerprints": [{"type": "phash", "value": "p"}, {"type": "oshash", "value": "abc"}],
    })
    assert (f.key, f.codec, f.ext, f.upscale_name, f.upscale_path) == ("abc", "av1", "mkv", True, False)
    g = FileFeatures.from_stash_file({"path": "/data/upscaled/a/b.mp4", "video_codec": None, "bit_rate": None,
                                      "fingerprints": []})
    assert g.upscale_path and not g.upscale_name and g.bit_rate == 0 and g.key == ""
    h = FileFeatures.from_stash_file({"path": "/data/upscaled/originals/b.mp4"})
    assert not h.upscale_path


# ---- set-level suggestion ----

def _720(key, **kw):
    return mk(key, width=1280, height=720, bit_rate=3_000_000, **kw)


def _480(key, **kw):
    return mk(key, width=854, height=480, bit_rate=1_000_000, **kw)


def test_set_keeps_one_file():
    s = suggest([_480("c"), mk("a"), _720("b")])
    assert s.keep == ["a"]
    assert s.delete == ["b", "c"]
    assert s.reason and not s.held and s.flags == []


def test_upscale_set_keeps_two():
    up = mk("up", codec="av1", width=3840, height=2160, bit_rate=20_000_000, upscale_name=True)
    s = suggest([up, _720("o2"), mk("o1")], upscale=OWNER)
    assert set(s.keep) == {"up", "o1"}
    assert s.delete == ["o2"]
    assert "upscale_pair" in s.flags


def test_longer_but_worse_keeps_both():
    s = suggest([mk("best", duration=900.0), _720("long", duration=1200.0)])
    assert set(s.keep) == {"best", "long"}
    assert s.keep[0] == "best"
    assert s.delete == []
    assert "supercut_candidate" in s.flags
    # a short gap is not a supercut
    s = suggest([mk("best", duration=1180.0), _720("long", duration=1200.0)])
    assert s.keep == ["best"] and "supercut_candidate" not in s.flags


def _card_124846():
    """The owner's card 124846: the shorter file has about 1.51x the effective detail and sits inside the longer."""
    short = mk("short", codec="wmv2", width=768, height=432, bit_rate=2_393_885, fps=29.97, duration=1957.19, ext="wmv")
    long_ = mk("long", codec="h264", width=624, height=352, bit_rate=1_044_563, fps=29.97, duration=2244.14)
    return short, long_


def test_longer_copy_keep_both_is_the_default():
    short, long_ = _card_124846()
    assert 1.5 < effective_detail(short)[0] / effective_detail(long_)[0] < LONGER_DETAIL_RATIO
    for kw in ({}, {"longer_copy": "keep_both"}):
        s = suggest([short, long_], **kw)
        assert set(s.keep) == {"short", "long"} and s.keep[0] == "short" and s.delete == []
        assert s.flags == ["supercut_candidate"]


def test_keep_longer_keeps_the_longer_file_alone_when_the_best_is_not_much_better():
    short, long_ = _card_124846()
    s = suggest([short, long_], longer_copy="keep_longer")
    assert s.keep == ["long"] and s.delete == ["short"]
    assert s.flags == ["longer_kept"]
    assert "longer file" in s.reason and "not much better" in s.reason
    assert not s.held


def test_keep_longer_keeps_both_when_the_best_is_clearly_better():
    hd = mk("hd", width=1920, height=1080, bit_rate=8_000_000, duration=900.0)
    sd = mk("sd", width=640, height=360, bit_rate=700_000, duration=1500.0)
    assert effective_detail(hd)[0] >= LONGER_DETAIL_RATIO * effective_detail(sd)[0]
    s = suggest([hd, sd], longer_copy="keep_longer")
    assert set(s.keep) == {"hd", "sd"} and s.keep[0] == "hd"
    assert s.flags == ["supercut_candidate"]


def test_keep_longer_never_keeps_an_unhealthy_longest_file():
    short, long_ = _card_124846()
    for bad in ("suspect", "missing"):
        s = suggest([short, long_], longer_copy="keep_longer", health={"long": bad})
        assert s.keep == ["short"] and s.delete == ["long"]
        assert "longer_kept" not in s.flags and "supercut_candidate" not in s.flags


def test_keep_longer_leaves_a_short_gap_and_the_longest_best_file_alone():
    s = suggest([mk("best", duration=1180.0), _720("long", duration=1200.0)], longer_copy="keep_longer")
    assert s.keep == ["best"] and s.flags == []
    s = suggest([_720("best", duration=900.0), mk("long", duration=1500.0)], longer_copy="keep_longer")
    assert s.keep == ["long"] and s.flags == []


def test_keep_longer_leaves_contained_and_upscale_pairs_alone():
    short, long_ = _card_124846()
    both = suggest([short, long_], kind="contained", longer_copy="keep_longer")
    assert both.keep == suggest([short, long_], kind="contained").keep
    up = mk("up", codec="av1", width=3840, height=2160, bit_rate=20_000_000, upscale_name=True, duration=900.0)
    s = suggest([up, mk("o1", duration=1500.0), mk("o2", duration=1500.0, bit_rate=1_000_000)],
                upscale=OWNER, longer_copy="keep_longer")
    assert "upscale_pair" in s.flags and "longer_kept" not in s.flags


def test_broken_keeper_falls_through():
    files = [mk("best"), _720("mid"), _480("low")]
    s = suggest(files, health={"best": "suspect"})
    assert s.keep == ["mid"]
    assert set(s.delete) == {"best", "low"}
    assert "health check" in s.reason
    s = suggest(files, health={"best": "missing", "mid": "ok", "low": "warn"})
    assert s.keep == ["mid"]
    # warn still counts as healthy
    s = suggest(files, health={"best": "warn"})
    assert s.keep == ["best"] and "health check" not in s.reason
    # nothing healthy: hold everything
    s = suggest(files, health={"best": "suspect", "mid": "missing", "low": "suspect"})
    assert s.held and s.delete == []
    assert set(s.keep) == {"best", "mid", "low"}
    assert "held_unhealthy" in s.flags


def test_contained_recut():
    # a re-cut: the long file is under 1.5x the short one
    long_ = mk("long", duration=1000.0)
    short = mk("short", duration=800.0)
    s = suggest([_720("short", duration=800.0), long_], kind="contained")
    assert s.keep == ["long"] and s.delete == ["short"] and "split_first" not in s.flags
    assert "inside the longer file" in s.reason
    # equal quality: the longer, more complete cut wins
    s = suggest([short, long_], kind="contained")
    assert s.keep == ["long"] and s.delete == ["short"] and "split_first" not in s.flags
    # only a strictly better short file keeps both
    long_worse = _720("long", duration=1000.0)
    s = suggest([short, long_worse], kind="contained")
    assert set(s.keep) == {"long", "short"} and s.delete == [] and "split_first" not in s.flags
    # the long file is never deleted, even when it failed its health check
    s = suggest([short, long_worse], kind="contained", health={"long": "suspect"})
    assert "long" in s.keep
    # a re-cut with several short copies deletes nothing
    s = suggest([short, mk("short2", duration=800.0), long_], kind="contained")
    assert set(s.keep) == {"short", "short2", "long"} and s.delete == []


def test_contained_split_first():
    short = mk("short", duration=600.0)
    for long_ in (mk("long", duration=1200.0), _720("long", duration=1200.0),
                  mk("long", duration=1200.0, width=3840, height=2160, bit_rate=30_000_000)):
        s = suggest([short, long_], kind="contained")
        assert set(s.keep) == {"long", "short"} and s.delete == []
        assert s.flags == ["split_first"]
        assert "split the longer file first" in s.reason.lower()
    # the short scene holds an original and its upscale: still split first, nothing deleted (card 124557)
    up = mk("short_up", duration=600.0, codec="av1", upscale_name=True)
    s = suggest([short, up, _720("long", duration=4600.0)], kind="contained")
    assert set(s.keep) == {"short", "short_up", "long"} and s.delete == [] and s.flags == ["split_first"]
    # just under 1.5x is a re-cut
    s = suggest([mk("short", duration=800.0), mk("long", duration=1199.0)], kind="contained")
    assert "split_first" not in s.flags
    # exactly 1.5x splits first
    s = suggest([mk("short", duration=800.0), mk("long", duration=1200.0)], kind="contained")
    assert s.flags == ["split_first"]


# ---------------- an excerpt of a known single scene ----------------

# card 124869 (2026-12-05): a 310 s XVIDEOS clip of a 2886 s Public Disgrace scene that StashDB lists as one scene
CLIP = mk("clip", width=1280, height=720, bit_rate=1_310_000, fps=29.97, duration=310.0, size=50_000_000)
SCENE = mk("072dd24fa305753c", width=960, height=540, bit_rate=1_527_470, fps=29.97, duration=2886.38,
           size=551_107_404)
STASHDB = [{"endpoint": "https://stashdb.org/graphql", "stash_id": "dc85e39c-b522-4cc0-94ed-19164a1f9d79"}]


def test_single_scene_keys():
    assert single_scene_keys([(SCENE, {"stash_ids": STASHDB}), (CLIP, {"stash_ids": []})]) == {SCENE.key}
    # no stash-box ID, an empty one, or a file longer than a scene can be: not known as one scene
    assert single_scene_keys([(SCENE, {}), (CLIP, {"stash_ids": [{"endpoint": "e", "stash_id": ""}]})]) == set()
    assert single_scene_keys([(mk("movie", duration=EXCERPT_MAX_LONG_S + 1), {"stash_ids": STASHDB})]) == set()
    assert single_scene_keys([(mk("movie", duration=EXCERPT_MAX_LONG_S), {"stash_ids": STASHDB})]) == {"movie"}


def test_excerpt_of_a_single_scene_is_deleted_under_both_policies():
    ratio = effective_detail(CLIP)[0] / effective_detail(SCENE)[0]
    assert 1.0 < ratio < 1.1      # about 1.05: the clip is not clearly better
    for policy in ("keep_longer", "keep_both"):
        s = suggest([CLIP, SCENE], kind="contained", single_scene=frozenset({SCENE.key}), longer_copy=policy)
        assert s.keep == [SCENE.key] and s.delete == ["clip"], policy
        assert s.flags == ["excerpt"] and not s.held
        assert "excerpt of a single scene" in s.reason
    # without the single-scene information it is today's split first
    s = suggest([CLIP, SCENE], kind="contained")
    assert s.flags == ["split_first"] and s.delete == []


def test_a_clearly_better_excerpt_keeps_every_file():
    sharp = mk("clip", width=1920, height=1080, bit_rate=8_000_000, duration=310.0)
    for policy in ("keep_longer", "keep_both"):
        s = suggest([sharp, SCENE], kind="contained", single_scene=frozenset({SCENE.key}), longer_copy=policy)
        assert set(s.keep) == {"clip", SCENE.key} and s.delete == [] and s.flags == ["excerpt"], policy
    # keep_longer wants twice the detail; keep_both only the plain rules
    a_bit = mk("clip", width=1280, height=720, bit_rate=2_000_000, fps=29.97, duration=310.0)
    assert effective_detail(a_bit)[0] < LONGER_DETAIL_RATIO * effective_detail(SCENE)[0]
    s = suggest([a_bit, SCENE], kind="contained", single_scene=frozenset({SCENE.key}), longer_copy="keep_longer")
    assert s.keep == [SCENE.key] and s.delete == ["clip"]
    s = suggest([a_bit, SCENE], kind="contained", single_scene=frozenset({SCENE.key}), longer_copy="keep_both")
    assert set(s.keep) == {"clip", SCENE.key} and s.delete == []


def test_a_long_file_not_known_as_one_scene_still_splits_first():
    # no stash-box ID: the single-scene set does not name the long file
    s = suggest([CLIP, SCENE], kind="contained", single_scene=frozenset({"clip"}), longer_copy="keep_longer")
    assert s.flags == ["split_first"] and s.delete == []
    # over EXCERPT_MAX_LONG_S with an ID: StashDB sometimes lists a whole movie as one scene
    movie = dataclasses.replace(SCENE, duration=EXCERPT_MAX_LONG_S + 60)
    keys = single_scene_keys([(movie, {"stash_ids": STASHDB})])
    s = suggest([CLIP, movie], kind="contained", single_scene=keys, longer_copy="keep_longer")
    assert s.flags == ["split_first"] and s.delete == []


def test_a_movie_listed_as_one_scene_is_not_a_single_scene():
    # job 532 (2026-12-05): real scenes ran up to 3417 s (124678, True Anal Stories #10); movies StashDB lists as one
    # scene ran from 3700 s (124554) to 5370 s (124626), and 4988 s Mother-Son Secrets 2 (117545) would have swallowed
    # its own scene "Jodi is Stuck in the Tub Drain!"
    assert EXCERPT_MAX_LONG_S < 3700
    assert single_scene_keys([(mk("scene", duration=3417.0), {"stash_ids": STASHDB})]) == {"scene"}
    for movie_s in (3700.0, 4988.0, 5370.0):
        assert single_scene_keys([(mk("movie", duration=movie_s), {"stash_ids": STASHDB})]) == set()


def test_a_split_cut_is_never_an_excerpt():
    # cards 124626 and 124682 (2026-12-05): the shorter scene sat in the curator's split group
    cut_scene = {"groups": [{"group": {"id": "7", "name": SPLIT_CUT_GROUP}, "scene_index": 2}]}
    other = {"groups": [{"group": {"id": "8", "name": "[curator] Wrong StashDB Match"}}]}
    assert split_cut_keys([(CLIP, cut_scene), (SCENE, {"stash_ids": STASHDB})]) == {"clip"}
    assert split_cut_keys([(CLIP, other), (SCENE, {})]) == set()
    s = suggest([CLIP, SCENE], kind="contained", single_scene=frozenset({SCENE.key}), split_cuts=frozenset({"clip"}),
                longer_copy="keep_longer")
    assert s.flags == ["split_first"] and s.delete == []
    # one split cut among several shorter files blocks the whole excerpt
    up = dataclasses.replace(CLIP, key="clip_up", upscale_name=True)
    s = suggest([CLIP, up, SCENE], kind="contained", single_scene=frozenset({SCENE.key}),
                split_cuts=frozenset({"clip_up"}), longer_copy="keep_longer")
    assert s.delete == [] and "excerpt" not in s.flags


def test_several_excerpt_files_are_all_deleted():
    up = dataclasses.replace(CLIP, key="clip_up", codec="av1", width=2560, height=1440, bit_rate=800_000,
                             upscale_name=True)
    for policy in ("keep_longer", "keep_both"):
        s = suggest([CLIP, up, SCENE], kind="contained", single_scene=frozenset({SCENE.key}), longer_copy=policy)
        assert s.keep == [SCENE.key] and sorted(s.delete) == ["clip", "clip_up"] and s.flags == ["excerpt"]
        assert "excerpts" in s.reason
    # an unhealthy excerpt is deleted too
    s = suggest([CLIP, up, SCENE], kind="contained", single_scene=frozenset({SCENE.key}),
                health={"clip": "suspect"}, longer_copy="keep_longer")
    assert s.keep == [SCENE.key] and sorted(s.delete) == ["clip", "clip_up"]


def test_an_unhealthy_single_scene_keeps_every_file():
    s = suggest([CLIP, SCENE], kind="contained", single_scene=frozenset({SCENE.key}),
                health={SCENE.key: "suspect"}, longer_copy="keep_longer")
    assert set(s.keep) == {"clip", SCENE.key} and s.delete == [] and "excerpt" not in s.flags


def test_suggestion_is_order_independent():
    files = [mk("a"), mk("b"), _720("c"), _480("d")]  # a and b tie
    results = {(tuple(s.keep), tuple(s.delete), s.reason, tuple(s.flags))
               for s in (suggest(list(p)) for p in itertools.permutations(files))}
    assert len(results) == 1
    assert results.pop()[0] == ("a",)


def test_tie_flagged():
    s = suggest([mk("t2"), mk("t1")])
    assert s.keep == ["t1"] and s.delete == ["t2"]
    assert "tie" in s.flags


def test_hevc_not_upscale_by_size():
    small = mk("s", codec="h264", width=720, height=406, size=300_000_000)
    hevc = mk("h", codec="hevc", width=1920, height=1080, size=900_000_000)
    assert not is_upscale(hevc, [small], codec_guess=True)
    vp9 = mk("v", codec="vp9", width=1920, height=1080, size=900_000_000)
    assert not is_upscale(vp9, [small], codec_guess=True)
    half = mk("m", codec="h264", width=960, height=540, size=300_000_000)
    av1 = mk("a", codec="av1", width=1920, height=1080, size=900_000_000)
    assert is_upscale(av1, [half], codec_guess=True)


# ---- upscale settings ----

def _orig_and_upscale():
    up = mk("up", codec="av1", width=3840, height=2160, bit_rate=20_000_000, upscale_name=True)
    return up, [up, _720("o2"), mk("o1")]


def test_policy_none_treats_an_upscale_as_any_copy():
    up, files = _orig_and_upscale()
    # the default: no upscale rule, so the 4K file wins on detail and nothing is kept as a pair
    assert UpscaleRules().policy == "none"
    who, why = better(up, mk("o1"))
    assert who == "a" and "upscale" not in why
    s = suggest(files)
    assert s.keep == ["up"] and s.delete == ["o1", "o2"]
    assert "upscale_pair" not in s.flags


def test_policy_keep_original_drops_the_upscale():
    up, files = _orig_and_upscale()
    rules = UpscaleRules(policy="keep_original")
    who, why = better(up, mk("o1"), upscale=rules)
    assert who == "b" and "upscale" in why
    s = suggest(files, upscale=rules)
    assert s.keep == ["o1"] and s.delete == ["o2", "up"]
    assert "upscale_pair" not in s.flags
    # the reason compares the keeper with the runner-up, the 720p original
    assert "upscale" not in s.reason.lower()
    s = suggest([up, mk("o1")], upscale=rules)
    assert s.keep == ["o1"] and s.reason == "Keeps the original: the other file is an AI upscale"


def test_policy_keep_both_keeps_best_original_and_best_upscale():
    _, files = _orig_and_upscale()
    s = suggest(files, upscale=UpscaleRules(policy="keep_both"))
    assert s.keep == ["o1", "up"] and s.delete == ["o2"]
    assert s.flags == ["upscale_pair"]
    assert s.reason.startswith("Keeps the best original and the best AI upscale")


def test_codec_guess_is_off_by_default():
    h264 = mk("h")
    av1_big = mk("x", codec="av1", width=3840, height=2160, bit_rate=30_000_000, size=900_000_000)
    assert not is_upscale(av1_big, [h264])
    assert is_upscale(av1_big, [h264], codec_guess=True)
    # keep_both without the guess: the av1 file is not an upscale, so it simply wins on detail
    s = suggest([h264, av1_big], upscale=UpscaleRules(policy="keep_both"))
    assert s.keep == ["x"] and "upscale_pair" not in s.flags
    s = suggest([h264, av1_big], upscale=UpscaleRules(policy="keep_both", codec_guess=True))
    assert s.keep == ["h", "x"] and s.flags == ["upscale_pair"]
    # the encoder tag is always on
    assert is_upscale(mk("t", encoder="Lavf; Topaz Video AI 3.4"), [h264])


def _file(path, **kw):
    return {"path": path, "basename": path.rsplit("/", 1)[-1], **kw}


def test_split_patterns_keeps_commas_inside_brackets():
    assert split_patterns(r" upscal , _\d{3,4}p_\d{8},, [a,b]x , (c|d,e) ") == (
        "upscal", r"_\d{3,4}p_\d{8}", "[a,b]x", "(c|d,e)")
    assert split_patterns("") == () and split_patterns(None) == ()
    assert split_patterns(["a", " b ", "a"]) == ("a", "b")


def test_default_patterns_match_the_old_rules():
    old_name = re.compile(r"upscal|_\d{3,4}p_\d{8}|tvai|topaz|starlight|proteus|\bai[ -]?enhanced", re.I)
    names = ["Scene_upscaled.mkv", "x_2160p_20240131.mp4", "x_216p_2024013.mp4", "a TVAI b.mp4", "topaz.mp4",
             "Starlight.mkv", "proteus-v4.mp4", "AI Enhanced.mp4", "ai-enhanced.mp4", "aienhanced.mp4",
             "maienhanced.mp4", "plain.mp4", "upscal.avi"]
    for name in names:
        f = FileFeatures.from_stash_file(_file("/lib/" + name))
        assert f.upscale_name == bool(old_name.search(name)), name
    for path in ["/lib/upscaled/a.mp4", "/lib/upscaled/originals/a.mp4", "/lib/originals/upscaled/a.mp4",
                 "/lib/x/a.mp4", "/upscaled/a.mp4"]:
        old_path = "/upscaled/" in path and "/originals" not in path
        assert FileFeatures.from_stash_file(_file(path)).upscale_path == old_path, path
    assert UpscaleRules().patterns == DEFAULT_UPSCALE_PATTERNS


def test_old_topaz_scale_stamp_is_an_upscale():
    """Topaz Video Enhance AI names its output `_scale_<N>x_<model>-<ver>`; this one was missed before."""
    name = "02 Star E Knight - Little White Chicks Big Black Monster Dicks 13_scale_2x_ahq-12.mp4"
    up = FileFeatures.from_stash_file(_file("/lib/" + name, video_codec="hevc", width=1440, height=1080,
                                            frame_rate=59.94, bit_rate=8_000_000, size=900_000_000,
                                            fingerprints=[{"type": "oshash", "value": "up"}]))
    assert up.upscale_name
    orig = mk("orig", codec="av1", width=704, height=480, bit_rate=1_500_000, size=200_000_000)
    assert is_upscale(up, [orig]) and not is_upscale(orig, [up], codec_guess=True)
    who, why = better(up, orig, upscale=OWNER)
    assert who == "b" and "upscale" in why
    assert suggest([up, orig], upscale=UpscaleRules(policy="keep_original")).keep == ["orig"]
    # fractional scales and any case
    for stamp in ("x_scale_1.5x_prob-3.mp4", "x_SCALE_4X_amq-13.mkv"):
        assert FileFeatures.from_stash_file(_file("/lib/" + stamp)).upscale_name, stamp
    assert not FileFeatures.from_stash_file(_file("/lib/x_scale_model.mp4")).upscale_name


def test_custom_patterns():
    rules = UpscaleRules(policy="keep_both", patterns=("remaster", "[4k", "/ai/"))
    # a custom name pattern; the defaults are gone
    assert FileFeatures.from_stash_file(_file("/lib/Scene REMASTER.mp4"), upscale=rules).upscale_name
    assert not FileFeatures.from_stash_file(_file("/lib/Scene_upscaled.mp4"), upscale=rules).upscale_name
    assert not FileFeatures.from_stash_file(_file("/lib/upscaled/a.mp4"), upscale=rules).upscale_path
    # an invalid regex is matched as plain text
    assert FileFeatures.from_stash_file(_file("/lib/Scene [4K].mp4"), upscale=rules).upscale_name
    assert not FileFeatures.from_stash_file(_file("/lib/Scene 4K.mp4"), upscale=rules).upscale_name
    # a pattern with a slash is matched against the whole path, the others against the file name only
    assert FileFeatures.from_stash_file(_file("/lib/AI/a.mp4"), upscale=rules).upscale_path
    assert not FileFeatures.from_stash_file(_file("/lib/remaster/a.mp4"), upscale=rules).upscale_name
    # no patterns at all: only the encoder tag (and the codec guess when on) can find an upscale
    bare = UpscaleRules(policy="keep_both", patterns=())
    f = FileFeatures.from_stash_file(_file("/lib/upscaled/x_upscaled.mp4"), upscale=bare)
    assert not f.upscale_name and not f.upscale_path


def test_a_long_file_without_a_stash_id_is_never_an_excerpt_source():
    # job 536 (2026-12-07): Anal Vision 26 (3590 s, 124713) and Black Teen Punishment #2 Part 1 (3526 s, two scenes
    # inside, 117539/124707) are movies under the cap with no stash-box ID; they split first
    for long_s, short_s in ((3590.0, 1168.0), (3526.0, 1575.0)):
        movie, scene_ = mk("movie", duration=long_s), mk("scene", duration=short_s)
        keys = single_scene_keys([(movie, {"stash_ids": []}), (scene_, {"stash_ids": STASHDB})])
        assert keys == {"scene"}
        s = suggest([scene_, movie], kind="contained", single_scene=keys, longer_copy="keep_longer")
        assert s.flags == ["split_first"] and s.delete == []
