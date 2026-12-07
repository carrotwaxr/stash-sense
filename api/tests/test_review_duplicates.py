"""scene_duplicates review type (#130) end to end against FakeStash."""

import os
from duplicates import health

import pytest

import curation_settings
import features
from content_fingerprint.store import ContentFpStore
from curation_settings import CurationSettings, Exclusion
from recommendations_db import RecommendationsDB
from review.duplicates import SceneDuplicatesReviewType
from review.service import Rejected, ReviewService
from review.store import ReviewStore
from review.types import InvalidOption, TargetMissing, get_review_type
from tests.fake_stash import FakeStash

GB = 1024 ** 3
CODECS = ("h264", "hevc", "wmv3", "mpeg4", "av1", "vp9", "vc1")


@pytest.fixture(autouse=True)
def show_unfinished(monkeypatch):
    monkeypatch.setattr(features, "show_unfinished", lambda: True)


@pytest.fixture(autouse=True)
def data_dir(tmp_path, monkeypatch):
    d = tmp_path / "data"
    d.mkdir()
    monkeypatch.setenv("DATA_DIR", str(d))
    return d


@pytest.fixture
def db(tmp_path):
    return RecommendationsDB(tmp_path / "stash_sense.db")


@pytest.fixture
def store(db):
    return ReviewStore(db.db_path)


@pytest.fixture
def stash():
    return FakeStash()


@pytest.fixture
def svc(db, store, stash):
    return ReviewService(db, store, stash)


RT = SceneDuplicatesReviewType()


def rec_for(db, cls, scene_ids, *, files=None, moments=None, review_of=None):
    """A scene_duplicates rec; files[i] is the oshash of scene_ids[i]'s file named in the pair. ``review_of``: the
    class a review card's pairs would have had without the frame check."""
    pairs = []
    for i in range(1, len(scene_ids)):
        m = (moments or {}).get(i, {"t_a": 60, "t_b": 60})
        pairs.append({
            "scene_a": scene_ids[0], "scene_b": scene_ids[i],
            "file_a": files[0] if files else None, "file_b": files[i] if files else None,
            "sources": ["phash"], "cls": cls, "evidence": {}, "moment": m,
            **({"review_of": review_of} if review_of else {}),
        })
    details = {"cls": cls, "scene_ids": list(scene_ids), "pairs": pairs}
    if review_of:
        details["review_of"] = review_of
    rid = db.create_recommendation(
        "scene_duplicates", "scene_set", f"{cls}:{'-'.join(scene_ids)}", details, confidence=1.0,
    )
    return db.get_recommendation(rid)


def pair(stash, *, a=None, b=None, sa=None, sb=None):
    """Two scenes with one file each; a and b are add_file kwargs, sa and sb add_scene kwargs."""
    a = {"path": "/m/a.mp4", "size": 2 * GB, "oshash": "aaaa", "md5": "ma", **(a or {})}
    b = {"path": "/m/b.mp4", "size": 1 * GB, "oshash": "bbbb", "md5": "mb", **(b or {})}
    fa = stash.add_file(a.pop("path"), a.pop("size"), **a)
    fb = stash.add_file(b.pop("path"), b.pop("size"), **b)
    s1 = stash.add_scene(fa, **{"title": "scene one", **(sa or {})})
    s2 = stash.add_scene(fb, **{"title": "scene two", **(sb or {})})
    return s1, s2, fa, fb


async def accept(svc, rec, option=None):
    p = await svc.preview(rec.id, option)
    return await svc.accept(rec.id, option=p["option"], plan_token=p["plan_token"],
                            confirm_delete=[f["file_id"] for f in p["plan"]["delete_files"]])


def test_registered():
    rt = get_review_type("scene_duplicates")
    assert isinstance(rt, SceneDuplicatesReviewType)
    assert rt.display_name == "Duplicate Scenes"


# ---------------- keeper pick by file hash ----------------

async def test_pick_applies_exact_file(svc, stash, db):
    # Scene one's file is listed first on the card but sorts last by oshash.
    s1, s2, fa, fb = pair(stash, a={"oshash": "ffff"}, b={"oshash": "1111", "width": 1280, "height": 720})
    rec = rec_for(db, "duplicate", [s1, s2], files=["ffff", "1111"])

    p = await RT.preview(rec, None, stash)
    pick = next(c for c in p.choices if c["field"] == "keep")
    assert [v["value"] for v in pick["values"]] == ["ffff", "1111"]  # card order
    assert p.default_option == {"keep": "ffff", "keep_extra": ""}

    p = await RT.preview(rec, {"keep": pick["values"][1]["value"]}, stash)
    assert [f.file_id for f in p.plan.keep_files] == [fb]
    assert [f.file_id for f in p.plan.delete_files] == [fa]

    out = await accept(svc, rec, {"keep": "1111"})
    assert out["entry"]["status"] == "applied"
    assert fb in stash.files and fa not in stash.files
    assert out["label_id"] is not None  # the correction carries the oshashes


async def test_identical_oshash_copies_resolve_to_one_file(svc, stash, db):
    s1, s2, fa, fb = pair(stash, a={"oshash": "same", "md5": "m"}, b={"oshash": "same", "md5": "m"})
    rec = rec_for(db, "duplicate", [s1, s2])

    p = await RT.preview(rec, None, stash)
    assert len(p.plan.keep_files) == 1 and len(p.plan.delete_files) == 1
    keys = [v["value"] for v in next(c for c in p.choices if c["field"] == "keep")["values"]]
    assert len(set(keys)) == 2
    assert p.high_confidence

    await accept(svc, rec)
    assert len({fa, fb} & set(stash.files)) == 1


async def test_unresolvable_pick_is_held(svc, stash, db):
    s1, s2, fa, fb = pair(stash)
    rec = rec_for(db, "duplicate", [s1, s2])

    with pytest.raises(InvalidOption):
        await RT.preview(rec, {"keep": "gone"}, stash)
    with pytest.raises(InvalidOption):
        await RT.preview(rec, {"keep": "aaaa", "keep_extra": "gone"}, stash)
    with pytest.raises(InvalidOption):
        await RT.preview(rec, {"keep": "aaaa", "keep_extra": "aaaa"}, stash)
    with pytest.raises(Rejected):
        await svc.preview(rec.id, {"keep": "gone"})
    assert stash.writes == 0 and {fa, fb} <= set(stash.files)


# ---------------- merge plan ----------------

async def test_merge_values_union(svc, stash, db):
    fd = stash.add_file("/m/d.mp4", GB, oshash="dddd")
    f1 = stash.add_file("/m/1.mp4", GB, oshash="1111", width=1280, height=720)
    f2 = stash.add_file("/m/2.mp4", GB, oshash="2222", width=1280, height=720)
    dest = stash.add_scene(
        fd, title="Dest", play_count=3, performer_ids=["p1", "p2"], tag_ids=["t1"], urls=["u1"],
        groups=[{"group_id": "g1", "scene_index": 1}, {"group_id": "g2", "scene_index": None}],
        gallery_ids=["x1"])
    src1 = stash.add_scene(
        f1, title="Source one", date="2020-01-01", rating100=80, performer_ids=["p2", "p3"], tag_ids=["t2"],
        urls=["u1", "u2"], groups=[{"group_id": "g1", "scene_index": 5}, {"group_id": "g3", "scene_index": None}],
        gallery_ids=["x2"])
    src2 = stash.add_scene(f2, title="Source two", date="2019-05-05", organized=True, code="C-2",
                           tag_ids=["t3", "t1"])
    rec = rec_for(db, "duplicate", [dest, src1, src2])

    p = await RT.preview(rec, None, stash)
    m = p.plan.merge
    assert m.destination == dest and m.sources == [src1, src2]
    assert m.values == {
        "date": "2020-01-01",
        "code": "C-2",
        "rating100": 80,
        "organized": True,
        "urls": ["u1", "u2"],
        "performer_ids": ["p1", "p2", "p3"],
        "tag_ids": ["t1", "t2", "t3"],
        "groups": [{"group_id": "g1", "scene_index": 1}, {"group_id": "g2", "scene_index": None},
                   {"group_id": "g3", "scene_index": None}],
        "gallery_ids": ["x1", "x2"],
    }
    assert "title" not in m.values
    assert sorted(f.file_id for f in p.plan.delete_files) == sorted([f1, f2])
    assert {f.file_id: f.scene_id for f in p.plan.delete_files} == {f1: src1, f2: src2}
    assert p.plan.primary_file is None

    await accept(svc, rec)
    s = stash.scenes[dest]
    assert src1 not in stash.scenes and src2 not in stash.scenes
    assert s["title"] == "Dest" and s["date"] == "2020-01-01" and s["organized"] is True
    assert s["performer_ids"] == ["p1", "p2", "p3"] and s["file_ids"] == [fd]


SDB = "https://stashdb.org/graphql"
TPDB = "https://theporndb.net/graphql"


async def test_merge_carries_stash_ids(svc, stash, db):
    """A source's stash-box IDs survive the merge: an endpoint the destination lacks moves over; a second ID on an
    endpoint the destination already has can't (Stash allows one per endpoint), so it is kept as a URL."""
    fd = stash.add_file("/m/d.mp4", GB, oshash="dddd")
    f1 = stash.add_file("/m/1.mp4", GB, oshash="1111", width=1280, height=720)
    dest = stash.add_scene(fd, title="Dest", play_count=3, urls=["u1"],
                           stash_ids=[{"endpoint": SDB, "stash_id": "aaa"}])
    src = stash.add_scene(f1, title="Source", stash_ids=[{"endpoint": SDB, "stash_id": "bbb"},
                                                         {"endpoint": TPDB, "stash_id": "ccc"}])
    rec = rec_for(db, "duplicate", [dest, src])

    m = (await RT.preview(rec, None, stash)).plan.merge
    assert m.destination == dest
    assert m.values["stash_ids"] == [{"endpoint": SDB, "stash_id": "aaa"}, {"endpoint": TPDB, "stash_id": "ccc"}]
    assert m.values["urls"] == ["u1", "https://stashdb.org/scenes/bbb"]

    await accept(svc, rec)
    s = stash.scenes[dest]
    assert s["stash_ids"] == m.values["stash_ids"] and s["urls"] == m.values["urls"]


async def test_merge_moves_stash_id_to_unlinked_destination(svc, stash, db):
    fd = stash.add_file("/m/d.mp4", GB, oshash="dddd")
    f1 = stash.add_file("/m/1.mp4", GB, oshash="1111", width=1280, height=720)
    dest = stash.add_scene(fd, title="Dest", play_count=3)
    src = stash.add_scene(f1, title="Source", stash_ids=[{"endpoint": SDB, "stash_id": "bbb"}])
    rec = rec_for(db, "duplicate", [dest, src])

    await accept(svc, rec)
    assert stash.scenes[dest]["stash_ids"] == [{"endpoint": SDB, "stash_id": "bbb"}]
    assert stash.scenes[dest]["urls"] == []


async def test_destination_is_history_scene(svc, stash, db):
    s1, s2, fa, fb = pair(stash, a={"width": 1280, "height": 720},
                          sa={"play_count": 2, "rating100": 60}, sb={"title": "no history"})
    rec = rec_for(db, "duplicate", [s1, s2])

    p = await RT.preview(rec, None, stash)
    assert p.default_option["keep"] == "bbbb"  # the history scene's file loses
    assert p.plan.merge.destination == s1 and p.plan.merge.sources == [s2]
    assert [(f.file_id, f.scene_id) for f in p.plan.delete_files] == [(fa, s1)]
    pf = p.plan.primary_file
    assert (pf.scene_id, pf.before, pf.after) == (s1, fa, fb)
    assert p.evidence["playback"]["scene_id"] == s1

    await accept(svc, rec)
    assert list(stash.scenes) == [s1]
    s = stash.scenes[s1]
    assert s["file_ids"] == [fb] and s["title"] == "scene one" and s["play_count"] == 2 and s["rating100"] == 60


async def test_mislabel_never_unions(svc, stash, db):
    s1, s2, fa, fb = pair(stash, sa={"title": "Right", "performer_ids": ["p1"], "play_count": 1},
                          sb={"title": "Wrong", "performer_ids": ["p2"], "tag_ids": ["t2"], "date": "2021-01-01"})
    rec = rec_for(db, "mislabel", [s1, s2])

    p = await RT.preview(rec, None, stash)
    mf = next(c for c in p.choices if c["field"] == "metadata_from")
    assert [v["value"] for v in mf["values"]] == [s1, s2]
    assert p.default_option["metadata_from"] == s1
    assert p.plan.merge.destination == s1 and p.plan.merge.values == {}
    assert not p.high_confidence

    p = await RT.preview(rec, {"metadata_from": s2}, stash)
    assert p.plan.merge.destination == s2 and p.plan.merge.sources == [s1]
    assert p.plan.merge.values == {}
    # s2's file loses the tie, so it is deleted and primary moves to the kept file
    assert [f.file_id for f in p.plan.delete_files] == [fb]
    assert (p.plan.primary_file.scene_id, p.plan.primary_file.after) == (s2, fa)

    with pytest.raises(InvalidOption):
        await RT.preview(rec, {"metadata_from": "999"}, stash)

    await accept(svc, rec, {"metadata_from": s2})
    assert list(stash.scenes) == [s2]
    s = stash.scenes[s2]
    assert (s["title"], s["performer_ids"], s["tag_ids"], s["date"]) == ("Wrong", ["p2"], ["t2"], "2021-01-01")
    assert s["file_ids"] == [fa]


# ---------------- batch eligibility ----------------

async def test_batch_eligible_only_identical_or_same_encode(stash, db, data_dir):
    # same md5, different oshash
    s1, s2, *_ = pair(stash, a={"md5": "same"}, b={"md5": "same"})
    rec = rec_for(db, "duplicate", [s1, s2])
    p = await RT.preview(rec, None, stash)
    assert p.high_confidence
    # the option differs from the default
    other = "bbbb" if p.default_option["keep"] == "aaaa" else "aaaa"
    p = await RT.preview(rec, {"keep": other}, stash)
    assert not p.high_confidence

    assert p.evidence["flags"] == ["tie"]  # a tie is fine when the deleted file is identical

    # same encode: codec, size and duration within 1 s; the keeper wins on bits per pixel
    s3, s4, f3, f4 = pair(stash, a={"oshash": "c1", "duration": 600.0}, b={"oshash": "c2", "duration": 600.6})
    stash.files[f4]["bit_rate"] = 8_000_000
    p = await RT.preview(rec_for(db, "duplicate", [s3, s4]), None, stash)
    assert p.default_option["keep"] == "c2" and p.evidence["flags"] == []
    assert p.high_confidence
    # the same encode at a tie: not identical, so reviewed one by one
    s3b, s4b, *_ = pair(stash, a={"oshash": "t1", "duration": 600.0}, b={"oshash": "t2", "duration": 600.6})
    p = await RT.preview(rec_for(db, "duplicate", [s3b, s4b]), None, stash)
    assert p.evidence["flags"] == ["tie"] and not p.high_confidence
    # supercut: the longer file is kept too, so nothing is deleted
    s3c, s4c, *_ = pair(stash, a={"oshash": "sc1", "duration": 600.0, "md5": "z"},
                        b={"oshash": "sc2", "duration": 3000.0, "width": 1280, "height": 720, "md5": "z"})
    p = await RT.preview(rec_for(db, "duplicate", [s3c, s4c]), None, stash)
    assert "supercut_candidate" in p.evidence["flags"] and p.plan.delete_files == []
    assert not p.high_confidence
    # a flagged suggestion that still deletes an identical copy
    f5 = stash.add_file("/m/sc3.mp4", GB, oshash="sc3", md5="z", duration=600.0)
    s5c = stash.add_scene(f5)
    p = await RT.preview(rec_for(db, "duplicate", [s3c, s4c, s5c]), None, stash)
    assert "supercut_candidate" in p.evidence["flags"] and len(p.plan.delete_files) == 1
    assert not p.high_confidence
    # duration 2 s apart
    s5, s6, *_ = pair(stash, a={"oshash": "d1", "duration": 600.0}, b={"oshash": "d2", "duration": 602.0})
    assert not (await RT.preview(rec_for(db, "duplicate", [s5, s6]), None, stash)).high_confidence
    # different resolution
    s7, s8, *_ = pair(stash, a={"oshash": "e1"}, b={"oshash": "e2", "width": 1280, "height": 720})
    assert not (await RT.preview(rec_for(db, "duplicate", [s7, s8]), None, stash)).high_confidence

    # held: every file failed its health check
    fs = ContentFpStore(os.path.join(data_dir, "content_fp.db"))
    for h in ("h1", "h2"):
        fs.put_health(fs.upsert_file(h, 3 * GB), "suspect", ["frozen"], {"points": 24, "version": health.HEALTH_VERSION})
    for h in ("o1", "o2"):    # failed an older version of the check: unknown until the job checks it again
        fs.put_health(fs.upsert_file(h, 3 * GB), "suspect", ["frozen"], {"points": 24})
    fs.close()
    s11, s12, *_ = pair(stash, a={"oshash": "o1", "md5": "x", "size": 3 * GB},
                        b={"oshash": "o2", "md5": "x", "size": 3 * GB})
    p = await RT.preview(rec_for(db, "duplicate", [s11, s12]), None, stash)
    assert "held_unhealthy" not in p.evidence["flags"] and len(p.plan.delete_files) == 1
    s9, s10, *_ = pair(stash, a={"oshash": "h1", "md5": "x", "size": 3 * GB},
                       b={"oshash": "h2", "md5": "x", "size": 3 * GB})
    p = await RT.preview(rec_for(db, "duplicate", [s9, s10]), None, stash)
    assert "held_unhealthy" in p.evidence["flags"] and not p.high_confidence
    assert p.plan.delete_files == []
    assert {f["health"] for s in p.evidence["scenes"] for f in s["files"]} == {"suspect"}

    # identical files under any other class
    for cls in ("mislabel", "language_variant", "contained", "partial", "review"):
        a, b, *_ = pair(stash, a={"oshash": f"{cls}1", "md5": "y"}, b={"oshash": f"{cls}2", "md5": "y"})
        assert not (await RT.preview(rec_for(db, cls, [a, b]), None, stash)).high_confidence, cls


# ---------------- classes that keep files ----------------

@pytest.mark.parametrize("cls", ["partial", "review"])
async def test_partial_card_is_empty_plan(svc, stash, db, cls):
    s1, s2, fa, fb = pair(stash, b={"width": 1280, "height": 720})
    rec = rec_for(db, cls, [s1, s2])

    p = await RT.preview(rec, None, stash)
    assert p.plan.is_empty
    assert p.default_option == {"keep": "aaaa", "keep_extra": ""}

    out = await accept(svc, rec)
    assert out["entry"]["status"] == "applied"
    assert stash.writes == 0 and {s1, s2} <= set(stash.scenes) and {fa, fb} <= set(stash.files)
    assert db.get_recommendation(rec.id).status == "resolved"


async def test_language_variant_keeps_both_files(svc, stash, db):
    s1, s2, fa, fb = pair(stash, b={"width": 1280, "height": 720})
    rec = rec_for(db, "language_variant", [s1, s2])

    p = await RT.preview(rec, None, stash)
    assert p.plan.delete_files == [] and p.plan.primary_file is None
    assert p.plan.merge.destination == s1 and p.plan.merge.sources == [s2]

    await accept(svc, rec)
    assert list(stash.scenes) == [s1] and stash.scenes[s1]["file_ids"] == [fa, fb]


async def test_contained_keeps_long_file(stash, db):
    # the long file is better: the short one goes
    s1, s2, fa, fb = pair(stash, a={"duration": 1000.0}, b={"duration": 800.0, "width": 1280, "height": 720})
    rec = rec_for(db, "contained", [s1, s2])
    p = await RT.preview(rec, None, stash)
    assert [f.file_id for f in p.plan.delete_files] == [fb]
    # picking the short file alone still keeps the long one
    p = await RT.preview(rec, {"keep": "bbbb", "keep_extra": ""}, stash)
    assert fa not in p.plan.delete_file_ids and p.plan.delete_files == []

    # the short file is better: both kept
    s3, s4, fc, fd = pair(stash, a={"oshash": "long", "duration": 1000.0, "width": 1280, "height": 720},
                          b={"oshash": "short", "duration": 800.0})
    p = await RT.preview(rec_for(db, "contained", [s3, s4]), None, stash)
    assert p.plan.delete_files == []
    assert not p.high_confidence


async def test_contained_split_first_no_merge(svc, stash, db):
    # the long file is a 100-minute movie: it holds several scenes, so nothing happens until it is split
    s1, s2, fa, fb = pair(stash, a={"duration": 6000.0}, b={"duration": 1200.0, "width": 1280, "height": 720},
                          sb={"play_count": 4})
    rec = rec_for(db, "contained", [s1, s2])

    p = await RT.preview(rec, None, stash)
    assert "split_first" in p.evidence["flags"]
    assert p.plan.merge is None and p.plan.delete_files == [] and p.plan.primary_file is None
    assert "split the longer file first" in p.evidence["keeper_reason"].lower()
    assert "split the longer file first" in p.summary.lower()
    assert not p.high_confidence

    out = await accept(svc, rec)
    assert out["entry"]["status"] == "applied"
    assert {s1, s2} <= set(stash.scenes) and {fa, fb} <= set(stash.files)

    # the same card whatever the quality
    s3, s4, *_ = pair(stash, a={"oshash": "l2", "duration": 6000.0}, b={"oshash": "s2", "duration": 1200.0})
    p = await RT.preview(rec_for(db, "contained", [s3, s4]), None, stash)
    assert "split_first" in p.evidence["flags"] and p.plan.merge is None and p.plan.delete_files == []


async def test_contained_keep_both_no_merge(stash, db):
    # a re-cut where the short file is better: both stay, so the scenes stay separate
    s1, s2, *_ = pair(stash, a={"duration": 1000.0, "width": 1280, "height": 720}, b={"duration": 800.0})
    p = await RT.preview(rec_for(db, "contained", [s1, s2]), None, stash)
    assert p.plan.delete_files == [] and p.plan.merge is None
    assert "split_first" not in p.evidence["flags"] and not p.high_confidence


async def test_contained_equal_quality_longer_cut_wins(stash, db):
    # at equal quality the longer, more complete cut is kept and the short scene merges into it
    s1, s2, fa, fb = pair(stash, a={"duration": 1000.0}, b={"duration": 800.0})
    p = await RT.preview(rec_for(db, "contained", [s1, s2]), None, stash)
    assert [f.file_id for f in p.plan.delete_files] == [fb]
    assert p.plan.merge.destination == s1 and p.plan.merge.sources == [s2]


async def test_contained_delete_short_merges_into_long(svc, stash, db):
    # a re-cut where the long cut is better; the short scene has the history
    s1, s2, fa, fb = pair(
        stash, a={"duration": 1000.0}, b={"duration": 800.0, "width": 1280, "height": 720},
        sa={"title": "Long title", "performer_ids": ["p1"]},
        sb={"title": "Short title", "play_count": 5, "rating100": 90, "date": "2020-02-02",
            "performer_ids": ["p2"], "tag_ids": ["t1"]})
    rec = rec_for(db, "contained", [s1, s2])

    p = await RT.preview(rec, None, stash)
    m = p.plan.merge
    assert m.destination == s1 and m.sources == [s2]
    assert [f.file_id for f in p.plan.delete_files] == [fb]
    assert "title" not in m.values  # the long scene's values win
    assert m.values["date"] == "2020-02-02" and m.values["rating100"] == 90
    assert m.values["performer_ids"] == ["p1", "p2"] and m.values["tag_ids"] == ["t1"]
    assert p.plan.primary_file is None
    assert "merge 2 scenes" in p.summary and "delete 1 file" in p.summary
    assert not p.high_confidence

    await accept(svc, rec)
    assert list(stash.scenes) == [s1] and fb not in stash.files and fa in stash.files
    s = stash.scenes[s1]
    assert s["title"] == "Long title" and s["date"] == "2020-02-02" and s["performer_ids"] == ["p1", "p2"]


async def test_contained_user_deletes_short_of_split_first_card(svc, stash, db):
    s1, s2, fa, fb = pair(stash, a={"duration": 3000.0}, b={"duration": 600.0, "width": 1280, "height": 720},
                          sb={"play_count": 4, "title": "short"})
    rec = rec_for(db, "contained", [s1, s2])

    p = await RT.preview(rec, {"keep": "aaaa", "keep_extra": ""}, stash)
    assert p.plan.merge.destination == s1 and p.plan.merge.sources == [s2]
    assert [f.file_id for f in p.plan.delete_files] == [fb]
    assert fa not in p.plan.delete_file_ids

    # the long file is never deleted, whatever is picked
    for pick in ({"keep": "bbbb", "keep_extra": ""}, {"keep": "bbbb", "keep_extra": "aaaa"}):
        p = await RT.preview(rec, pick, stash)
        assert fa not in p.plan.delete_file_ids and p.plan.merge is None

    await accept(svc, rec, {"keep": "aaaa", "keep_extra": ""})
    assert list(stash.scenes) == [s1] and fb not in stash.files and fa in stash.files


STASHDB = [{"endpoint": "https://stashdb.org/graphql", "stash_id": "x"}]


async def test_contained_excerpt_of_a_single_scene_merges_and_deletes(svc, stash, db, monkeypatch):
    """Card 124869: the long file runs under an hour, so it is one scene and the clip is an excerpt, not a split."""
    async def keep_longer(stash, **kw):
        return Exclusion(CurationSettings.from_plugin_config({"longerCopyPolicy": "keep_longer"}), frozenset(), 0.0)

    monkeypatch.setattr(curation_settings, "current", keep_longer)
    s1, s2, fa, fb = pair(stash, a={"duration": 2886.0, "width": 960, "height": 540},
                          b={"duration": 310.0, "width": 1280, "height": 720},
                          sa={"stash_ids": STASHDB, "organized": True}, sb={"title": "clip", "tag_ids": ["t1"]})
    rec = rec_for(db, "contained", [s2, s1])
    p = await RT.preview(rec, None, stash)
    assert p.evidence["flags"] == ["excerpt"]
    assert [f.file_id for f in p.plan.delete_files] == [fb]
    assert p.plan.merge.destination == s1 and p.plan.merge.sources == [s2]
    assert p.plan.merge.values == {"tag_ids": ["t1"]}
    assert not p.high_confidence
    await accept(svc, rec)
    assert list(stash.scenes) == [s1] and fb not in stash.files and fa in stash.files

    # without a stash-box ID on the long scene too (owner verdicts 2026-12-07: 124879, 124881, 124885)
    s3, s4, f3, f4 = pair(stash, a={"oshash": "l2", "duration": 1957.0}, b={"oshash": "s2", "duration": 1033.0})
    p = await RT.preview(rec_for(db, "contained", [s3, s4]), None, stash)
    assert p.evidence["flags"] == ["excerpt"] and [f.file_id for f in p.plan.delete_files] == [f4]

    # a long file over an hour is a full movie, StashDB ID or not: split first (124877, 124883, 124887, 124888)
    s7, s8, *_ = pair(stash, a={"oshash": "l4", "duration": 4644.0}, b={"oshash": "s4", "duration": 1962.0},
                      sa={"stash_ids": STASHDB})
    p = await RT.preview(rec_for(db, "contained", [s7, s8]), None, stash)
    assert p.evidence["flags"] == ["split_first"] and p.plan.delete_files == []

    # a shorter scene the curator split out is never an excerpt (cards 124626, 124682)
    cuts = stash.add_group("[curator] Split Cuts")
    s5, s6, *_ = pair(stash, a={"oshash": "l3", "duration": 2886.0}, b={"oshash": "s3", "duration": 310.0},
                      sa={"stash_ids": STASHDB}, sb={"groups": [{"group_id": cuts, "scene_index": 2}]})
    p = await RT.preview(rec_for(db, "contained", [s5, s6]), None, stash)
    assert p.evidence["flags"] == ["split_first"] and p.plan.delete_files == []


# ---------------- review cards the frame check made ----------------

def grey_contained(stash, db):
    """Card 124869 as the frame check left it: a clip inside a longer StashDB scene, frames only somewhat alike."""
    s1, s2, fa, fb = pair(stash, a={"duration": 2886.0, "width": 960, "height": 540},
                          b={"duration": 310.0, "width": 1280, "height": 720},
                          sa={"stash_ids": STASHDB, "organized": True}, sb={"title": "clip", "tag_ids": ["t1"]})
    return rec_for(db, "review", [s2, s1], review_of="contained"), s1, s2, fa, fb


async def test_review_of_contained_changes_nothing_by_default(svc, stash, db):
    rec, s1, s2, fa, fb = grey_contained(stash, db)
    p = await RT.preview(rec, None, stash)
    assert p.plan.is_empty and p.plan.merge is None and p.plan.delete_files == []
    assert p.default_option == {"keep": "", "keep_extra": ""}
    assert [c["field"] for c in p.choices] == ["keep", "keep_extra"]
    keep = next(c for c in p.choices if c["field"] == "keep")
    assert [v["value"] for v in keep["values"]] == ["", "bbbb", "aaaa"]
    assert not p.high_confidence
    assert p.evidence["cls"] == "review" and p.evidence["review_of"] == "contained"
    assert "Accept only resolves" in p.summary

    out = await accept(svc, rec)
    assert out["entry"]["status"] == "applied" and stash.writes == 0
    assert {s1, s2} <= set(stash.scenes) and {fa, fb} <= set(stash.files)


async def test_review_of_contained_honours_a_picked_keeper(svc, stash, db):
    rec, s1, s2, fa, fb = grey_contained(stash, db)
    p = await RT.preview(rec, {"keep": "aaaa", "keep_extra": ""}, stash)
    assert [f.file_id for f in p.plan.delete_files] == [fb]
    assert p.plan.merge.destination == s1 and p.plan.merge.sources == [s2]
    assert p.plan.merge.values == {"tag_ids": ["t1"]}
    assert not p.high_confidence

    # picking the short file still keeps the long one, and nothing merges
    for pick in ({"keep": "bbbb", "keep_extra": ""}, {"keep": "bbbb", "keep_extra": "aaaa"}):
        p = await RT.preview(rec, pick, stash)
        assert p.plan.delete_files == [] and p.plan.merge is None

    out = await accept(svc, rec, {"keep": "aaaa", "keep_extra": ""})
    assert out["entry"]["status"] == "applied"
    assert list(stash.scenes) == [s1] and fb not in stash.files and fa in stash.files


async def test_review_of_duplicate_is_never_batched(svc, stash, db):
    # identical files: a plain duplicate card would be batch eligible
    s1, s2, fa, fb = pair(stash, a={"md5": "same"}, b={"md5": "same"})
    rec = rec_for(db, "review", [s1, s2], review_of="duplicate")
    p = await RT.preview(rec, None, stash)
    assert p.plan.is_empty and not p.high_confidence
    for pick in ({"keep": "aaaa"}, {"keep": "aaaa", "keep_extra": ""}):
        p = await RT.preview(rec, pick, stash)
        assert [f.file_id for f in p.plan.delete_files] == [fb] and p.plan.merge.destination == s1
        assert not p.high_confidence
    assert (await RT.preview(rec, None, stash)).high_confidence is False


async def test_review_of_mislabel_stays_keep_all(stash, db):
    s1, s2, *_ = pair(stash, b={"width": 1280, "height": 720})
    p = await RT.preview(rec_for(db, "review", [s1, s2], review_of="mislabel"), None, stash)
    assert p.plan.is_empty and p.choices == []
    assert p.default_option == {"keep": "aaaa", "keep_extra": ""}


async def test_plain_review_card_is_unchanged(stash, db):
    s1, s2, *_ = pair(stash, b={"width": 1280, "height": 720})
    rec = rec_for(db, "review", [s1, s2])
    p = await RT.preview(rec, None, stash)
    assert p.plan.is_empty and p.choices == [] and "review_of" not in p.evidence
    assert p.default_option == {"keep": "aaaa", "keep_extra": ""}
    p = await RT.preview(rec, {"keep": "bbbb"}, stash)
    assert p.plan.is_empty
    with pytest.raises(InvalidOption):
        await RT.preview(rec, {"keep": ""}, stash)


# ---------------- curator work-queue groups ----------------

async def test_curator_groups_follow_only_kept_files(svc, stash, db):
    movie = stash.add_group("Some Movie")
    cull = stash.add_group("[curator] Cull: U unidentified")
    cuts = stash.add_group("[curator] Split Cuts")
    mine = stash.add_group("[curator] Week · New Acquisitions")
    s1, s2, fa, fb = pair(
        stash, b={"width": 1280, "height": 720},
        sa={"play_count": 2, "groups": [{"group_id": mine, "scene_index": None}]},
        sb={"groups": [{"group_id": cull, "scene_index": None}, {"group_id": movie, "scene_index": 3},
                       {"group_id": cuts, "scene_index": None}]})
    rec = rec_for(db, "duplicate", [s1, s2])
    p = await RT.preview(rec, None, stash)
    assert [f.file_id for f in p.plan.delete_files] == [fb] and p.plan.merge.destination == s1
    # the source's file is deleted: its curator labels go with it, the movie stays; the destination's own stay
    assert p.plan.merge.values["groups"] == [{"group_id": mine, "scene_index": None},
                                             {"group_id": movie, "scene_index": 3}]
    await accept(svc, rec)
    assert {g["group_id"] for g in stash.scenes[s1]["groups"]} == {mine, movie}

    # a source whose file is kept carries its curator labels along with the file
    s3, s4, *_ = pair(stash, a={"oshash": "lv1"}, b={"oshash": "lv2"}, sa={"play_count": 1},
                      sb={"groups": [{"group_id": cuts, "scene_index": None}]})
    p = await RT.preview(rec_for(db, "language_variant", [s3, s4]), None, stash)
    assert p.plan.merge.destination == s3 and p.plan.merge.values["groups"] == [{"group_id": cuts, "scene_index": None}]


async def test_no_codec_mention_when_lists_empty(stash, db, monkeypatch):
    s1, s2, fa, fb = pair(stash, a={"codec": "h264"}, b={"codec": "hevc"})
    rec = rec_for(db, "duplicate", [s1, s2])

    p = await RT.preview(rec, None, stash)
    text = (p.summary + " " + p.evidence["keeper_reason"]).lower()
    assert not any(c in text for c in CODECS), text
    assert p.default_option["keep"] == "bbbb"

    async def disfavor_hevc(stash, **kw):
        return Exclusion(CurationSettings(disfavored_video_codecs=("hevc",)), frozenset(), 0.0)

    monkeypatch.setattr(curation_settings, "current", disfavor_hevc)
    p = await RT.preview(rec, None, stash)
    assert p.default_option["keep"] == "aaaa" and "hevc" in p.evidence["keeper_reason"]


async def test_upscale_settings_decide_the_keeper(stash, db, monkeypatch):
    # a is the original; b is an AI upscale by its name with more detail
    s1, s2, fa, fb = pair(stash, a={"codec": "h264"},
                          b={"path": "/m/b_upscaled.mp4", "codec": "av1", "width": 3840, "height": 2160})
    rec = rec_for(db, "duplicate", [s1, s2])
    policy = {}

    async def current(stash, **kw):
        return Exclusion(CurationSettings.from_plugin_config(policy), frozenset(), 0.0)

    monkeypatch.setattr(curation_settings, "current", current)
    p = await RT.preview(rec, None, stash)   # default: none, the upscale is just a better copy
    assert (p.default_option["keep"], p.default_option["keep_extra"]) == ("bbbb", "")
    policy["upscalePolicy"] = "keep_original"
    p = await RT.preview(rec, None, stash)
    assert (p.default_option["keep"], p.default_option["keep_extra"]) == ("aaaa", "")
    policy["upscalePolicy"] = "keep_both"
    p = await RT.preview(rec, None, stash)
    assert (p.default_option["keep"], p.default_option["keep_extra"]) == ("aaaa", "bbbb")
    # the user's patterns: without a matching pattern the file is not an upscale
    policy["upscalePatterns"] = "remaster"
    p = await RT.preview(rec, None, stash)
    assert (p.default_option["keep"], p.default_option["keep_extra"]) == ("bbbb", "")


async def test_longer_copy_setting_decides_the_longer_file(stash, db, monkeypatch):
    # a is shorter and a little sharper (1.25x the detail); b is 5 times as long
    s1, s2, fa, fb = pair(stash, a={"duration": 600.0, "width": 720, "height": 400, "md5": "ma"},
                          b={"duration": 3000.0, "width": 640, "height": 360, "md5": "mb"})
    rec = rec_for(db, "duplicate", [s1, s2])
    policy = {}

    async def current(stash, **kw):
        return Exclusion(CurationSettings.from_plugin_config(policy), frozenset(), 0.0)

    monkeypatch.setattr(curation_settings, "current", current)
    p = await RT.preview(rec, None, stash)   # default: both kept, so nothing is deleted
    assert (p.default_option["keep"], p.default_option["keep_extra"]) == ("aaaa", "bbbb")
    assert "supercut_candidate" in p.evidence["flags"] and p.plan.delete_files == []
    policy["longerCopyPolicy"] = "keep_longer"
    p = await RT.preview(rec, None, stash)
    assert (p.default_option["keep"], p.default_option["keep_extra"]) == ("bbbb", "")
    assert p.evidence["flags"] == ["longer_kept"] and len(p.plan.delete_files) == 1
    assert "longer file" in p.evidence["keeper_reason"]
    assert not p.high_confidence    # the kept file differs in duration from the deleted one
    # a clearly better short file: both kept again
    stash.files[fa]["bit_rate"] = 5_000_000
    stash.files[fa].update(width=1920, height=1080)
    p = await RT.preview(rec, None, stash)
    assert (p.default_option["keep"], p.default_option["keep_extra"]) == ("aaaa", "bbbb")
    assert "supercut_candidate" in p.evidence["flags"]


def test_batch_needs_the_same_duration_for_the_same_encode():
    from review.duplicates import _File, _same_encode
    from duplicates.keeper import FileFeatures

    def f(key, duration):
        feat = FileFeatures(key=key, codec="h264", width=640, height=360, bit_rate=1_000_000, fps=30.0,
                            duration=duration, size=GB, ext="mp4")
        return _File("1", {}, feat)

    assert _same_encode(f("a", 600.0), [f("b", 600.9)])
    assert not _same_encode(f("a", 600.0), [f("b", 602.0)])
    assert not _same_encode(f("a", 600.0), [f("b", 3000.0)])


async def test_target_missing(stash, db):
    s1, s2, fa, fb = pair(stash)
    rec = rec_for(db, "duplicate", [s1, s2])
    del stash.scenes[s2]
    with pytest.raises(TargetMissing):
        await RT.preview(rec, None, stash)

    # fewer than two files in the whole set
    s3 = stash.add_scene(stash.add_file("/m/only.mp4", GB, oshash="only"))
    with pytest.raises(TargetMissing):
        await RT.preview(rec_for(db, "duplicate", [s3]), None, stash)


async def test_evidence_shape(stash, db):
    s1, s2, fa, fb = pair(stash, b={"width": 1280, "height": 720})
    rec = rec_for(db, "duplicate", [s1, s2], files=["aaaa", "bbbb"], moments={1: {"t_a": 60, "t_b": 75}})

    p = await RT.preview(rec, None, stash)
    ev = p.evidence
    assert ev["cls"] == "duplicate" and len(ev["pairs"]) == 1
    assert [s["id"] for s in ev["scenes"]] == [s1, s2]
    f = ev["scenes"][0]["files"][0]
    assert f["file_id"] == fa and f["oshash"] == "aaaa" and f["is_primary"] and f["health"] is None
    assert ev["stills"] == [{"scene_id": s1, "file_id": fa, "t": 60}, {"scene_id": s2, "file_id": fb, "t": 75}]
    assert ev["playback"] == {"scene_id": s1, "t": 60}
    assert "merge 2 scenes" in p.summary and "delete 1 file" in p.summary and "1.0 GB" in p.summary
    assert RT.scene_ids(rec) == {s1, s2}


async def test_one_scene_set_deletes_without_merge(svc, stash, db):
    fa = stash.add_file("/m/a.mp4", GB, oshash="aaaa", width=1280, height=720)
    fb = stash.add_file("/m/b.mp4", GB, oshash="bbbb")
    s1 = stash.add_scene(fa, fb)
    rec = rec_for(db, "duplicate", [s1])

    p = await RT.preview(rec, None, stash)
    assert p.plan.merge is None
    assert [f.file_id for f in p.plan.delete_files] == [fa]
    assert (p.plan.primary_file.before, p.plan.primary_file.after) == (fa, fb)
    await accept(svc, rec)
    assert stash.scenes[s1]["file_ids"] == [fb]
