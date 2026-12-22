"""Audio-only scenes stay out of the video analyzers (#203)."""

import re

import pytest

from audio_only import AUDIO_ONLY_FILTER, without_audio_only
from content_fingerprint import stash_source
from stash_client_unified import StashClientUnified

LISTINGS = {
    "get_multi_file_scenes": {},
    "get_scenes_with_sprites": {},
    "get_scenes_for_fingerprinting": {},
    "get_scene_files_page": {"page": 1},
    "get_scenes_for_duplicates": {"page": 1},
    "get_scenes_with_files": {"page": 1},
}


def test_keeps_the_callers_filter_and_does_not_change_it():
    given = {"duration": {"value": 60, "modifier": "GREATER_THAN"}}
    assert without_audio_only(given) == {**given, "NOT": AUDIO_ONLY_FILTER}
    assert "NOT" not in given
    assert without_audio_only() == {"NOT": AUDIO_ONLY_FILTER}


def test_refuses_to_replace_an_existing_not():
    with pytest.raises(ValueError):
        without_audio_only({"NOT": {"organized": True}})


@pytest.mark.parametrize("path,audio", [
    ("/audio/show/episode.mp3", True),
    ("/audio/show/EPISODE.M4A", True),
    ("/audio/show/episode.opus", True),
    ("/vid/broken.mp4", False),        # no video stream, but a video file: still reported as broken
    ("/vid/broken.wmv", False),
    ("/vid/song.mp3.mp4", False),
])
def test_only_audio_extensions_count(path, audio):
    assert AUDIO_ONLY_FILTER["video_codec"] == {"value": "", "modifier": "IS_NULL"}
    assert bool(re.search(AUDIO_ONLY_FILTER["path"]["value"], path)) is audio


@pytest.mark.asyncio
@pytest.mark.parametrize("name", LISTINGS)
async def test_scene_listings_leave_audio_out(monkeypatch, name):
    captured = {}

    async def fake_execute(self, query, variables=None, *args, **kwargs):
        captured.update(query=query, variables=variables)
        return {"findScenes": {"count": 0, "scenes": []}}

    monkeypatch.setattr(StashClientUnified, "_execute", fake_execute)
    await getattr(StashClientUnified("http://localhost:9999"), name)(**LISTINGS[name])

    assert captured["variables"]["scene_filter"]["NOT"] == AUDIO_ONLY_FILTER
    assert "scene_filter: $scene_filter" in captured["query"]


@pytest.mark.parametrize("scene_ids,filtered", [(None, True), (["7"], False)])
def test_fingerprint_cli_skips_audio_unless_named(monkeypatch, scene_ids, filtered):
    captured = {}

    def fake_gql(url, api_key, variables):
        captured.update(variables)
        return {"count": 0, "scenes": []}

    monkeypatch.setattr(stash_source, "_gql", fake_gql)
    stash_source.from_stash("http://localhost:9999", None, [], scene_ids=scene_ids)
    assert ("NOT" in (captured["sf"] or {})) is filtered
