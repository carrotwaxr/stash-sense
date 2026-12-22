"""Leave audio-only scenes (podcasts, interviews) out of the video analyzers (#203).

Stash hosts an audio file as a scene once its extension is in ``videoExtensions``. Such a scene has no video codec;
Stash's own probe ignores embedded cover art, so this holds for an mp3 with artwork too.

The extension has to match as well: an .mp4 without a video stream is a broken video, and health must still report it.
"""

AUDIO_EXTENSIONS = (
    "aac", "ac3", "aif", "aiff", "alac", "ape", "flac", "m4a", "m4b", "mka", "mp3", "oga", "ogg", "opus", "wav", "wma",
)

AUDIO_ONLY_FILTER = {
    "video_codec": {"value": "", "modifier": "IS_NULL"},
    "path": {"value": rf"(?i)\.({'|'.join(AUDIO_EXTENSIONS)})$", "modifier": "MATCHES_REGEX"},
}


def without_audio_only(scene_filter: dict | None = None) -> dict:
    """``scene_filter`` (a Stash SceneFilterType) that also leaves out audio-only scenes, so counts and pages agree."""
    if scene_filter and "NOT" in scene_filter:
        raise ValueError("scene_filter already has a NOT clause")
    return {**(scene_filter or {}), "NOT": AUDIO_ONLY_FILTER}
