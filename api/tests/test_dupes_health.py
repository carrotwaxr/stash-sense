"""Keeper health check with a fake command runner."""
import asyncio
import json

from duplicates import health

DUR = 600.0
PARAMS = {"points": 24, "version": health.HEALTH_VERSION}


def probe_out(video=DUR, audio=DUR, dur=DUR, prefix=""):
    streams = []
    if video is not None:
        streams.append({"codec_type": "video", "duration": str(video)})
    if audio is not None:
        streams.append({"codec_type": "audio", "duration": str(audio)})
    return prefix + json.dumps({"format": {"duration": str(dur)}, "streams": streams})


def make_run(probe=None, window=None, confirm=None, sequential=None, video=None):
    """Fake runner returning (exit code, text). Each ffmpeg kind is a (code, text) or a callable on its args.

    ``video`` answers the confirm decode without audio (-an); by default it fails like ``confirm``, so damage is in
    the picture unless a test says otherwise."""
    calls = []

    async def run(args):
        calls.append(list(args))
        if args[0] == "ffprobe":
            return probe or (0, probe_out())
        length = float(args[args.index("-t") + 1])
        seeks = "-ss" in args
        if "-an" in args:
            kind = video if video is not None else confirm
        else:
            kind = sequential if (not seeks and length > 100) else (window if length <= 1 else confirm)
        kind = kind or (0, "")
        return kind(args) if callable(kind) else kind

    run.calls = calls
    return run


def check(tmp_path, run, **kw):
    f = tmp_path / "v.mp4"
    f.write_bytes(b"x")
    return asyncio.run(health.check_health(str(f), run=run, **kw))


def test_ok(tmp_path):
    run = make_run()
    r = check(tmp_path, run)
    assert r == {"status": "ok", "reasons": [], "params": PARAMS}
    assert sum(c[0] == "ffmpeg" for c in run.calls) == 24


def test_failed_window_confirmed_once_warns(tmp_path):
    first = {"n": 0}

    def window(args):
        first["n"] += 1
        return (1, "decode error: corrupt") if first["n"] == 3 else (0, "")

    r = check(tmp_path, make_run(window=window, confirm=(1, "still broken")))
    assert r["status"] == "warn"
    assert "brief picture damage in 1/24" in r["reasons"][0]


def test_failed_window_not_confirmed_is_ok(tmp_path):
    first = {"n": 0}

    def window(args):
        first["n"] += 1
        return (1, "oops") if first["n"] == 3 else (0, "")

    assert check(tmp_path, make_run(window=window))["status"] == "ok"


def test_nonmonotonic_dts_warns(tmp_path):
    r = check(tmp_path, make_run(window=(0, "Application provided invalid, non monotonically increasing dts to muxer")))
    assert r["status"] == "warn"
    assert len(r["reasons"]) == 1 and "dts" in r["reasons"][0]


def test_benign_only_is_clean(tmp_path):
    r = check(tmp_path, make_run(window=(0, "[mp3] Header missing\n[h264] non-existing PPS 0 referenced\n")))
    assert r == {"status": "ok", "reasons": [], "params": PARAMS}


def test_every_window_failing_but_sequential_clean(tmp_path):
    r = check(tmp_path, make_run(window=(1, "bad"), confirm=(1, "bad"), sequential=(0, "")))
    assert r["status"] == "ok"
    assert any("seek artifacts only" in x for x in r["reasons"])


def test_every_window_failing_and_sequential_failing(tmp_path):
    r = check(tmp_path, make_run(window=(1, "bad"), confirm=(1, "bad"), sequential=(1, "bad")))
    assert r["status"] == "suspect"
    assert "24/24" in r["reasons"][0]


def test_no_audio_stream_is_suspect(tmp_path):
    r = check(tmp_path, make_run(probe=(0, probe_out(audio=None))))
    assert r["status"] == "suspect"
    assert "no audio stream" in r["reasons"]


def test_duration_gap_is_suspect(tmp_path):
    r = check(tmp_path, make_run(probe=(0, probe_out(video=600, audio=510))))
    assert r["status"] == "suspect"
    assert any("durations differ" in x for x in r["reasons"])


def test_small_duration_gap_warns(tmp_path):
    assert check(tmp_path, make_run(probe=(0, probe_out(video=600, audio=596))))["status"] == "warn"


def test_probe_failure_is_suspect(tmp_path):
    r = check(tmp_path, make_run(probe=(1, "moov atom not found")))
    assert r["status"] == "suspect"


def test_missing_file(tmp_path):
    r = asyncio.run(health.check_health(str(tmp_path / "nope.mp4"), run=make_run()))
    assert r["status"] == "missing"
    assert r["params"] == PARAMS


def test_windows_run_sequentially(tmp_path):
    active = {"n": 0, "max": 0}

    async def run(args):
        if args[0] == "ffprobe":
            return 0, probe_out()
        active["n"] += 1
        active["max"] = max(active["max"], active["n"])
        await asyncio.sleep(0)
        active["n"] -= 1
        return 0, ""

    check(tmp_path, run)
    assert active["max"] == 1


def _fail_at(*nths):
    seen = {"n": 0}

    def window(args):
        seen["n"] += 1
        return (0, "[aist#0:1/ac3] Error submitting packet to decoder: Invalid data") if seen["n"] in nths else (0, "")
    return window


def test_audio_glitch_in_a_window_warns(tmp_path):
    # one bad ac3 frame at 366 s of a 702 s avi; the picture decodes clean (scene 10181, 2026-12-04)
    run = make_run(window=_fail_at(13), confirm=(0, "[ac3] error decoding the audio block\n" * 3), video=(0, ""))
    r = check(tmp_path, run)
    assert r["status"] == "warn"
    assert "audio glitch in 1/24" in r["reasons"][0]
    assert any("-an" in c for c in run.calls)


def test_audio_damage_in_many_windows_is_suspect(tmp_path):
    run = make_run(window=_fail_at(2, 9, 17), confirm=(1, "audio broken"), video=(0, ""))
    r = check(tmp_path, run)
    assert r["status"] == "suspect"
    assert "3/24 sample windows fail" in r["reasons"][0]


def test_brief_picture_damage_warns(tmp_path):
    # a few bad wmv3 packets at 1205 s of a 1752 s file, played fine (scene 20602, 2026-12-04)
    run = make_run(window=_fail_at(5), confirm=(1, "[wmv3] corrupt"), video=(1, "[wmv3] corrupt"))
    r = check(tmp_path, run)
    assert r["status"] == "warn"
    assert "brief picture damage in 1/24" in r["reasons"][0]


def test_picture_damage_in_many_windows_is_suspect(tmp_path):
    run = make_run(window=_fail_at(2, 9, 17), confirm=(1, "[h264] corrupt"), video=(1, "[h264] corrupt"))
    assert check(tmp_path, run)["status"] == "suspect"


def test_damage_in_the_last_window_is_suspect(tmp_path):
    # a truncated file fails at the end
    run = make_run(window=_fail_at(24), confirm=(1, "[h264] corrupt"), video=(1, "[h264] corrupt"))
    assert check(tmp_path, run)["status"] == "suspect"


def test_low_delay_notice_is_benign(tmp_path):
    # xvid avi: every window prints it, exit 0 (scene 21545, 2026-12-04)
    out = "[mpeg4 @ 0x5] low_delay flag set incorrectly, clearing it\n[NULL @ 0x5] low_delay flag set incorrectly\n"
    r = check(tmp_path, make_run(window=(0, out), confirm=(0, out), sequential=(0, out)))
    assert r["status"] == "ok"


def test_cached_results_from_an_older_version_are_checked_again():
    assert not health.is_current(None)
    assert health.is_current({"status": "ok", "params": {"points": 24}})       # later versions only relax
    assert not health.is_current({"status": "suspect", "params": {"points": 24}})
    assert not health.is_current({"status": "warn", "params": {"points": 24}})
    assert health.is_current({"status": "suspect", "params": PARAMS})
