"""Commercial services as benchmark systems: nothing here touches the network."""
import json

import numpy as np
import pytest
import soundfile as sf

from urdu_asr import cloud


class Fake:
    """Stands in for a service: answers with the clip's length, fails on request."""

    def __init__(self, fail_on=None):
        self.calls, self.fail_on = [], fail_on

    def transcribe(self, audio, seconds):
        assert audio[:4] == b"fLaC"
        if self.fail_on is not None and round(seconds, 1) == self.fail_on:
            raise cloud.ServiceError("answered 400")
        self.calls.append(seconds)
        return f"clip {seconds:.1f}", {"seconds": seconds}


@pytest.fixture
def rows(tmp_path):
    out = []
    for i in range(6):
        p = tmp_path / f"{i}.wav"
        sf.write(p, np.zeros(1600 * (i + 1), dtype=np.float32), 16000)
        out.append({"id": f"u{i}", "audio": str(p), "duration": 0.1 * (i + 1), "license": "CC0-1.0"})
    return out


def test_run_keeps_order_and_never_asks_twice(rows, tmp_path):
    cache = tmp_path / "c" / "set.jsonl"
    first = Fake()
    assert cloud.run_cloud(first, rows[:4], cache, workers=3) == ["clip 0.1", "clip 0.2", "clip 0.3", "clip 0.4"]
    second = Fake()
    assert cloud.run_cloud(second, rows, cache, workers=3) == [f"clip {0.1 * (i + 1):.1f}" for i in range(6)]
    assert sorted(round(s, 1) for s in second.calls) == [0.5, 0.6]
    assert len(cache.read_text().splitlines()) == 6


def test_a_failure_stops_the_run_and_keeps_what_arrived(rows, tmp_path):
    cache = tmp_path / "set.jsonl"
    with pytest.raises(cloud.ServiceError):
        cloud.run_cloud(Fake(fail_on=0.3), rows, cache, workers=1)
    kept = [json.loads(l)["key"] for l in cache.read_text().splitlines()]
    assert kept == ["u0", "u1"], "clips queued behind a failure are not sent"
    assert cloud.run_cloud(Fake(), rows, cache, workers=2)[2] == "clip 0.3"


def test_only_rights_clear_audio_is_sendable(rows):
    cloud.check_sendable("kathbath", rows)
    for name in ("csalt", "urduspeech_std", "urduspeech_cs", "csalt_long"):
        with pytest.raises(SystemExit):
            cloud.check_sendable(name, rows)
    with pytest.raises(SystemExit):
        cloud.check_sendable("cv23", rows + [{**rows[0], "license": "unknown"}])


def test_estimate_follows_the_published_prices():
    # 600 clips of six seconds: one hour of audio plus half a second of rounding per clip
    assert cloud.estimate_usd("openai", "gpt-transcribe", 3600, 600) == pytest.approx((3600 + 300) / 60 * 0.0045)
    assert cloud.estimate_usd("openai", "unknown-model", 60, 1) is None


def test_env_file_does_not_override_the_environment(tmp_path, monkeypatch):
    f = tmp_path / ".env"
    f.write_text("# keys\nA_KEY='from file'\nB_KEY=also file\n")
    monkeypatch.setenv("A_KEY", "from env")
    monkeypatch.delenv("B_KEY", raising=False)
    cloud.load_env(f)
    import os
    assert os.environ["A_KEY"] == "from env" and os.environ["B_KEY"] == "also file"
