"""The benchmark must stay out of the training data, and the frozen copy must be the frozen copy."""
import hashlib
import json
from pathlib import Path

import pytest

from urdu_asr.data import Utt, exclude_benchmark, read_manifest
from urdu_asr.normalize import normalize_for_eval

ROOT = Path(__file__).resolve().parents[1]
BENCH = ROOT / "data" / "benchmark" / "urdu-v1"
INDEX = ROOT / "benchmark" / "urdu-v1.json"
TRAIN = ROOT / "data" / "manifests" / "train.jsonl"


def _utt(audio, text, source, split="train", speaker=""):
    return Utt(audio=audio, text=text, source=source, split=split, license="x", speaker=speaker)


def test_exclude_benchmark_rules():
    long_ref = "ایک دو تین چار پانچ چھ سات آٹھ نو دس"
    bench = {"cv23": [dict(audio="/b/1.mp3", text="یہ ایک لمبا جملہ ہے", speaker="spk-held-out-0001-extra")],
             "urduspeech_std": [dict(audio="/b/2.flac", text=long_ref, speaker="SPEAKER_01")],
             "csalt": [dict(audio="/b/3.flac", text="جی ہاں", speaker="")]}
    sources = {
        "cv": [_utt("/b/1.mp3", "یہ ایک لمبا جملہ ہے", "cv", "test"),                    # the benchmark clip itself
               _utt("/t/1.mp3", "کچھ اور بات ہے یہاں", "cv", speaker="spk-held-out-000"),  # its speaker (16-char id)
               _utt("/t/2.mp3", "یہ ایک لمبا جملہ ہے۔", "cv", speaker="other"),            # its sentence
               _utt("/t/3.mp3", "جی ہاں", "cv", speaker="other"),                          # short reply: stays
               _utt("/t/4.mp3", "بالکل نئی بات ہے یہ", "cv", speaker="other")],
        "urduspeech": [_utt("/t/5.opus", "پہلے " + long_ref + " بعد میں", "urduspeech", speaker="SPEAKER_01"),
                       _utt("/t/6.opus", "ایک دو تین چار الگ بات", "urduspeech", speaker="SPEAKER_01")],
    }
    report = exclude_benchmark(sources, bench)
    assert [u.audio for u in sources["cv"]] == ["/t/3.mp3", "/t/4.mp3"]
    assert [u.audio for u in sources["urduspeech"]] == ["/t/6.opus"], "speaker labels of UrduSpeech are not global"
    assert report["cv"] == {"benchmark clip": 1, "benchmark speaker": 1, "benchmark sentence": 1}
    assert report["urduspeech"] == {"shared 8-word run": 1}


@pytest.mark.skipif(not BENCH.exists(), reason="benchmark not built on this machine")
def test_local_benchmark_matches_frozen_index():
    index = json.loads(INDEX.read_text(encoding="utf-8"))["sets"]
    for name, meta in index.items():
        rows = read_manifest(str(BENCH / f"{name}.jsonl"))
        h = hashlib.sha256()
        for r in sorted(rows, key=lambda r: r["id"]):
            h.update(f"{r['id']}\t{r['text']}\n".encode("utf-8"))
        assert h.hexdigest() == meta["sha256"], name
        assert len(rows) == meta["utterances"]


@pytest.mark.skipif(not (BENCH.exists() and TRAIN.exists()), reason="needs the built benchmark and training manifests")
def test_training_data_contains_nothing_from_the_benchmark():
    bench = {p.stem: read_manifest(str(p)) for p in BENCH.glob("*.jsonl")}
    audio = {r["audio"] for rows in bench.values() for r in rows}
    speakers = {r["speaker"] for n in ("cv23", "kathbath", "indicvoices") for r in bench[n] if r["speaker"]}
    speakers |= {s[:16] for s in speakers}
    sentences = {t for rows in bench.values() for r in rows if len((t := normalize_for_eval(r["text"])).split()) >= 4}
    for path in (TRAIN, TRAIN.with_name("dev.jsonl")):
        rows = read_manifest(str(path))
        assert not [r for r in rows if r["audio"] in audio], f"{path.name}: benchmark clips"
        if path == TRAIN:
            assert not [r for r in rows if r["speaker"] in speakers], "benchmark speakers in training"
            assert not [r for r in rows if normalize_for_eval(r["text"]) in sentences], "benchmark sentences in training"
