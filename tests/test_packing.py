"""Packed 30 s training windows: every utterance used once per epoch, targets in Whisper's format."""
import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from urdu_asr.packing import PackConfig, PackedSpeechDataset, make_groups

ROOT = Path(__file__).resolve().parents[1]


def _rows(tmp_path, n=40):
    rng = np.random.default_rng(0)
    rows = []
    for i in range(n):
        dur = float(rng.uniform(2, 9))
        p = tmp_path / f"u{i}.wav"
        sf.write(p, (0.05 * rng.standard_normal(int(16000 * dur))).astype("float32"), 16000)
        rows.append({"audio": str(p), "text": f"جملہ نمبر {i}", "duration": dur, "source": "a" if i % 2 else "b"})
    return rows


def test_groups_cover_every_utterance_once_per_epoch(tmp_path):
    rows = _rows(tmp_path)
    cfg = PackConfig(nospeech_share=0.0)
    groups = make_groups(rows, [10] * len(rows), cfg, epochs=3, seed=1)
    assert sorted(j for g in groups for j in g) == sorted(list(range(len(rows))) * 3)
    for g in groups:
        assert len({rows[j]["source"] for j in g}) == 1, "a window must not mix sources"
        assert sum(rows[j]["duration"] for j in g) <= 30.0
    assert any(len(g) > 1 for g in groups) and any(len(g) == 1 for g in groups)
    assert make_groups(rows, [10] * len(rows), cfg, epochs=1, seed=1) != make_groups(rows, [10] * len(rows), cfg, 1, 2)


def test_token_budget_limits_window(tmp_path):
    rows = _rows(tmp_path)
    groups = make_groups(rows, [200] * len(rows), PackConfig(p_single=0.0), epochs=1, seed=0)
    assert max(len(g) for g in groups) <= 2  # 3 x 202 tokens would exceed the 440-token budget


def test_targets_follow_whisper_format(tmp_path):
    pytest.importorskip("whisper")
    sys.path.insert(0, str(ROOT / "tests"))
    from make_tiny_model import build_tokenizer
    from transformers import WhisperFeatureExtractor, WhisperProcessor

    tok = build_tokenizer(tmp_path / "tok")
    proc = WhisperProcessor(feature_extractor=WhisperFeatureExtractor(feature_size=128), tokenizer=tok)
    rows = _rows(tmp_path)
    ids = lambda name: tok.convert_tokens_to_ids(name)  # noqa: E731

    cfg = PackConfig(p_single=0.0, p_timestamps=1.0, p_augment=0.0, nospeech_share=0.0)
    groups = make_groups(rows, [10] * len(rows), cfg, epochs=1, seed=0)
    ds = PackedSpeechDataset(rows, groups, proc, cfg, train=True)
    i = next(k for k, g in enumerate(groups) if len(g) >= 2)
    ex = ds[i]
    lab = ex["labels"]
    assert lab[:3] == [ids("<|startoftranscript|>"), ids("<|ur|>"), ids("<|transcribe|>")]
    assert lab[3] == ids("<|0.00|>") and lab[-1] == tok.eos_token_id
    stamps = [t for t in lab if t >= ids("<|0.00|>")]
    assert len(stamps) == 2 * len(groups[i]) and stamps == sorted(stamps), "one start and one end per utterance"
    first_end = (stamps[1] - ids("<|0.00|>")) * 0.02
    assert abs(first_end - rows[groups[i][0]]["duration"]) < 0.03
    assert np.asarray(ex["input_features"]).shape == (128, 3000)
    text = tok.decode([t for t in lab if t < ids("<|endoftext|>")])
    assert text.startswith(" جملہ نمبر"), "segments start with a space, as in Whisper's own data"

    cfg = PackConfig(p_single=0.0, p_timestamps=0.0, p_augment=1.0)
    ex = PackedSpeechDataset(rows, groups, proc, cfg, train=True)[i]
    assert ex["labels"][3] == ids("<|notimestamps|>") and not any(t > ids("<|notimestamps|>") for t in ex["labels"])
    ex = PackedSpeechDataset(rows, [[0]], proc, cfg, train=False)[0]
    assert ex["labels"][3] == ids("<|notimestamps|>")

    # single utterance with silence around it: the timestamps move with the speech
    cfg = PackConfig(p_timestamps=1.0, p_augment=0.0, p_edge_silence=1.0)
    lab = PackedSpeechDataset(rows, [[0]], proc, cfg, train=True)[0]["labels"]
    start, end = [(t - ids("<|0.00|>")) * 0.02 for t in lab if t >= ids("<|0.00|>")]
    assert abs((end - start) - rows[0]["duration"]) < 0.05 and end <= 30.0

    # an empty group is a no-speech window
    ex = PackedSpeechDataset(rows, [[]], proc, cfg, train=True)[0]
    assert ex["labels"] == [ids("<|startoftranscript|>"), ids("<|nospeech|>"), tok.eos_token_id]
    assert make_groups(rows, [10] * len(rows), PackConfig(nospeech_share=0.2), 1, 0).count([]) > 0


def test_segments_of_a_recording_stay_in_order(tmp_path):
    rows = _rows(tmp_path, n=60)
    for i, r in enumerate(rows):
        r.update(source="iv", rec=f"rec{i // 20}", seg=i % 20, duration=4.0)
    groups = make_groups(rows, [10] * len(rows), PackConfig(p_single=0.0, nospeech_share=0.0), epochs=2, seed=3)
    assert sorted(j for g in groups for j in g) == sorted(list(range(60)) * 2)
    for g in groups:
        recs = [rows[j]["rec"] for j in g]
        segs = [rows[j]["seg"] for j in g]
        same = all(r == recs[0] for r in recs)
        if same:
            assert segs == list(range(segs[0], segs[0] + len(segs))), "consecutive segments, in order"
    assert sum(len({rows[j]["rec"] for j in g}) == 1 for g in groups) > len(groups) * 0.6


def test_unreadable_audio_is_skipped_not_fatal(tmp_path):
    pytest.importorskip("whisper")
    sys.path.insert(0, str(ROOT / "tests"))
    from make_tiny_model import build_tokenizer
    from transformers import WhisperFeatureExtractor, WhisperProcessor

    proc = WhisperProcessor(feature_extractor=WhisperFeatureExtractor(feature_size=128),
                            tokenizer=build_tokenizer(tmp_path / "tok"))
    rows = _rows(tmp_path, n=6)
    (tmp_path / "broken.wav").write_bytes(b"not audio")
    rows[1]["audio"] = str(tmp_path / "broken.wav")
    rows[2]["audio"] = str(tmp_path / "missing.wav")
    cfg = PackConfig(p_timestamps=1.0, p_augment=0.0, p_edge_silence=0.0)
    ds = PackedSpeechDataset(rows, [[0, 1, 3], [2], [4]], proc, cfg, train=True)
    stamps = [t for t in ds[0]["labels"] if t >= proc.tokenizer.convert_tokens_to_ids("<|0.00|>")]
    assert len(stamps) == 4, "the broken utterance is left out, the other two stay"
    assert ds[1]["labels"], "a window with no readable audio is replaced by another window"
