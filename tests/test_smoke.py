"""End-to-end CPU smoke test: data prep -> 4 training steps -> evaluation -> legacy vocab files.

Uses a tiny randomly initialised Whisper with the real tokenizer (tests/make_tiny_model.py),
so it needs no network and no GPU. Run with:  pytest -q -m slow
"""
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
SENTS = ["میں گھر جا رہا ہوں۔", "آپ کیسے ہیں؟", "کل meeting ہے", "یہ بہت اچھا ہے",
         "پانی کب تک بہتا ہے", "مجھے چائے چاہیے", "آج موسم اچھا ہے", "بچے سکول گئے ہیں"]


def run(*args):
    # CPU only: a test never takes the GPU from a running job
    subprocess.run([sys.executable, *map(str, args)], check=True, cwd=ROOT,
                   env={**os.environ, "CUDA_VISIBLE_DEVICES": ""})


@pytest.mark.slow
def test_pipeline_end_to_end(tmp_path):
    pytest.importorskip("whisper")
    own = tmp_path / "own"
    own.mkdir()
    rng = np.random.default_rng(0)
    lines = ["file\ttext\tsplit\tspeaker"]
    for i in range(24):
        t = np.arange(int(16000 * rng.uniform(1, 4))) / 16000
        sf.write(own / f"u{i}.wav", (0.1 * np.sin(2 * np.pi * (200 + 20 * i) * t)).astype("float32"), 16000)
        split = "test" if i >= 20 else "validation" if i >= 17 else "train"
        lines.append(f"u{i}.wav\t{SENTS[i % 8]}\t{split}\tspk{i % 3}")
    (own / "metadata.tsv").write_text("\n".join(lines) + "\n", encoding="utf-8")

    model, man, out = tmp_path / "tiny", tmp_path / "manifests", tmp_path / "run"
    run("tests/make_tiny_model.py", model)
    run("scripts/prepare_data.py", "--folder", f"own:CC-BY-4.0:{own}", "--out", man)
    train = [json.loads(x) for x in (man / "train.jsonl").read_text().splitlines()]
    test = {json.loads(x)["text"] for x in (man / "test_own.jsonl").read_text().splitlines()}
    # sentences of 4+ words must not be shared; short replies (جی ہاں) deliberately may be
    shared = {r["text"] for r in train} & test
    assert train and not [t for t in shared if len(t.split()) >= 4], "train/test sentence leak"
    assert len(train) >= 8, "everything was de-duplicated away"

    run("scripts/train.py", "--base", model, "--train", man / "train.jsonl", "--dev", man / "dev.jsonl",
        "--out", out, "--max-steps", 4, "--batch", 2, "--grad-accum", 1, "--warmup", 1,
        "--eval-steps", 2, "--workers", 0, "--upsample", "own=2")
    best = out / "best"
    assert (best / "model.safetensors").exists()
    gc = json.loads((best / "generation_config.json").read_text())
    assert gc.get("lang_to_id", {}).get("<|ur|>") == 50290

    run("scripts/evaluate.py", "--model", best, "--test", man / "test_own.jsonl",
        "--batch", 2, "--out", tmp_path / "results")
    assert "test_own" in (tmp_path / "results" / "results.md").read_text()

    run("scripts/write_legacy_vocab.py", best)
    added = json.loads((best / "added_tokens.json").read_text())
    assert added["<|ur|>"] == 50290 and len(json.loads((best / "vocab.json").read_text())) == 50257


def test_runaway_output_is_separated_from_ordinary_errors():
    from urdu_asr.metrics import score

    refs = ["یہ ایک جملہ ہے", "دوسرا جملہ بھی ہے"]
    loop = ["یہ ایک جملہ ہے " + "ہے " * 40, "دوسرا جملہ بھی ہے"]
    s = score(refs, loop, n_boot=0)
    assert s["wer"] > 400 and s["wer_clamped"] == 50.0 and s["ins"] == 500.0 and s["del"] == 0.0
    clean = score(refs, ["یہ ایک جملہ ہے", "دوسرا لفظ بھی ہے"], n_boot=0)
    assert clean["wer"] == clean["wer_clamped"] == 12.5 and clean["ins"] == 0.0 and clean["sub"] == 12.5


def test_corpus_factors_keep_total_audio_and_temper_the_mix():
    from urdu_asr.data import corpus_factors

    hours = {"big": 500.0, "mid": 100.0, "small": 10.0}
    assert all(abs(k - 1.0) < 1e-9 for k in corpus_factors(hours, 1.0).values())
    f = corpus_factors(hours, 0.5)
    assert f["big"] < 1 < f["mid"] < f["small"]
    assert abs(sum(hours[s] * f[s] for s in hours) - sum(hours.values())) < 1e-6
    share = {s: hours[s] * f[s] / 610 for s in hours}
    assert abs(share["big"] / share["small"] - (500 / 10) ** 0.5) < 1e-6


def test_label_filter_rules():
    import importlib.util
    from pathlib import Path

    spec = importlib.util.spec_from_file_location("filter_labels", Path(__file__).parents[1] / "scripts" / "filter_labels.py")
    fl = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fl)
    steps = [(0.25, 1.0), (0.35, 0.5), (0.45, 0.25)]
    assert [fl.weight_for(c, steps) for c in (0.0, 0.25, 0.3, 0.4, 0.46)] == [1.0, 1.0, 0.5, 0.25, 0.0]
    assert fl.disagreement("یہ ایک جملہ ہے", "یہ ایک جملہ ہے۔") == 0.0          # punctuation is not a disagreement
    assert fl.disagreement("کرتے ہیں", "کرتےہیں") == 0.0                        # nor is a word boundary
    assert fl.disagreement("یہ ایک جملہ ہے", "کچھ اور") > 0.45
    assert fl.RUNAWAY.search("ہم نے کہا ہم نے کہا ہم نے کہا ہم نے کہا")           # a phrase four times
    assert fl.RUNAWAY.search("بہت بہت بہت بہت بہت بہت")                          # one word six times
    assert not fl.RUNAWAY.search("جی جی جی ہاں ہاں ٹھیک ہے")                     # ordinary spoken repetition stays
