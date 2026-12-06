#!/usr/bin/env python3
"""Build the frozen Urdu ASR benchmark (urdu-v1) from the downloaded sources and verify it.

  python scripts/build_benchmark.py            # build data/benchmark/urdu-v1/ and check it against the index
  python scripts/build_benchmark.py --freeze   # (maintainers) write a new benchmark/urdu-v1.json

Every model - ours and everyone else's - is scored on exactly these utterances by
scripts/benchmark.py. What makes the benchmark trustworthy:

* **Fixed contents.** ``benchmark/urdu-v1.json`` (in git) records, per test set, the number of
  utterances, hours and a SHA-256 over the ids and reference texts. A rebuilt copy must match, so two
  machines cannot silently score different audio or different references.
* **References are never rewritten.** They are stored exactly as the corpus publishes them; all
  normalisation happens at scoring time (``urdu_asr/normalize.py``) and applies equally to every model.
* **Only two kinds of utterance are left out**, and the index counts them: clips outside 0.4-30 s
  (a 30 s model input cannot hold them; long audio is measured separately) and references that cannot
  be scored (empty after normalisation, or containing letters of another script).
* **Held-out speakers.** scripts/prepare_data.py --benchmark removes from training every benchmark
  clip, every speaker of the speaker-identified sets, every 4+-word sentence that occurs in a
  reference and, for UrduSpeech, every training clip sharing an 8-word run with a reference.
"""
from __future__ import annotations

import argparse
import collections
import csv
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from urdu_asr.data import _decodes, load_fleurs  # noqa: E402
from urdu_asr.normalize import FOREIGN_SCRIPT, normalize_for_eval  # noqa: E402

csv.field_size_limit(10**8)
NAME = "urdu-v1"
INDICVOICES_TEST_SPEAKERS = 60

# tier "core": clean enough to rank models on. tier "secondary": reported, with the stated caveat.
SETS = {
    "fleurs": dict(tier="core", style="read, encyclopaedic sentences", license="CC-BY-4.0",
                   source="google/fleurs ur_pk test",
                   caveat="299 utterances: differences under ~1.5 WER points are noise. No speaker ids."),
    "cv23": dict(tier="core", style="read, volunteers, phone and laptop microphones", license="CC0-1.0",
                 source="Common Voice 23.0 Urdu, official test split",
                 caveat="Test sets differ between Common Voice releases; compare only with CV 23 numbers."),
    "kathbath": dict(tier="core", style="read, Indian speakers unseen in training", license="CC0-1.0",
                     source="AI4Bharat Kathbath Urdu, test (unknown speakers)",
                     caveat="References often join words that are normally written apart; read CER no-space "
                            "next to WER."),
    "indicvoices": dict(tier="core", style="spontaneous and conversational, Indian speakers", license="CC-BY-4.0",
                        source=f"AI4Bharat IndicVoices Urdu validation, {INDICVOICES_TEST_SPEAKERS} speakers "
                               "removed from training",
                        caveat="IndicVoices publishes no test set and its validation speakers recur in training; "
                               "these speakers are held out here, so the set is specific to this benchmark."),
    "csalt": dict(tier="core", style="conversational, Pakistani speakers (internet calls)",
                  license="unknown - evaluation only", source="urdu-asr/csalt-voice (WER We Stand, COLING 2025)",
                  caveat="464 utterances, 10 speakers. The only set no evaluated model has matching training data for."),
    "urduspeech_std": dict(tier="core", style="Pakistani broadcast and YouTube speech, plain Urdu",
                           license="CC-BY-4.0", source="UrduSpeech benchmark via meetkai/urdu-asr-eval",
                           caveat="Shares programmes with the UrduSpeech training corpus, so it is in-domain for "
                                  "models trained on that corpus. References are hand-corrected Gemini output."),
    "urduspeech_cs": dict(tier="core", style="Pakistani speech, Urdu-English code-switched (English in Latin script)",
                          license="CC-BY-4.0", source="UrduSpeech benchmark via meetkai/urdu-asr-eval",
                          caveat="As urduspeech_std. A model that writes English words in Urdu script is scored "
                                 "wrong on them."),
    "svq": dict(tier="secondary", style="short read questions in real background noise", license="CC-BY-4.0",
                source="google/svq ur_pk via meetkai/urdu-asr-eval",
                caveat="Noisy references (9 % misspell ہے, questions repeat across speakers); a robustness "
                       "probe, not a ranking set."),
}


def jl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def collect(raw: Path) -> dict[str, list[dict]]:
    """Candidate utterances per set, references untouched."""
    out: dict[str, list[dict]] = {}
    out["fleurs"] = [dict(id=Path(u.audio).stem, audio=u.audio, text=u.text, duration=u.duration, speaker="")
                     for u in load_fleurs(str(raw)) if u.split == "test"]

    cv = raw / "cv23" / "ur"
    with open(cv / "clip_durations.tsv", encoding="utf-8") as f:
        dur = {r["clip"]: int(r["duration[ms]"]) / 1000 for r in csv.DictReader(f, delimiter="\t")}
    with open(cv / "test.tsv", encoding="utf-8") as f:
        out["cv23"] = [dict(id=Path(r["path"]).stem, audio=str((cv / "clips" / r["path"]).resolve()),
                            text=r["sentence"], duration=dur.get(r["path"], 0.0), speaker=r["client_id"])
                       for r in csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE)]

    out["kathbath"] = [dict(id=Path(r["audio"]).stem, audio=r["audio"], text=r["text"], duration=r["duration"],
                            speaker=r["speaker"])
                       for r in jl(raw / "kathbath" / "manifest.jsonl") if r["split"] == "test"]

    # IndicVoices: hold out the validation speakers that cost the least training audio per second
    # of test audio. Deterministic given the downloaded corpus; the index pins the result.
    iv = jl(raw / "indicvoices" / "manifest.jsonl")
    train_s, valid_s = collections.Counter(), collections.Counter()
    for r in iv:
        (train_s if r["split"] == "train" else valid_s)[r["speaker"]] += r["duration"]
    chosen = set(sorted(valid_s, key=lambda s: (train_s[s] / valid_s[s], s))[:INDICVOICES_TEST_SPEAKERS])
    out["indicvoices"] = [dict(id=Path(r["audio"]).stem, audio=r["audio"], text=r["text"], duration=r["duration"],
                               speaker=r["speaker"], scenario=r["extra"].get("scenario", ""))
                          for r in iv if r["split"] != "train" and r["speaker"] in chosen]

    for name in ("csalt", "urduspeech_std", "urduspeech_cs", "svq"):
        out[name] = [dict(id=f"{name}-{Path(r['audio']).stem}", audio=r["audio"], text=r["text"],
                          duration=r["duration"], speaker=r.get("speaker", ""))
                     for r in jl(raw / "eval" / name / "manifest.jsonl")]
    return out


def digest(rows: list[dict]) -> str:
    h = hashlib.sha256()
    for r in sorted(rows, key=lambda r: r["id"]):
        h.update(f"{r['id']}\t{r['text']}\n".encode("utf-8"))
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", default="data/raw")
    ap.add_argument("--out", default=f"data/benchmark/{NAME}")
    ap.add_argument("--index", default=f"benchmark/{NAME}.json")
    ap.add_argument("--freeze", action="store_true", help="write the index instead of checking against it")
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()

    from concurrent.futures import ProcessPoolExecutor

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    index = {"name": NAME, "protocol": "docs/BENCHMARK.md", "sets": {}}
    for name, rows in collect(Path(args.raw).resolve()).items():
        dropped = collections.Counter()
        kept = []
        for r in rows:
            r["text"] = r["text"].strip()
            if not 0.4 <= r["duration"] <= 30.0:
                dropped["outside 0.4-30 s"] += 1
            elif not normalize_for_eval(r["text"]):
                dropped["empty reference"] += 1
            elif FOREIGN_SCRIPT.search(r["text"]):
                dropped["reference contains another script"] += 1
            else:
                kept.append(r)
        with ProcessPoolExecutor(args.workers) as pool:
            ok = list(pool.map(_decodes, [r["audio"] for r in kept], chunksize=128))
        dropped["audio does not decode"] += ok.count(False)
        kept = sorted((r for r, good in zip(kept, ok) if good), key=lambda r: r["id"])
        assert len({r["id"] for r in kept}) == len(kept), f"{name}: duplicate ids"
        with open(out / f"{name}.jsonl", "w", encoding="utf-8") as f:
            for r in kept:
                f.write(json.dumps({**r, "source": name, "split": "test", "license": SETS[name]["license"]},
                                   ensure_ascii=False) + "\n")
        speakers = len({r["speaker"] for r in kept if r["speaker"]})
        index["sets"][name] = {**SETS[name], "utterances": len(kept),
                               "hours": round(sum(r["duration"] for r in kept) / 3600, 2),
                               "speakers": speakers or None,
                               "left_out": {k: v for k, v in dropped.items() if v}, "sha256": digest(kept)}
        print(f"{name:15s} {len(kept):5d} utterances  {index['sets'][name]['hours']:5.2f} h  "
              f"left out: {dict(index['sets'][name]['left_out'])}")

    path = Path(args.index)
    if args.freeze:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(index, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"index written: {path}")
        return
    frozen = json.loads(path.read_text(encoding="utf-8"))["sets"]
    bad = [n for n in SETS if frozen.get(n, {}).get("sha256") != index["sets"][n]["sha256"]]
    if bad:
        sys.exit(f"MISMATCH with {path} in: {bad}. This copy is not the {NAME} benchmark; do not report numbers from it.")
    print(f"OK: all {len(SETS)} sets match {path}")


if __name__ == "__main__":
    main()
