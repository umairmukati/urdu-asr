#!/usr/bin/env python3
"""Build train/dev/test manifests from every available Urdu source.

Examples
  python scripts/prepare_data.py --fleurs --cv data/raw/cv23/ur \
      --manifest data/raw/kathbath/manifest.jsonl --manifest data/raw/indicvoices/manifest.jsonl \
      --manifest data/raw/urduspeech/manifest.jsonl --eval-manifest data/raw/eval/csalt/manifest.jsonl \
      --folder own:CC-BY-4.0:/path/to/my_recordings

Outputs (in --out):
  train.jsonl            all training audio, deduplicated against every eval set
  dev.jsonl              small validation set used during training, the same number of utterances per source
  test_<source>.jsonl    one held-out test set per source
  summary.json           hours per source / split / licence
"""
from __future__ import annotations

import argparse
import collections
import json
import random
import sys
import zlib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from urdu_asr.data import (dedupe_against_eval, exclude_benchmark, finalize, load_common_voice, load_fleurs,  # noqa: E402
                           load_folder, load_hf_dataset, load_manifest, read_manifest, verify_audio,
                           write_manifest)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="data/manifests")
    ap.add_argument("--work", default="data/raw", help="where downloaded audio is unpacked")
    ap.add_argument("--fleurs", action="store_true", help="download FLEURS ur_pk (CC-BY-4.0)")
    ap.add_argument("--cv", help="extracted Common Voice Urdu directory (contains clips/ and *.tsv)")
    ap.add_argument("--folder", action="append", default=[],
                    help="name:license:path for a folder with metadata.tsv (repeatable)")
    ap.add_argument("--hf", action="append", default=[],
                    help="repo:name:license[:audio_col[:text_col]] for a parquet HF dataset (train split)")
    ap.add_argument("--cv-other", action="store_true", help="also train on not-yet-validated Common Voice clips")
    ap.add_argument("--manifest", action="append", default=[],
                    help="manifest.jsonl written by scripts/fetch_corpora.py (repeatable)")
    ap.add_argument("--eval-manifest", action="append", default=[],
                    help="like --manifest, but every utterance is held out as a test set")
    ap.add_argument("--benchmark", default=None,
                    help="folder written by scripts/build_benchmark.py; its clips, speakers and sentences are "
                         "removed from training and no test manifests are written (the benchmark is the test)")
    ap.add_argument("--exclude-source", default="", help="comma list of sources to leave out of training")
    ap.add_argument("--dev-per-source", type=int, default=150)
    ap.add_argument("--max-test", type=int, default=0, help="cap per test set (random subset, fixed seed); 0 = all")
    ap.add_argument("--no-verify", action="store_true", help="skip decoding every audio file once")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--allow-license", default="",
                    help="comma list; if set, sources with other licences are refused for training")
    args = ap.parse_args()

    sources: dict[str, list] = {}
    if args.fleurs:
        sources["fleurs"] = list(finalize(load_fleurs(args.work)))
    if args.cv:
        for u in finalize(load_common_voice(args.cv, use_other=args.cv_other)):
            sources.setdefault(u.source, []).append(u)
    for spec in args.folder:
        name, lic, path = spec.split(":", 2)
        sources[name] = list(finalize(load_folder(path, name, lic)))
    for spec in args.hf:
        parts = spec.split(":")
        repo, name, lic = parts[:3]
        audio_col = parts[3] if len(parts) > 3 else "audio"
        text_col = parts[4] if len(parts) > 4 else "text"
        sources[name] = list(finalize(load_hf_dataset(repo, name, lic, audio_col, text_col,
                                                      cache_dir=f"{args.work}/hf")))
    for path in args.manifest:
        for u in finalize(load_manifest(path)):
            sources.setdefault(u.source, []).append(u)
    for path in args.eval_manifest:
        for u in finalize(load_manifest(path)):
            u.split = "test"
            sources.setdefault(u.source, []).append(u)
    if not sources:
        ap.error("no data sources given")
    if not args.no_verify:
        for name in sources:
            sources[name] = verify_audio(sources[name], workers=args.workers)

    bench_report = None
    if args.benchmark:
        bench = {p.stem: read_manifest(str(p)) for p in sorted(Path(args.benchmark).glob("*.jsonl"))}
        bench_report = exclude_benchmark(sources, bench)
        print("removed for the benchmark:", json.dumps(bench_report, ensure_ascii=False))
        for utts in sources.values():  # the benchmark is the only test set
            for u in utts:
                if u.split == "test":
                    u.split = "unused"

    # Corpora that publish no test set (IndicVoices). Their validation data is divided by speaker:
    # speakers that never occur in the training split become the test set (so it measures unseen
    # voices), the others the dev set. Without enough unseen speakers, recordings are divided instead.
    for name, utts in sources.items():
        val = [u for u in utts if u.split == "validation"]
        if not val or args.benchmark or any(u.split == "test" for u in utts):
            continue
        train_speakers = {u.speaker for u in utts if u.split == "train"}
        unseen = [u for u in val if u.speaker not in train_speakers]
        if train_speakers and len(unseen) >= 200 and len(val) - len(unseen) >= 200:
            for u in unseen:
                u.split = "test"
            print(f"{name}: test = {len(unseen)} validation utterances from speakers absent from training; "
                  f"dev = the other {len(val) - len(unseen)}")
        else:
            for u in val:
                if zlib.crc32((u.rec or u.speaker or u.audio).encode()) % 2:
                    u.split = "test"

    allowed = {x.strip() for x in args.allow_license.split(",") if x.strip()}
    excluded = {x.strip() for x in args.exclude_source.split(",") if x.strip()}
    rng = random.Random(0)
    train, dev, tests = [], [], {}
    for name, utts in sources.items():
        test = [u for u in utts if u.split == "test"]
        if args.max_test and len(test) > args.max_test:
            rng.shuffle(test)
            test = test[: args.max_test]
        tests[name] = test
        d = [u for u in utts if u.split == "validation"]
        rng.shuffle(d)
        dev += d[: args.dev_per_source]
        tr = [u for u in utts if u.split == "train"]
        if name in excluded:
            print(f"!! {name}: left out of training (--exclude-source)")
            continue
        refused = sorted({u.license for u in tr} - set(allowed)) if allowed else []
        if refused:
            print(f"!! skipping {name} for training: licence {', '.join(refused)} not in {sorted(allowed)}")
            continue
        train += tr

    eval_sets = list(tests.values()) + [dev]
    before = len(train)
    train = dedupe_against_eval(train, eval_sets)
    print(f"dedup: removed {before - len(train)} training utterances that share a sentence with eval sets")
    held_speakers = {u.speaker for s in tests.values() for u in s if u.speaker and not u.speaker.startswith("fleurs")}
    shared = collections.Counter(u.source for u in train if u.speaker in held_speakers)
    if shared:
        print(f"note: training utterances from speakers that also appear in a test set, per source: {dict(shared)}")

    out = Path(args.out)
    write_manifest(train, out / "train.jsonl")
    write_manifest(dev, out / "dev.jsonl")
    for name, utts in tests.items():
        if utts:
            write_manifest(utts, out / f"test_{name}.jsonl")

    summary = collections.defaultdict(lambda: collections.defaultdict(float))
    for name, utts in sources.items():
        for u in utts:
            summary[f"{name} ({u.license})"][u.split] += u.duration / 3600
    summary["TRAIN (after dedup)"]["hours"] = sum(u.duration for u in train) / 3600
    for src, hours in collections.Counter({u.source: 0.0 for u in train}).items():
        summary["TRAIN (after dedup)"][src] = sum(u.duration for u in train if u.source == src) / 3600
    summary = {k: {s: round(h, 2) for s, h in v.items()} for k, v in summary.items()}
    (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
