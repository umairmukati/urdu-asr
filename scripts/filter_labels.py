#!/usr/bin/env python3
"""Down-weight training clips whose label disagrees with what a trained model hears.

  python scripts/filter_labels.py --model runs/turbo-ur-v1/best --manifest data/manifests/train.jsonl \\
      --rule urduspeech=0.25:1,0.35:0.5,0.45:0.25 --rule cv_other=0.10:1 \\
      --out data/manifests/train_v2.jsonl

Some of the training text was never checked by a person: UrduSpeech transcripts were written by a
language model, and the Common Voice ``other`` clips have not been validated by a second volunteer.
A label that does not match its audio teaches the recogniser to write words that were not said,
which is one source of invented and run-on text.

For every clip of the named sources the model's transcript is compared with the label (character
error rate, spaces ignored, after the evaluation normaliser). A rule ``source=0.25:1,0.35:0.5``
reads: up to 25 % disagreement the clip is kept; up to 35 % it gets weight 0.5; beyond the last
threshold it is dropped. ``train.py`` keeps a clip with probability equal to its weight. The
default thresholds are those of arXiv 2610.28673; labels are only filtered, never replaced by the
model's output (replacing them was worse than plain fine-tuning in arXiv 2606.11429).

In every source, clips are also dropped when the label is empty after cleaning or is a runaway
repetition (a phrase of two or more words four times in a row, or one word six times in a row).

Transcripts are cached next to the output (``<out>.hyps.jsonl``), so an interrupted run resumes.
"""
from __future__ import annotations

import argparse
import collections
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from urdu_asr.data import read_manifest  # noqa: E402
from urdu_asr.normalize import normalize_for_eval  # noqa: E402

RUNAWAY = re.compile(r"(?:^| )(\S+(?: \S+){1,5})(?: \1){3,}(?: |$)|(?:^| )(\S+)(?: \2){5,}(?: |$)")


def disagreement(label: str, hyp: str) -> float:
    from rapidfuzz.distance import Levenshtein

    a, b = (normalize_for_eval(t).replace(" ", "") for t in (label, hyp))
    return Levenshtein.distance(a, b) / max(len(a), 1)


def weight_for(cer: float, steps: list[tuple[float, float]]) -> float:
    return next((w for limit, w in steps if cer <= limit), 0.0)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--rule", action="append", default=[], help="source=limit:weight,limit:weight,...")
    ap.add_argument("--batch", type=int, default=24)
    ap.add_argument("--limit", type=int, default=None, help="for testing: first N clips of each filtered source")
    args = ap.parse_args()

    rules = {}
    for spec in args.rule:
        src, steps = spec.split("=")
        rules[src] = sorted((float(a), float(b)) for a, b in (s.split(":") for s in steps.split(",")))
    rows = read_manifest(args.manifest)
    cache_path = Path(args.out + ".hyps.jsonl")
    hyps = {}
    if cache_path.exists():
        with open(cache_path, encoding="utf-8") as f:
            hyps = {r["audio"]: r["hyp"] for r in map(json.loads, f)}
    todo = collections.defaultdict(list)
    for r in rows:
        if r.get("source") in rules and r["audio"] not in hyps and r["duration"] <= 30.0:
            todo[r["source"]].append(r)
    todo = [r for src in todo for r in (todo[src][: args.limit] if args.limit else todo[src])]
    if todo:
        from urdu_asr.decode import load_whisper, transcribe_whisper

        model, processor = load_whisper(args.model)
        todo.sort(key=lambda r: r["duration"])
        with open(cache_path, "a", encoding="utf-8") as f:
            for start in range(0, len(todo), 2000):  # chunks, so progress is saved
                chunk = todo[start:start + 2000]
                for r, h in zip(chunk, transcribe_whisper(model, processor, chunk, batch=args.batch,
                                                          language=None, fallback=True)):
                    hyps[r["audio"]] = h
                    f.write(json.dumps({"audio": r["audio"], "hyp": h}, ensure_ascii=False) + "\n")
                f.flush()
                print(f"transcribed {min(start + 2000, len(todo))}/{len(todo)}", flush=True)

    stats = collections.defaultdict(collections.Counter)
    hours = collections.defaultdict(lambda: [0.0, 0.0])
    with open(args.out, "w", encoding="utf-8") as f:
        for r in rows:
            src, h = r.get("source", ""), r["duration"] / 3600
            hours[src][0] += h
            norm = normalize_for_eval(r["text"])
            if not norm:
                stats[src]["dropped: empty label"] += 1
                continue
            if RUNAWAY.search(norm):
                stats[src]["dropped: runaway repetition in label"] += 1
                continue
            if src in rules and r["audio"] in hyps:
                w = weight_for(disagreement(r["text"], hyps[r["audio"]]), rules[src])
                stats[src][f"weight {w:g}"] += 1
                if w == 0.0:
                    continue
                if w < 1.0:
                    r = {**r, "weight": w}
                h *= w
            else:
                stats[src]["kept (not checked)"] += 1
            hours[src][1] += h
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    for src in sorted(stats):
        print(f"{src:12s} {hours[src][0]:7.1f} h -> {hours[src][1]:7.1f} h effective   {dict(stats[src])}")
    print(f"written: {args.out}")


if __name__ == "__main__":
    main()
