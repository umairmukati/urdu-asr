#!/usr/bin/env python3
"""Run a model on the frozen Urdu benchmark (urdu-v1) under the one fixed protocol, and rebuild the table.

  python scripts/benchmark.py run --model openai/whisper-large-v3                 # any HF Whisper checkpoint
  python scripts/benchmark.py run --model runs/turbo-ur/best --name ours-turbo
  python scripts/benchmark.py run --model facebook/seamless-m4t-v2-large
  python scripts/benchmark.py run --model export/urdu-turbo-Q8_0.gguf            # exported file, in Handy's engine
  python scripts/benchmark.py run --kind openai                                   # OpenAI's paid service: prints
  python scripts/benchmark.py run --kind openai --send-audio                      #   the cost first, sends on request
  python scripts/benchmark.py table                                               # re-score every stored run
  python scripts/benchmark.py compare ours-turbo openai__whisper-large-v3        # paired significance test

Protocol (docs/BENCHMARK.md has the reasoning):
* the utterances and references of benchmark/urdu-v1.json, verified by checksum before every run;
* language given to the model (Urdu), transcription task, clips of at most 30 s;
* Whisper checkpoints: greedy decoding with Whisper's temperature fallback (``--decoding greedy`` turns
  the fallback off and is stored as a separate system); SeamlessM4T: beam 5; GGUF files: Handy's engine
  with its defaults; OpenAI's service (``--kind openai``, urdu_asr/cloud.py): told the language and nothing
  else, its other settings at the defaults, rights-clear sets only;
* hypotheses are stored (results/benchmark/<system>/<set>.jsonl) and every score is recomputed from
  them by ``table``, so a change to the normaliser re-scores all systems together, never one of them.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from urdu_asr.metrics import per_utterance_errors, score  # noqa: E402

BENCH = "urdu-v1"


def load_benchmark(folder: Path, index_path: Path, sets: list[str] | None) -> dict[str, list[dict]]:
    index = json.loads(index_path.read_text(encoding="utf-8"))["sets"]
    out = {}
    for name, meta in index.items():
        if sets and name not in sets:
            continue
        path = folder / f"{name}.jsonl"
        if not path.exists():
            sys.exit(f"{path} is missing: run scripts/build_benchmark.py first")
        with open(path, encoding="utf-8") as f:
            rows = [json.loads(line) for line in f if line.strip()]
        h = hashlib.sha256()
        for r in sorted(rows, key=lambda r: r["id"]):
            h.update(f"{r['id']}\t{r['text']}\n".encode("utf-8"))
        if h.hexdigest() != meta["sha256"]:
            sys.exit(f"{name}: local copy does not match {index_path}; rebuild with scripts/build_benchmark.py")
        out[name] = rows
    return out


def slug(text: str) -> str:
    return text.strip("/").replace("/", "__").replace(" ", "_")


def cmd_run_cloud(args) -> None:
    """A commercial service as a system. Without --send-audio nothing is sent: the cost is printed."""
    from urdu_asr import cloud

    kind, model_id = args.kind, args.model or cloud.DEFAULT_MODEL[args.kind]
    names = args.sets.split(",") if args.sets else [n for n in cloud.SENDABLE if not n.endswith("_long")]
    bench = load_benchmark(Path(args.benchmark), Path(args.index), names)
    bench = {n: (rows[: args.limit] if args.limit else rows) for n, rows in bench.items()}
    long_rows = []
    if args.long:
        with open(args.long, encoding="utf-8") as f:
            long_rows = [json.loads(line) for line in f if line.strip()]
        long_rows = long_rows[: args.limit] if args.limit else long_rows
    long_name = Path(args.long).stem if args.long else ""
    for n, rows in [*bench.items(), *([(long_name, long_rows)] if long_rows else [])]:
        cloud.check_sendable(n, rows)
    name = args.name or slug(f"{kind}__{model_id}")
    out = Path(args.out) / name
    seconds = sum(r["duration"] for rows in bench.values() for r in rows) + sum(r["duration"] for r in long_rows)
    clips = sum(len(rows) for rows in bench.values()) + len(long_rows)
    usd = cloud.estimate_usd(kind, model_id, seconds, clips)
    print(f"{name}: {clips} clips, {seconds / 3600:.2f} h of audio "
          f"({', '.join([*bench, *([long_name] if long_rows else [])])}); "
          + (f"about ${usd:.2f} at the published price" if usd is not None else "no published price on file"))
    if not args.send_audio:
        print("nothing sent: add --send-audio to run it (answers already received are not paid for again)")
        return
    cloud.load_env()
    system = cloud.SYSTEMS[kind](model_id)
    took = {}
    for set_name, rows in bench.items():
        t0 = time.time()
        hyps = cloud.run_cloud(system, rows, out / "cache" / f"{set_name}.jsonl", args.workers)
        took[set_name] = round(time.time() - t0, 1)
        with open(out / f"{set_name}.jsonl", "w", encoding="utf-8") as f:
            for r, h in zip(rows, hyps):
                f.write(json.dumps({"id": r["id"], "ref": r["text"], "hyp": h}, ensure_ascii=False) + "\n")
        s = score([r["text"] for r in rows], hyps, n_boot=0)
        print(f"{name}  {set_name:15s} WER {s['wer']:6.2f}  lenient {s['wer_lenient']:6.2f}  "
              f"CER {s['cer']:5.2f}  ({took[set_name]} s)", flush=True)
    if long_rows:
        folder = Path(args.out).parent / "longform" / name
        hyps = cloud.run_cloud(system, long_rows, folder / f"cache_{long_name}.jsonl", args.workers, key="audio")
        if not args.limit:
            with open(folder / f"pred_api__{name}__{long_name}__ur.jsonl", "w", encoding="utf-8") as f:
                for r, h in zip(long_rows, hyps):
                    f.write(json.dumps({"audio": r["audio"], "ref": r["text"], "hyp": h}, ensure_ascii=False) + "\n")
        s = score([r["text"] for r in long_rows], hyps, n_boot=0)
        print(f"{name}  {long_name:15s} WER {s['wer']:6.2f}", flush=True)
    meta_path = out / "system.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    hourly = cloud.estimate_usd(kind, model_id, 3600.0, 3600 // 6)   # an hour of six-second clips
    meta.update({"model": f"{system.label}: {model_id}", "kind": kind, "decoding": system.decoding,
                 "benchmark": BENCH, "partial": bool(args.limit), "usd_per_audio_hour": hourly,
                 "seconds": {**meta.get("seconds", {}), **took}})
    meta_path.write_text(json.dumps(meta, indent=2) + "\n")
    cmd_table(args)


def cmd_run(args) -> None:
    if args.kind == "openai":
        return cmd_run_cloud(args)
    if not args.model:
        sys.exit("--model is required for a local system")
    bench = load_benchmark(Path(args.benchmark), Path(args.index), args.sets.split(",") if args.sets else None)
    model_id = args.model
    kind = args.kind or ("gguf" if model_id.endswith((".gguf", ".bin")) else
                         "seamless" if "seamless" in model_id.lower() else "whisper")
    if kind == "whisper":
        from urdu_asr.decode import load_whisper, transcribe_whisper

        model, processor = load_whisper(model_id)
        fallback = args.decoding == "fallback"
        decoding = "greedy + temperature fallback" if fallback else "greedy"

        language = None if args.language == "auto" else args.language
        if language is None:
            decoding += ", language auto-detected"

        def run(rows):
            return transcribe_whisper(model, processor, rows, args.batch, language=language, fallback=fallback)
    elif kind == "seamless":
        from urdu_asr.decode import load_seamless, transcribe_seamless

        model, processor = load_seamless(model_id)
        decoding = "beam 5"

        def run(rows):
            return transcribe_seamless(model, processor, rows, args.batch)
    else:
        from evaluate_ggml import DEFAULT_CLI, transcribe_handy

        decoding = "transcribe.cpp defaults (greedy + fallback, timestamps on)"

        def run(rows):
            return transcribe_handy(str(DEFAULT_CLI["transcribe.cpp"]), model_id, rows, "ur", args.threads, False)

    name = args.name or slug(Path(model_id).name if kind == "gguf" else model_id) + \
        ("" if kind != "whisper" or args.decoding == "fallback" else "__greedy") + \
        ("__autolang" if kind == "whisper" and args.language == "auto" else "")
    out = Path(args.out) / name
    out.mkdir(parents=True, exist_ok=True)
    seconds = {}
    for set_name, rows in bench.items():
        if args.limit:
            rows = rows[: args.limit]
        t0 = time.time()
        hyps = run(rows)
        seconds[set_name] = round(time.time() - t0, 1)
        with open(out / f"{set_name}.jsonl", "w", encoding="utf-8") as f:
            for r, h in zip(rows, hyps):
                f.write(json.dumps({"id": r["id"], "ref": r["text"], "hyp": h}, ensure_ascii=False) + "\n")
        s = score([r["text"] for r in rows], hyps, n_boot=0)
        print(f"{name}  {set_name:15s} WER {s['wer']:6.2f}  lenient {s['wer_lenient']:6.2f}  "
              f"CER {s['cer']:5.2f}  ({seconds[set_name]} s)", flush=True)
    meta_path = out / "system.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    meta.update({"model": model_id, "kind": kind, "decoding": decoding, "benchmark": BENCH,
                 "partial": bool(args.limit), "seconds": {**meta.get("seconds", {}), **seconds}})
    meta_path.write_text(json.dumps(meta, indent=2) + "\n")
    cmd_table(args)


def read_run(folder: Path) -> dict[str, list[dict]]:
    out = {}
    for p in sorted(folder.glob("*.jsonl")):
        with open(p, encoding="utf-8") as f:
            out[p.stem] = [json.loads(line) for line in f if line.strip()]
    return out


LONG_SETS = ("fleurs_long", "csalt_long")
# Core sets whose audio was recorded for the corpus and released by its makers under CC0 or CC-BY.
# The other three are not: CSaLT has no licence, and the UrduSpeech sets are television and YouTube
# audio whose CC-BY label comes from the dataset's authors, not from the broadcasters. A model
# trained without UrduSpeech is tested on these four only.
RIGHTS_CLEAR = ("fleurs", "cv23", "kathbath", "indicvoices")


def side_results(args, names: list[str]) -> tuple[dict, dict, dict]:
    """Long-recording WER and CPU speed of the GGUF file that belongs to each system.

    Both are measured on the exported file in Handy's engine (scripts/evaluate_ggml.py,
    scripts/speed_test.py), not by this script. A system is linked to its file by name, or through
    benchmark/<benchmark>-files.json for systems benchmarked from PyTorch weights.
    """
    root = Path(args.out).parent
    files_path = Path(args.index).with_name(f"{BENCH}-files.json")
    files = json.loads(files_path.read_text()) if files_path.exists() else {}
    speeds: dict[str, dict] = {}
    speed_path = root / "speed_cpu.jsonl"
    if speed_path.exists():
        for line in speed_path.read_text().splitlines():
            if line.strip():
                d = json.loads(line)
                kind = "long" if "longform" in d["manifest"] else "short"
                speeds.setdefault(d["model"].removesuffix(".gguf"), {})[kind] = d["times_real_time"]
    stem_of, long_wer = {}, {}
    for n in names:
        stem = files.get(n) or n.removesuffix(".gguf")
        for cand in (stem, stem + "-Q8_0"):
            if (root / "longform" / cand).is_dir() or cand in speeds:
                stem_of[n] = cand
                break
        folder = root / "longform" / stem_of.get(n, "-")
        for set_name in LONG_SETS:
            for pred in sorted(folder.glob(f"pred_*__*__{set_name}__ur.jsonl")):   # Handy's engine, or a service
                rows = [json.loads(l) for l in open(pred, encoding="utf-8") if l.strip()]
                long_wer.setdefault(n, {})[set_name] = score([r["ref"] for r in rows], [r["hyp"] for r in rows], n_boot=0)["wer"]
    return stem_of, long_wer, speeds


def cmd_table(args) -> None:
    index = json.loads(Path(args.index).read_text(encoding="utf-8"))["sets"]
    core = [n for n, m in index.items() if m["tier"] == "core"]
    order = list(index)
    systems = {}
    for folder in sorted(Path(args.out).iterdir()):
        if not (folder / "system.json").exists():
            continue
        meta = json.loads((folder / "system.json").read_text())
        if meta.get("partial"):
            continue
        scores = {}
        for set_name, rows in read_run(folder).items():
            if set_name in index and len(rows) == index[set_name]["utterances"]:
                scores[set_name] = score([r["ref"] for r in rows], [r["hyp"] for r in rows])
        systems[folder.name] = {"meta": meta, "scores": scores}

    def mean(sc: dict, key: str, sets: list[str] | tuple[str, ...] = tuple(core)) -> float | None:
        vals = [sc[n][key] for n in sets if n in sc]
        return round(sum(vals) / len(vals), 2) if len(vals) == len(sets) else None

    for s in systems.values():
        for sc in s["scores"].values():
            sc["runaway"] = round(sc["wer"] - sc["wer_clamped"], 2)
        s["mean"] = {k: mean(s["scores"], k) for k in ("wer", "wer_lenient", "cer", "cer_nospace", "runaway", "ins")}
        s["mean_clear"] = mean(s["scores"], "wer", RIGHTS_CLEAR)
    # Systems run on every core set first, by their mean; then those run on the rights-clear sets only.
    ranked = sorted(systems, key=lambda n: (systems[n]["mean"]["wer"] is None, systems[n]["mean"]["wer"] or 0,
                                            systems[n]["mean_clear"] is None, systems[n]["mean_clear"] or 0, n))

    def table(key: str, title: str, note: str) -> list[str]:
        lines = [f"### {title}", "", note, "",
                 "| system | mean of core sets | " + " | ".join(order) + " |", "|---|---|" + "---|" * len(order)]
        for n in ranked:
            s = systems[n]
            cells = []
            for set_name in order:
                sc = s["scores"].get(set_name)
                if sc is None:
                    cells.append("–")
                elif key == "wer":
                    cells.append(f"{sc['wer']:.1f} <sub>{sc['wer_ci'][0]:.1f}–{sc['wer_ci'][1]:.1f}</sub>")
                else:
                    cells.append(f"{sc[key]:.1f}")
            m = s["mean"][key]
            lines.append(f"| {n} | {'**%.1f**' % m if m is not None else '–'} | " + " | ".join(cells) + " |")
        return lines + [""]

    md = [f"# Urdu ASR benchmark `{BENCH}`", "",
          "Generated by `python scripts/benchmark.py table`; do not edit. Protocol: `docs/BENCHMARK.md`.", "",
          "| set | tier | utterances | hours | speech | caveat |", "|---|---|---|---|---|---|"]
    md += [f"| {n} | {m['tier']} | {m['utterances']} | {m['hours']} | {m['style']} | {m['caveat']} |"
           for n, m in index.items()]
    md += [""]
    stem_of, long_wer, speeds = side_results(args, ranked)
    md += ["### Summary: short clips, long recordings, CPU speed", "",
           "Mean WER % of the core sets (from the tables below), the same mean over the four core sets with a "
           f"clear licence ({', '.join(RIGHTS_CLEAR)}; a model trained without UrduSpeech is tested on these "
           "only), WER % on recordings of several minutes "
           "transcribed by Handy's engine (`data/longform`), and seconds of audio transcribed per second on this "
           "project's desktop CPU with 8 threads (100 clips; 10 long recordings). Long-recording WER and speed "
           "belong to the GGUF file named in the last column; a dash means not measured. Rows marked 'speed only' "
           "have no benchmark run of their own: NVIDIA's English Parakeet models (`parakeet-unified-en-0.6b` is "
           "the speed target for the fast Urdu model) and other quantisations of our files. Commercial services "
           "have a price in place of a speed (published price on the day of the run, for clips of six seconds); "
           "their long-recording WER is the service's own answer to the whole recording.", "",
           "| system | mean of core sets | mean of rights-clear core sets | fleurs_long | csalt_long | speed, clips "
           "| speed, long | price, $ per hour of audio | file |", "|---|---|---|---|---|---|---|---|---|"]

    def cell(v, fmt="%.1f"):
        if v is None:
            return "–"
        return "%.1f" % v if fmt == "%.0f" and v < 20 else fmt % v

    for n in ranked:
        stem = stem_of.get(n)
        lw, sp = long_wer.get(n, {}), speeds.get(stem, {})
        m = systems[n]["mean"]["wer"]
        usd = systems[n]["meta"].get("usd_per_audio_hour")
        if m is None and not lw and not sp and systems[n]["mean_clear"] is None:
            continue
        md.append(f"| {n} | {'**%.1f**' % m if m is not None else '–'} | {cell(systems[n]['mean_clear'])} | "
                  f"{cell(lw.get('fleurs_long'))} | "
                  f"{cell(lw.get('csalt_long'))} | {cell(sp.get('short'), '%.0f')} | {cell(sp.get('long'), '%.0f')} | "
                  f"{cell(usd, '%.2f')} | {'`' + stem + '.gguf`' if stem and usd is None else '–'} |")
    for stem in sorted(set(speeds) - set(stem_of.values())):
        sp = speeds[stem]
        md.append(f"| {stem} (speed only) | – | – | – | – | {cell(sp.get('short'), '%.0f')} | "
                  f"{cell(sp.get('long'), '%.0f')} | – | `{stem}.gguf` |")
    md += [""]
    md += table("wer", "WER % (strict normalisation)",
                "Lower is better. Small print: 95 % bootstrap interval. The mean covers the core sets only and is "
                "shown only for systems run on all of them.")
    md += table("wer_lenient", "WER % (lenient: accepted spelling variants and digits/number words folded)",
                "The same hypotheses, scored without penalising spelling conventions.")
    md += table("cer_nospace", "CER % ignoring word boundaries",
                "Insensitive to joined or split words, the main defect of the Kathbath references.")
    md += table("runaway", "Runaway output: WER minus clamped WER (points)",
                "Clamped WER caps each utterance's errors at its own length, so this difference is the part of "
                "WER that comes from repetition loops and long invented passages. Zero is ideal.")
    md += table("ins", "Inserted words per 100 reference words",
                "Words the model wrote that were not spoken: invented text and text that continues after the speech.")
    md += ["### Systems", "", "| system | model | decoding |", "|---|---|---|"]
    md += [f"| {n} | `{systems[n]['meta']['model']}` | {systems[n]['meta']['decoding']} |" for n in ranked]
    Path(args.table).write_text("\n".join(md) + "\n", encoding="utf-8")
    Path(args.table).with_suffix(".json").write_text(json.dumps(
        {n: {"model": s["meta"]["model"], "decoding": s["meta"]["decoding"], "mean_core": s["mean"],
             "mean_rights_clear_wer": s["mean_clear"],
             "sets": s["scores"]} for n, s in systems.items()}, indent=2, ensure_ascii=False) + "\n")
    print(f"{len(systems)} systems -> {args.table}")
    for n in ranked:
        m = systems[n]["mean"]["wer"]
        print(f"  {n:45s} mean core WER {m if m is not None else '(incomplete)'}")


def cmd_compare(args) -> None:
    """Paired bootstrap over utterances: is system A better than B on each set?"""
    a, b = read_run(Path(args.out) / args.a), read_run(Path(args.out) / args.b)
    rng = random.Random(0)
    print(f"WER difference {args.a} minus {args.b} (negative = {args.a} is better), 95 % interval, 2000 resamples")
    for set_name in a:
        if set_name not in b or len(a[set_name]) != len(b[set_name]):
            continue
        assert [r["id"] for r in a[set_name]] == [r["id"] for r in b[set_name]]
        refs = [r["ref"] for r in a[set_name]]
        ea, n = per_utterance_errors(refs, [r["hyp"] for r in a[set_name]])
        eb, _ = per_utterance_errors(refs, [r["hyp"] for r in b[set_name]])
        diffs = []
        for _ in range(2000):
            idx = [rng.randrange(len(n)) for _ in n]
            words = max(sum(n[i] for i in idx), 1)
            diffs.append(100 * (sum(ea[i] for i in idx) - sum(eb[i] for i in idx)) / words)
        diffs.sort()
        point = 100 * (sum(ea) - sum(eb)) / max(sum(n), 1)
        lo, hi = diffs[50], diffs[1949]
        verdict = "A better" if hi < 0 else "B better" if lo > 0 else "no significant difference"
        print(f"  {set_name:15s} {point:+6.2f}  [{lo:+.2f}, {hi:+.2f}]  {verdict}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--benchmark", default=f"data/benchmark/{BENCH}")
    ap.add_argument("--index", default=f"benchmark/{BENCH}.json")
    ap.add_argument("--out", default="results/benchmark")
    ap.add_argument("--table", default=f"benchmark/{BENCH}-results.md")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--model", default=None, help="checkpoint, file, or a service's model name")
    r.add_argument("--name", default=None, help="system name in the table (default: derived from the model)")
    r.add_argument("--kind", choices=["whisper", "seamless", "gguf", "openai"], default=None)
    r.add_argument("--send-audio", action="store_true",
                   help="commercial services only: really send the audio (without it the cost is printed)")
    r.add_argument("--long", default=None, help="commercial services only: also a manifest of long recordings")
    r.add_argument("--workers", type=int, default=4, help="commercial services only: requests in flight")
    r.add_argument("--decoding", choices=["fallback", "greedy"], default="fallback")
    r.add_argument("--language", default="ur",
                   help="Whisper only: 'auto' lets the model detect the language. Stock Whisper told 'ur' tends "
                        "to translate code-switched English into Urdu; the auto row shows how much that costs it.")
    r.add_argument("--sets", default=None, help="comma list (default: all)")
    r.add_argument("--batch", type=int, default=16)
    r.add_argument("--threads", type=int, default=12)
    r.add_argument("--limit", type=int, default=None, help="first N utterances per set; never enters the table")
    sub.add_parser("table")
    c = sub.add_parser("compare")
    c.add_argument("a")
    c.add_argument("b")
    args = ap.parse_args()
    {"run": cmd_run, "table": cmd_table, "compare": cmd_compare}[args.cmd](args)


if __name__ == "__main__":
    main()
