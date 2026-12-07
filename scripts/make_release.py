#!/usr/bin/env python3
"""Write the model cards for the release from the stored results, so no number is typed by hand.

  python scripts/make_release.py --account umairmukati            # -> release/<repo>/README.md
  python scripts/make_release.py --account umairmukati --files    # also: local file -> name in the repository

One folder per Hugging Face model repository. The main files of each repository are the models
trained on all data (with UrduSpeech); the same models trained on CC0 and CC BY speech only go
into ``rights-clear/`` of the repository. Each card gets WER per benchmark set
(benchmark/urdu-v1-results.json), long-recording WER (results/longform), CPU speed
(results/speed_cpu.jsonl) and, for Whisper, English WER (results/probes).
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from urdu_asr.metrics import score  # noqa: E402

CLEAR = ("fleurs", "cv23", "kathbath", "indicvoices", "svq")
OTHER = ("csalt", "urduspeech_std", "urduspeech_cs")
SET_NAMES = {"fleurs": "FLEURS", "cv23": "Common Voice 23", "kathbath": "Kathbath", "indicvoices": "IndicVoices",
             "svq": "SVQ (noisy)", "csalt": "CSaLT (conversational)", "urduspeech_std": "UrduSpeech (broadcast)",
             "urduspeech_cs": "UrduSpeech (code-switched)"}
OPENAI = "openai__gpt-transcribe"
HF_FILES = ["config.json", "generation_config.json", "model.safetensors", "processor_config.json",
            "tokenizer_config.json", "tokenizer.json"]
DEMO = "https://umairmukati.github.io/urdu-asr/"
REFERENCES = [("urdu-asr__whisper-large-v3-ur", "Best other public Urdu model (`urdu-asr/whisper-large-v3-ur`)"),
              ("openai__whisper-large-v3-turbo", "Whisper large-v3-turbo as published")]

MODELS = {
    "urdu-whisper-turbo": dict(
        system="ours-turbo-v2", clear=["ours-turbo-rights-clear"], title="Urdu Whisper turbo",
        base="openai/whisper-large-v3-turbo", base_id="openai/whisper-large-v3-turbo", base_licence="MIT", licence="cc-by-sa-4.0", size="809M parameters",
        what="OpenAI's Whisper large-v3-turbo, fully fine-tuned for Urdu dictation. The most accurate of three models "
             "released together. It writes punctuation, keeps English words in Latin letters, and handles long "
             "recordings (tested on recordings of about 100 seconds).",
        main=[("export/urdu-turbo-v2-last-Q8_0.gguf", "urdu-whisper-turbo-Q8_0.gguf"),
              ("export/urdu-turbo-v2-last-Q5_K_M.gguf", "urdu-whisper-turbo-Q5_K_M.gguf"),
              ("export/ggml-urdu-turbo-v2-last-q8_0.bin", "ggml-urdu-whisper-turbo-q8_0.bin"),
              ("export/ggml-urdu-turbo-v2-last-q5_0.bin", "ggml-urdu-whisper-turbo-q5_0.bin")],
        clear_files=[("export/{stem}.gguf", "rights-clear/urdu-whisper-turbo-rights-clear-Q8_0.gguf")],
        weights=[(f"runs/turbo-ur-v2/best/{f}", f) for f in HF_FILES]
                + [(f"runs/turbo-ur-clean-en/blend50/{f}", f"rights-clear/{f}") for f in HF_FILES],
        fp16=True,   # publish model.safetensors in float16 (half the download); runs/ keeps float32
        weights_note=("Transformers weights (safetensors, float16), for running in Python or training further: the files at "
                      "the top level, and the rights-clear variant in `rights-clear/`.\n\n"
                      "```python\nfrom transformers import pipeline\n"
                      "asr = pipeline(\"automatic-speech-recognition\", model=\"umairmukati/urdu-whisper-turbo\")\n"
                      "print(asr(\"clip.wav\", generate_kwargs={\"language\": \"urdu\", \"task\": \"transcribe\"})[\"text\"])\n"
                      "```"),
        hours="762 hours of Urdu speech", clear_hours="661 hours",
        noise="Background noise from MUSAN (CC BY 4.0) and DEMAND (CC BY-SA 3.0) was mixed into part of the training audio.",
    ),
    "urdu-gigaam": dict(
        system="urdu-fast-gigaam", clear=["urdu-fast-clean-gigaam"], title="Urdu GigaAM",
        base="ai-sage/GigaAM-Multilingual", base_id="ai-sage/GigaAM-Multilingual", base_note=" (self-supervised checkpoint, revision ssl)", base_licence="MIT", licence="mit",
        size="220M parameters",
        what="A Conformer encoder with a CTC head, started from the self-supervised GigaAM checkpoint and trained for "
             "Urdu. About 20 times faster than the Whisper model on a CPU, for about 1.5 points more errors on read "
             "speech and 2 more on Pakistani conversational speech. Plain text "
             "without punctuation.",
        main=[("export/fast/urdu-fast-gigaam-Q8_0.gguf", "urdu-gigaam-Q8_0.gguf")],
        clear_files=[("export/fast/{stem}.gguf", "rights-clear/urdu-gigaam-rights-clear-Q8_0.gguf")],
        weights=[("runs/fast/search/weekend/full-gigaam/best.ckpt", "checkpoint/urdu-gigaam.ckpt"),
                 ("runs/fast/search/weekend/full-gigaam/vocab.json", "checkpoint/vocab.json"),
                 ("runs/fast/search/clean/full-gigaam/best.ckpt", "rights-clear/checkpoint/urdu-gigaam-rights-clear.ckpt"),
                 ("runs/fast/search/clean/full-gigaam/vocab.json", "rights-clear/checkpoint/vocab.json")],
        weights_note=("PyTorch checkpoint for further training, in `checkpoint/` (and `rights-clear/checkpoint/`). It "
                      "loads with `gigaam.load_model(path)` of the `gigaam` package at commit 7447938 and converts "
                      "to GGUF with `scripts/fast/export_gigaam.py` of the project repository."),
        hours="641 hours of distinct Urdu speech (757 hours after re-weighting the corpora)", clear_hours="544 hours", noise=None,
    ),
    "urdu-fastconformer": dict(
        system="urdu-fast-fc110-long", clear=["urdu-fast-clean-fc110-long"], title="Urdu FastConformer",
        base="nvidia/parakeet-tdt_ctc-110m", base_id="nvidia/parakeet-tdt_ctc-110m", base_licence="CC BY 4.0", licence="cc-by-4.0", size="114M parameters",
        what="NVIDIA's Parakeet FastConformer (110M, transducer head) with a new Urdu vocabulary, trained for Urdu "
             "and then on joined recordings. The smallest and fastest of the three: 135 MB, about 180 times real "
             "time on a desktop CPU.",
        main=[("export/fast/urdu-fast-fc110-long-Q8_0.gguf", "urdu-fastconformer-Q8_0.gguf")],
        clear_files=[("export/fast/{stem}.gguf", "rights-clear/urdu-fastconformer-rights-clear-Q8_0.gguf")],
        weights=[("runs/fast/search/weekend/finish-urdu-fast-fc110/best.nemo", "nemo/urdu-fastconformer.nemo"),
                 ("runs/fast/search/clean/finish-urdu-fast-clean-fc110/best.nemo",
                  "rights-clear/nemo/urdu-fastconformer-rights-clear.nemo")],
        weights_note=("NeMo model for further training, in `nemo/` (and `rights-clear/nemo/`). It loads with "
                      "`nemo.collections.asr.models.ASRModel.restore_from(path)` (NeMo 2.8) and converts to GGUF "
                      "with `scripts/fast/export_nemo.py` of the project repository."),
        hours="641 hours of distinct Urdu speech (757 hours after re-weighting the corpora)", clear_hours="544 hours", noise=None,
    ),
}


def long_wer(stem: str, set_name: str) -> float | None:
    for p in sorted((ROOT / "results/longform" / stem).glob(f"pred_*__*__{set_name}__ur.jsonl")):
        rows = [json.loads(line) for line in open(p, encoding="utf-8") if line.strip()]
        return score([r["ref"] for r in rows], [r["hyp"] for r in rows], n_boot=0)["wer"]
    return None


def speeds(stem: str) -> dict:
    out = {}
    path = ROOT / "results/speed_cpu.jsonl"
    for line in path.read_text().splitlines() if path.exists() else []:
        d = json.loads(line)
        if d["model"].removesuffix(".gguf") == stem:
            out["long" if "longform" in d["manifest"] else "short"] = d["times_real_time"]
    return out


def english(name: str) -> float | None:
    p = ROOT / "results/probes" / f"{name}.json"
    return json.loads(p.read_text())["english"]["wer"] if p.exists() else None


def fmt(v, digits=1) -> str:
    return "–" if v is None else f"{v:.{digits}f}"


def mean(results: dict, name: str, sets) -> float | None:
    sc = results[name]["sets"]
    return sum(sc[s]["wer"] for s in sets) / len(sets) if all(s in sc for s in sets) else None


def hindi_script_note() -> str:
    """How often the paid service answered in Devanagari, and its WER on the other clips."""
    folder = ROOT / "results/benchmark" / OPENAI
    shares, rest_wer = {}, []
    for s in CLEAR[:4]:
        rows = [json.loads(line) for line in open(folder / f"{s}.jsonl", encoding="utf-8")]
        rest = [r for r in rows if len(re.findall(r"[\u0900-\u097f]", r["hyp"])) <= len(re.findall(r"[\u0600-\u06ff]", r["hyp"]))]
        shares[s] = 100 * (1 - len(rest) / len(rows))
        rest_wer.append(score([r["ref"] for r in rest], [r["hyp"] for r in rest], n_boot=0)["wer"])
    parts = ", ".join(f"{SET_NAMES[k]} {v:.0f} %" for k, v in shares.items())
    return (f"OpenAI's service wrote part of the Urdu speech in Hindi (Devanagari) script although it was told the "
            f"language ({parts} of the clips). Those answers count as errors here, as they would for a user. On "
            f"the clips it answered in Urdu script its mean WER over the first four sets is {sum(rest_wer) / 4:.1f} %.")


def card(repo: str, m: dict, results: dict, files: dict, account: str, github: str) -> str:
    name = m["system"]
    clear = next((c for c in m["clear"] if c in results), None)
    stem = files.get(name) or name + "-Q8_0"
    clear_stem = (files.get(clear) or clear + "-Q8_0") if clear else None
    sp = speeds(stem)
    file_main = m["main"][0][1]
    rows = [(f"**This model** (`{account}/{repo}`)", name)]
    if clear:
        rows.append(("This model, rights-clear variant", clear))
    if OPENAI in results:
        rows.append(("OpenAI `gpt-transcribe` (paid service, December 2026)", OPENAI))
    rows += [(label, n) for n, label in REFERENCES if n in results]

    def table(sets, with_mean: str | None = None) -> list[str]:
        head = "| Model | " + (f"{with_mean} | " if with_mean else "") + " | ".join(SET_NAMES[s] for s in sets) + " |"
        lines = [head, "|---|" + ("---|" if with_mean else "") + "---|" * len(sets)]
        for label, n in rows:
            sc = results[n]["sets"]
            if not any(s in sc for s in sets):
                continue
            mv = mean(results, n, sets[:4]) if with_mean else None
            lines.append(f"| {label} | " + (f"**{fmt(mv)}** | " if with_mean else "") +
                         " | ".join(fmt(sc[s]["wer"]) if s in sc else "–" for s in sets) + " |")
        return lines

    m4 = mean(results, name, CLEAR[:4])
    md = ["---", "language:", "- ur", f"license: {m['licence']}", f"library_name: {'transformers' if repo == 'urdu-whisper-turbo' else 'transcribe.cpp'}",
          "pipeline_tag: automatic-speech-recognition", "tags:", "- urdu", "- speech-recognition", "- gguf", "- handy",
          "- whisper.cpp" if repo == "urdu-whisper-turbo" else "- ctc" if repo == "urdu-gigaam" else "- parakeet",
          "datasets:", "- ai4bharat/IndicVoices", "- ASLP-lab/UrduSpeech", "- ai4bharat/Kathbath", "- google/fleurs",
          f"base_model: {m['base_id']}", "base_model_relation: finetune", f"thumbnail: https://huggingface.co/{account}/{repo}/resolve/main/logo.png",
          "---", "",
          '<p align="center"><img src="logo.png" alt="" width="140"></p>', "",
          f"# {m['title']}", "", m["what"], "",
          f"- **Word error rate:** {fmt(m4)} % on average over four public Urdu test sets (tables below)",
          f"- **Speed:** {fmt(sp.get('short'), 0 if (sp.get('short') or 0) >= 20 else 1)} seconds of audio per second "
          "on a desktop CPU (AMD Ryzen 9 9950X3D) with 8 threads",
          f"- **Size:** {m['size']}; the 8-bit file is {(ROOT / m['main'][0][0]).stat().st_size / 1e6:.0f} MB",
          f"- **Trained on:** {m['hours']}", "",
          "## Use it in Handy", "",
          "[Handy](https://handy.computer) is a free dictation app that runs on your own computer; nothing you say "
          "leaves it.", "",
          f"1. Download `{file_main}` from this repository.",
          "2. Put it in Handy's models folder:",
          "   - macOS: `~/Library/Application Support/com.pais.handy/models/`",
          "   - Windows: `%APPDATA%\\com.pais.handy\\models\\`",
          "   - Linux: `~/.local/share/com.pais.handy/models/`",
          "3. Restart Handy and pick the model under \"Custom Models\".", "",
          "The same file runs in [transcribe.cpp](https://github.com/handy-computer/transcribe.cpp), the engine Handy "
          "uses." + (" The `ggml-*.bin` files are for whisper.cpp." if repo == "urdu-whisper-turbo" else ""), "",
          "## Results", "",
          "Word error rate in %, lower is better, on the frozen benchmark `urdu-v1` of the "
          f"[project repository]({github}): the same clips and the same text normalisation for every model, with the "
          "language given.", "",
          "Public test sets with a clear licence: read speech (FLEURS, Common Voice, Kathbath), Indian "
          "conversational speech (IndicVoices) and short questions in noise (SVQ):", "",
          *table(list(CLEAR), with_mean="Mean of first four"), "",
          "`urdu-asr/whisper-large-v3-ur` does not say what it was trained on, so it may have seen some of these "
          "test sets.", ""]
    if OPENAI in results:
        md += [hindi_script_note(), ""]
    md += ["Pakistani conversational, broadcast and code-switched speech (not sent to the paid service):", "",
           *table(list(OTHER)), "",
           "The two UrduSpeech sets come from the same kind of programmes as part of this model's training data, so "
           "they flatter it; CSaLT is the independent one. The code-switched set expects English words in Latin "
           "letters.", ""]
    head, sep = "| | This model |", "|---|---|"
    cols = [(stem, name)]
    if clear:
        head, sep = head + " Rights-clear variant |", sep + "---|"
        cols.append((clear_stem, clear))
    md += [head, sep]

    def line(label, values) -> str:
        return f"| {label} | " + " | ".join(values) + " |"

    md.append(line("Recordings of about 100 seconds (FLEURS test clips joined), WER %", [fmt(long_wer(s, "fleurs_long")) for s, _ in cols]))
    md.append(line("Conversations of about 100 seconds (CSaLT test clips joined), WER %", [fmt(long_wer(s, "csalt_long")) for s, _ in cols]))
    md.append(line("Speed on short clips, times real time", [fmt(speeds(s).get("short")) for s, _ in cols]))
    md.append(line("Speed on long recordings, times real time", [fmt(speeds(s).get("long")) for s, _ in cols]))
    if english(name) is not None:
        md.append(line("English (FLEURS en_us), WER %", [fmt(english(n)) for _, n in cols]))
    md += ["", "Long-recording WER and speed were measured on the 8-bit file in Handy's engine.", "",
           "## Training data", "",
           "| Corpus | Licence | Credit |", "|---|---|---|",
           "| IndicVoices (Urdu) | CC BY 4.0 | AI4Bharat |",
           "| UrduSpeech | CC BY 4.0 as labelled by its authors; the audio is television and YouTube recordings | the UrduSpeech authors |",
           "| Kathbath (Urdu) | CC0 in the dataset card's text, CC BY 4.0 in its licence tag; credited either way | AI4Bharat |",
           "| Common Voice (Urdu) | CC0 | Mozilla and its volunteers |",
           "| FLEURS (Urdu) | CC BY 4.0 | Google |", "",
           f"Starting weights: `{m['base']}`{m.get('base_note', '')} ({m['base_licence']})." + (f" {m['noise']}" if m["noise"] else ""), ""]
    if clear:
        md += ["## Rights-clear variant", "",
               f"The folder `rights-clear/` holds the same model trained without UrduSpeech, on {m['clear_hours']} "
               "of speech that was recorded for its corpus and released under CC0 or CC BY"
               + (", plus 7 hours of FLEURS English so that it keeps its English" if repo == "urdu-whisper-turbo" else "")
               + ". Use it if broadcast-derived training data is a problem for you. It is about as good on read "
               "speech, up to 2 points worse on Pakistani conversational speech and 2.5 to 5 points worse on "
               "broadcast speech, and it writes English words in Urdu script.", ""]
    md += ["## Limits", "",
           "- Most of the training speech is read or prompted, and most of its speakers are from India. Pakistani "
           "conversational speech is harder for it; CSaLT in the second table is the honest measure.",
           "- Numbers, names and rare words are the most common errors."]
    if repo == "urdu-whisper-turbo":
        md.append("- On silence or background noise it can still write text: of 2,200 speech-free test clips, two "
                  "thirds produced text that Handy's engine kept. Stop the recording when you stop speaking.")
    else:
        md.append("- Urdu only, and no reliable punctuation.")
    md += ["", "## Files", "",
           f"`{m['main'][0][1]}` (8-bit) is the file for Handy and transcribe.cpp"
           + ("; `-Q5_K_M` is smaller and slightly less accurate, and the `ggml-*.bin` files are for whisper.cpp."
              if repo == "urdu-whisper-turbo" else "."), "", m["weights_note"]]
    md += ["", "## Licence", ""]
    if m["licence"] == "mit":
        md.append("MIT. The corpora above are credited as their licences ask.")
    elif m["licence"] == "cc-by-sa-4.0":
        md.append("CC BY-SA 4.0. Part of the training audio was mixed with background noise from DEMAND, which is "
                  "licensed CC BY-SA 3.0; to respect its share-alike condition the model is released under the "
                  "later version of that licence. You may use, change and sell it, including in commercial "
                  "products; if you publish a changed version of the model itself, share it under the same licence "
                  "and credit this project. Text the model writes for you is yours.")
    else:
        md.append("CC BY 4.0, because the starting weights are NVIDIA's `parakeet-tdt_ctc-110m` under that licence. "
                  "Credit NVIDIA and this project when you pass it on.")
    md += ["", "If you hold rights to any of the training data and object to its use here, please open an issue at "
           f"{github}/issues; it will be answered."]
    md += ["", "## How it was made", "",
           f"Code, the frozen benchmark, all scores and a short description of each model: {github}", "",
           "The other two models: " + ", ".join(f"[{r}](https://huggingface.co/{account}/{r})" for r in MODELS if r != repo)
           + f". Try the two fast ones in your browser, nothing is uploaded: [demo]({DEMO}).", ""]
    return "\n".join(md)


def half_precision(repo: str, src: str, dst: str, out: str) -> tuple[str, str]:
    """Upload a float16 copy of model.safetensors (and a config.json that says so) instead of
    the float32 training checkpoint; the other files are copied next to them unchanged. The copies
    are made under <out>/<repo>/fp16/ when missing or older than the source."""
    from urdu_asr.fp16 import convert_config, convert_safetensors, is_stale
    half = f"{out}/{repo}/fp16/{dst}"   # a complete model folder: loads with from_pretrained for checks
    s, h = ROOT / src, ROOT / half
    if s.exists() and is_stale(s, h):
        if s.name == "config.json":
            convert_config(s, h)
        elif s.name != "model.safetensors":
            h.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(s, h)
        else:
            r = convert_safetensors(s, h)
            print(f"    float16: {dst}  {r['mb_before']:.0f} MB -> {r['mb_after']:.0f} MB ({r['cast']} tensors cast)")
    return half, dst


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--account", default="umairmukati", help="Hugging Face user or organisation")
    ap.add_argument("--github", default="https://github.com/umairmukati/urdu-asr")
    ap.add_argument("--out", default="release")
    ap.add_argument("--files", action="store_true", help="also print local file -> name in the repository")
    args = ap.parse_args()
    results = json.loads((ROOT / "benchmark/urdu-v1-results.json").read_text(encoding="utf-8"))
    files = json.loads((ROOT / "benchmark/urdu-v1-files.json").read_text(encoding="utf-8"))
    plan = {}
    for repo, m in MODELS.items():
        folder = ROOT / args.out / repo
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "README.md").write_text(card(repo, m, results, files, args.account, args.github), encoding="utf-8")
        clear = next((c for c in m["clear"] if c in results), None)
        stem = (files.get(clear) or clear + "-Q8_0") if clear else None
        weights = [half_precision(repo, src, dst, args.out) for src, dst in m["weights"]] if m.get("fp16") else m["weights"]
        plan[repo] = [*m["main"], *[(src.format(stem=stem), dst) for src, dst in (m["clear_files"] if clear else [])],
                      *weights, ("assets/logo.png", "logo.png")]
        print(f"{args.out}/{repo}/README.md  <- {m['system']}" + (f", rights-clear: {clear}" if clear else ""))
        if args.files:
            for src, dst in plan[repo]:
                p = ROOT / src
                print(f"    {src}  ->  {dst}  ({'%.0f MB' % (p.stat().st_size / 1e6) if p.exists() else 'MISSING'})")
    (ROOT / args.out / "upload_plan.json").write_text(json.dumps(plan, indent=2) + "\n")


if __name__ == "__main__":
    main()
