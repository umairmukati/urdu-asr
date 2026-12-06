"""Corpus loaders that turn every source into one simple manifest format.

A manifest is a JSONL file, one utterance per line:
    {"audio": "/abs/path.wav", "text": "...", "duration": 3.2,
     "source": "cv", "split": "train", "speaker": "...", "license": "CC0-1.0"}

Keeping provenance (source + license) on every line is deliberate: a model you
hand to the whole community must not silently depend on non-commercial data.
"""
from __future__ import annotations

import csv
import json
import os
import random
import tarfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterable, Iterator

import soundfile as sf

from .normalize import FOREIGN_SCRIPT, clean_label, normalize_for_eval

csv.field_size_limit(10**8)
AUDIO_EXT = {".wav", ".mp3", ".flac", ".ogg", ".opus", ".m4a", ".webm"}


@dataclass
class Utt:
    audio: str
    text: str
    source: str
    split: str
    license: str
    speaker: str = ""
    duration: float = 0.0
    lang: str = "ur"   # Whisper language token of the target text ("en" for Pakistani-English clips)
    rec: str = ""      # recording id when the utterance is a segment of a longer recording
    seg: int = 0       # position of the segment inside that recording
    extra: dict = field(default_factory=dict)


def audio_duration(path: str) -> float:
    try:
        info = sf.info(path)
        return info.frames / float(info.samplerate)
    except Exception:
        import librosa  # handles m4a/opus/webm through audioread/ffmpeg

        return float(librosa.get_duration(path=path))


# --------------------------------------------------------------------------- FLEURS
def load_fleurs(root: str, lang: str = "ur_pk") -> Iterator[Utt]:
    """Google FLEURS, CC-BY-4.0.

    Downloads ``data/<lang>/{train,dev,test}.tsv`` and the audio tarballs from
    the ``google/fleurs`` repo with huggingface_hub (the HF ``datasets`` loader
    script for FLEURS no longer works with datasets>=4).
    """
    from huggingface_hub import hf_hub_download

    out = Path(root) / "fleurs" / lang
    for split, tag in (("train", "train"), ("dev", "validation"), ("test", "test")):
        tsv = hf_hub_download("google/fleurs", f"data/{lang}/{split}.tsv", repo_type="dataset")
        tgz = hf_hub_download("google/fleurs", f"data/{lang}/audio/{split}.tar.gz", repo_type="dataset")
        audio_dir = out / split
        if not audio_dir.exists():
            audio_dir.mkdir(parents=True)
            with tarfile.open(tgz) as tf:
                tf.extractall(audio_dir, filter="data")
        index = {p.name: str(p) for p in audio_dir.rglob("*.wav")}
        with open(tsv, encoding="utf-8") as f:
            for row in csv.reader(f, delimiter="\t", quoting=csv.QUOTE_NONE):
                # id, file_name, raw_transcription, transcription, phonemes, num_samples, gender
                path = index.get(row[1])
                if path is None:
                    continue
                # FLEURS has no speaker ids (column 0 is the sentence id), only gender.
                yield Utt(audio=str(Path(path).resolve()), text=row[2], source="fleurs", split=tag,
                          license="CC-BY-4.0", speaker=f"fleurs-{row[6]}",
                          duration=int(row[5]) / 16000.0, extra={"sentence_id": row[0]})


# ----------------------------------------------------------------- Common Voice
def load_common_voice(cv_lang_dir: str, use_validated: bool = True, use_other: bool = False) -> Iterator[Utt]:
    """Mozilla Common Voice (CC0-1.0), from an extracted ``.../cv-corpus-XX/ur`` dir.

    Official dev/test splits are kept as-is. With ``use_validated`` the training
    split is grown from validated.tsv, excluding every speaker and every sentence
    that occurs in dev/test so evaluation stays honest. ``use_other`` adds clips that
    nobody has validated yet (source ``cv_other``), under the same exclusions.
    """
    root = Path(cv_lang_dir).resolve()
    clips = root / "clips"

    def rows(name: str) -> list[dict]:
        p = root / name
        if not p.exists():
            return []
        with open(p, encoding="utf-8") as f:
            return list(csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE))

    durations = {}
    for r in rows("clip_durations.tsv"):
        try:
            durations[r["clip"]] = int(r["duration[ms]"]) / 1000.0
        except (KeyError, ValueError):
            pass
    dev, test = rows("dev.tsv"), rows("test.tsv")
    held_speakers = {r["client_id"] for r in dev + test}
    held_sents = {normalize_for_eval(r["sentence"]) for r in dev + test}

    def free(rs: list[dict]) -> list[dict]:
        return [r for r in rs if r["client_id"] not in held_speakers
                and normalize_for_eval(r["sentence"]) not in held_sents]

    train = free(rows("validated.tsv") if use_validated else rows("train.tsv"))
    groups = [("cv", "train", train), ("cv", "validation", dev), ("cv", "test", test)]
    if use_other:
        groups.append(("cv_other", "train", free(rows("other.tsv"))))
    for source, split, rs in groups:
        for r in rs:
            yield Utt(audio=str(clips / r["path"]), text=r["sentence"], source=source,
                      split=split, license="CC0-1.0", speaker=r["client_id"][:16],
                      duration=durations.get(r["path"], 0.0),
                      extra={"accent": r.get("accents", ""), "age": r.get("age", "")})


def load_manifest(path: str, source: str | None = None) -> Iterator[Utt]:
    """A manifest written by ``scripts/fetch_corpora.py`` (raw transcripts, one JSON object per line)."""
    known = set(Utt.__dataclass_fields__)
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            d = json.loads(line)
            extra = dict(d.get("extra") or {})
            extra.update({k: v for k, v in d.items() if k not in known})
            d = {k: v for k, v in d.items() if k in known}
            d["extra"] = extra
            if source:
                d["source"] = source
            yield Utt(**d)


# ------------------------------------------------------------- Own recordings
def load_folder(folder: str, source: str, license: str, default_split: str = "train") -> Iterator[Utt]:
    """Generic folder: audio files plus ``metadata.tsv`` (file<TAB>text[<TAB>split[<TAB>speaker]]).

    Used for your own voice notes and for community-donated recordings.
    """
    root = Path(folder)
    meta = root / "metadata.tsv"
    with open(meta, encoding="utf-8") as f:
        for i, row in enumerate(csv.reader(f, delimiter="\t", quoting=csv.QUOTE_NONE)):
            if not row or (i == 0 and row[0].lower() in {"file", "path", "audio"}):
                continue
            path = root / row[0]
            if path.suffix.lower() not in AUDIO_EXT or not path.exists():
                continue
            split = row[2] if len(row) > 2 and row[2] else default_split
            speaker = row[3] if len(row) > 3 else source
            yield Utt(audio=str(path.resolve()), text=row[1], source=source, split=split,
                      license=license, speaker=speaker)


# ------------------------------------------------------------ HF parquet sets
def load_hf_dataset(repo: str, source: str, license: str, audio_col: str = "audio",
                    text_col: str = "text", config: str | None = None,
                    splits: dict | None = None, cache_dir: str = "data/hf_audio") -> Iterator[Utt]:
    """Any parquet-backed HF audio dataset (e.g. UrduSpeech). Audio is written to wav."""
    from datasets import Audio, load_dataset

    splits = splits or {"train": "train"}
    for hf_split, our_split in splits.items():
        ds = load_dataset(repo, config, split=hf_split)
        ds = ds.cast_column(audio_col, Audio(sampling_rate=16000))
        out = Path(cache_dir) / source / our_split
        out.mkdir(parents=True, exist_ok=True)
        for i, ex in enumerate(ds):
            path = out / f"{i:08d}.wav"
            if not path.exists():
                sf.write(path, ex[audio_col]["array"], 16000)
            yield Utt(audio=str(path.resolve()), text=ex[text_col], source=source, split=our_split,
                      license=license, speaker=str(ex.get("speaker_id", source)))


# --------------------------------------------------------------- filtering
def finalize(utts: Iterable[Utt], min_s: float = 0.4, max_s: float = 30.0,
             max_chars_per_s: float = 30.0) -> Iterator[Utt]:
    """Clean labels, measure durations and drop unusable utterances."""
    for u in utts:
        # Only training labels are rewritten (code points, house style). Validation and test
        # references stay as published; scoring normalises them the same way for every model.
        u.text = clean_label(u.text) if u.split == "train" else u.text.strip()
        if not normalize_for_eval(u.text):
            continue
        if u.lang == "ur" and FOREIGN_SCRIPT.search(u.text):
            continue  # Devanagari, Gurmukhi, Bengali ... fragments in an Urdu label (machine-made transcripts)
        if not os.path.exists(u.audio):
            continue
        if not u.duration:
            try:
                u.duration = round(audio_duration(u.audio), 3)
            except Exception:
                continue
        if not (min_s <= u.duration <= max_s):
            continue
        if len(u.text) / u.duration > max_chars_per_s:  # label far too long for the audio
            continue
        yield u


def _decodes(path: str) -> bool:
    try:
        from .audio import load_audio

        return len(load_audio(path)) > 1600
    except Exception:
        return False


def verify_audio(utts: list[Utt], workers: int = 16) -> list[Utt]:
    """Decode every file once and drop the ones that fail (truncated downloads, broken mp3s)."""
    from concurrent.futures import ProcessPoolExecutor

    with ProcessPoolExecutor(workers) as pool:
        ok = list(pool.map(_decodes, [u.audio for u in utts], chunksize=256))
    bad = [u.audio for u, good in zip(utts, ok) if not good]
    if bad:
        print(f"!! {len(bad)} unreadable audio files dropped, e.g. {bad[:3]}")
    return [u for u, good in zip(utts, ok) if good]


def dedupe_against_eval(train: list[Utt], eval_sets: list[list[Utt]], min_words: int = 4) -> list[Utt]:
    """Drop training utterances whose sentence appears in any evaluation set.

    Only sentences of ``min_words`` or more count: short replies (جی ہاں, ٹھیک ہے) occur in every
    conversational test set and removing them from training would cost exactly the short
    utterances that dictation is full of.
    """
    banned = {t for s in eval_sets for u in s
              if len((t := normalize_for_eval(u.text)).split()) >= min_words}
    return [u for u in train if normalize_for_eval(u.text) not in banned]


def ngrams(text: str, n: int) -> set[tuple[str, ...]]:
    words = normalize_for_eval(text).split()
    return {tuple(words[i:i + n]) for i in range(len(words) - n + 1)}


def exclude_benchmark(sources: dict[str, list[Utt]], bench: dict[str, list[dict]], min_words: int = 4,
                      run: int = 8) -> dict[str, dict]:
    """Remove from ``sources`` everything that would let a model see the benchmark during training.

    * every benchmark clip itself (any split);
    * training clips of a benchmark speaker, for the sets whose speaker ids are shared with a
      training corpus (Common Voice, Kathbath, IndicVoices);
    * training clips whose sentence (``min_words``+ words) is a benchmark reference;
    * UrduSpeech training clips that share a ``run``-word sequence with an UrduSpeech benchmark
      reference - the benchmark was cut from the same programmes, and overlapping cuts exist.

    Returns what was removed per source, for the log and the summary.
    """
    audio = {r["audio"] for rows in bench.values() for r in rows}
    speakers = {r["speaker"] for name in ("cv23", "kathbath", "indicvoices") for r in bench.get(name, [])
                if r.get("speaker")}
    speakers |= {s[:16] for s in speakers}  # Common Voice ids are shortened in training manifests
    sentences = {t for rows in bench.values() for r in rows
                 if len((t := normalize_for_eval(r["text"])).split()) >= min_words}
    runs = set()
    for name in ("urduspeech_std", "urduspeech_cs"):
        for r in bench.get(name, []):
            runs |= ngrams(r["text"], run)
    report = {}
    for name, utts in sources.items():
        why = {"benchmark clip": 0, "benchmark speaker": 0, "benchmark sentence": 0, f"shared {run}-word run": 0}
        kept = []
        for u in utts:
            if u.audio in audio:
                why["benchmark clip"] += 1
            elif u.split != "train":
                kept.append(u)
            elif u.speaker in speakers:
                why["benchmark speaker"] += 1
            elif normalize_for_eval(u.text) in sentences:
                why["benchmark sentence"] += 1
            elif name == "urduspeech" and runs and ngrams(u.text, run) & runs:
                why[f"shared {run}-word run"] += 1
            else:
                kept.append(u)
        sources[name] = kept
        report[name] = {k: v for k, v in why.items() if v}
    return report


def write_manifest(utts: Iterable[Utt], path: str) -> int:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(path, "w", encoding="utf-8") as f:
        for u in utts:
            f.write(json.dumps(asdict(u), ensure_ascii=False) + "\n")
            n += 1
    return n


def read_manifest(path: str, limit: int | None = None, seed: int = 0) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    if limit and len(rows) > limit:
        random.Random(seed).shuffle(rows)
        rows = rows[:limit]
    return rows


def corpus_factors(hours: dict[str, float], exponent: float) -> dict[str, float]:
    """Sampling factor per source so that each source's share of the audio is proportional to hours**exponent.

    ``exponent=1`` leaves the natural mix (every factor 1); ``0.5`` is square-root sampling; ``0``
    gives every source the same share. The total amount of audio stays the same, so a run costs the
    same time: large corpora are thinned and small ones repeated.
    """
    total = sum(hours.values())
    tempered = {s: h ** exponent for s, h in hours.items() if h > 0}
    norm = sum(tempered.values())
    return {s: (t / norm) / (hours[s] / total) for s, t in tempered.items()}
