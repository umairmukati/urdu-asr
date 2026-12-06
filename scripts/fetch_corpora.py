#!/usr/bin/env python3
"""Download the public Urdu speech corpora that need no login, as 16 kHz mono Opus + a manifest.

  python scripts/fetch_corpora.py kathbath            # 79 h read speech, Indian speakers (CC0)
  python scripts/fetch_corpora.py cv23                # Common Voice 23.0 Urdu, 78 h validated (CC0)
  python scripts/fetch_corpora.py indicvoices [--versions 4,6,1,2,5,3]   # ~500 h, mostly spontaneous (CC-BY-4.0)
  python scripts/fetch_corpora.py urduspeech          # 144 h Pakistani YouTube/TV, code-switched
  python scripts/fetch_corpora.py evalsets            # held-out test sets only
  python scripts/fetch_corpora.py noise               # recorded noise for training (MUSAN noise, DEMAND)
  python scripts/fetch_corpora.py probes              # speech-free clips and English speech, for testing only

Every command writes ``data/raw/<name>/manifest.jsonl`` (raw transcripts; ``prepare_data.py --manifest``
cleans and splits them). Audio is streamed and re-encoded on the fly (32 kbps Opus, ~14 MB per hour)
because the originals do not fit on a normal disk: IndicVoices alone is 135 GB of 44.1 kHz WAV.
Sources, licences, overlaps and known defects of each corpus are documented in docs/RESEARCH.md.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

csv.field_size_limit(10**8)
KATHBATH = "https://objectstore.e2enetworks.net/indic-superb/kathbath/clean"
# Urdu is one contiguous block inside each all-language tar; these byte ranges cover it.
KATHBATH_RANGES = {"train": (7433596928, 11864335359), "valid": (300070912, 602398207),
                   "testunk": (179953152, 368590335)}
INDICVOICES = "https://iv-release.objectstore.e2enetworks.net/dmu_release/v{v}_Urdu_{split}.tgz"
CV23_URL = "https://huggingface.co/datasets/zhu-han/commonvoice_v23/resolve/main/mcv-scripted-ur-v23.0.tar.gz"
HF = "https://huggingface.co/datasets/{repo}/resolve/main/{path}"
OPUS = ["-ac", "1", "-ar", "16000", "-c:a", "libopus", "-b:a", "32k"]


def ffmpeg(args: list[str], stdin: bytes | None = None) -> bool:
    r = subprocess.run(["ffmpeg", "-v", "error", *(["-nostdin"] if stdin is None else []), "-y", *args],
                       input=stdin, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return r.returncode == 0


def curl_stream(url: str, byte_range: tuple[int, int] | None = None) -> subprocess.Popen:
    cmd = ["curl", "-sL", "--retry", "5", "--retry-delay", "5", url]
    if byte_range:
        cmd += ["-r", f"{byte_range[0]}-{byte_range[1]}"]
    return subprocess.Popen(cmd, stdout=subprocess.PIPE, bufsize=1 << 20)


class Manifest:
    """Append-only manifest that survives interruption (rows already written are skipped)."""

    def __init__(self, path: Path):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        self.seen = set()
        if path.exists():
            with open(path, encoding="utf-8") as f:
                self.seen = {json.loads(line)["audio"] for line in f if line.strip()}
        self.f = open(path, "a", encoding="utf-8")
        self.lock = threading.Lock()

    def add(self, row: dict) -> None:
        with self.lock:
            if row["audio"] not in self.seen:
                self.seen.add(row["audio"])
                self.f.write(json.dumps(row, ensure_ascii=False) + "\n")
                self.f.flush()


def probe_duration(path: Path) -> float:
    import soundfile as sf

    info = sf.info(str(path))
    return round(info.frames / info.samplerate, 3)


# ------------------------------------------------------------------------------- Kathbath
def fetch_kathbath(out: Path, jobs: int) -> None:
    root = out / "kathbath"
    man = Manifest(root / "manifest.jsonl")
    texts: dict[str, dict[str, str]] = {}
    proc = curl_stream(f"{KATHBATH}/transcripts_n2w.tar")
    with tarfile.open(fileobj=proc.stdout, mode="r|") as tf:
        for m in tf:
            if "/urdu/" in m.name and m.name.endswith("transcription_n2w.txt"):
                split = m.name.split("/urdu/")[1].split("/")[0]
                lines = tf.extractfile(m).read().decode("utf-8").splitlines()
                texts[split] = dict(line.split("\t", 1) for line in lines if "\t" in line)
    proc.wait()
    print({k: len(v) for k, v in texts.items()}, flush=True)
    names = {"train": ("train", "train"), "valid": ("valid", "validation"), "testunk": ("test", "test")}
    with tempfile.TemporaryDirectory(dir=root) as tmp, ThreadPoolExecutor(jobs) as pool:
        for tar_name, (kb_split, split) in names.items():
            table = texts.get(kb_split) or texts.get(tar_name) or {}
            proc = curl_stream(f"{KATHBATH}/{tar_name}_audio.tar", KATHBATH_RANGES[tar_name])
            n = 0
            sem = threading.Semaphore(jobs * 4)

            def work(src: Path, dst: Path, text: str, split=split, sem=sem) -> None:
                try:
                    if dst.exists() or ffmpeg(["-i", str(src), *OPUS, str(dst)]):
                        spk = dst.stem.split("-")[1] if dst.stem.count("-") >= 2 else ""
                        man.add({"audio": str(dst.resolve()), "text": text, "source": "kathbath", "split": split,
                                 "license": "CC0-1.0", "speaker": f"kb-{spk}", "duration": probe_duration(dst)})
                finally:
                    src.unlink(missing_ok=True)
                    sem.release()

            try:
                with tarfile.open(fileobj=proc.stdout, mode="r|") as tf:
                    for m in tf:
                        if not (m.isfile() and "/urdu/" in m.name and m.name.endswith(".m4a")):
                            continue
                        base = Path(m.name).name
                        text = table.get(base) or table.get(Path(base).stem)
                        if not text:
                            continue
                        dst = root / split / (Path(base).stem + ".opus")
                        dst.parent.mkdir(parents=True, exist_ok=True)
                        src = Path(tmp) / base
                        src.write_bytes(tf.extractfile(m).read())
                        sem.acquire()
                        pool.submit(work, src, dst, text)
                        n += 1
                        if n % 5000 == 0:
                            print(f"kathbath {tar_name}: {n}", flush=True)
            except (tarfile.ReadError, EOFError):
                pass  # the byte range ends inside the next language's first file
            proc.kill()
            print(f"kathbath {tar_name}: {n} files", flush=True)


# --------------------------------------------------------------------------- Common Voice
def fetch_cv23(out: Path, jobs: int) -> None:
    """Official cv-corpus-23.0 Urdu tarball -> data/raw/cv23/ur/{clips/*.mp3,*.tsv} (mp3 kept as is).

    Only clips that can be used are unpacked: train/dev/test/validated, plus ``other`` (not yet
    validated) clips whose sentence and speaker are not in dev/test.
    """
    root = out / "cv23"
    root.mkdir(parents=True, exist_ok=True)
    tgz = root / "cv23-ur.tar.gz"
    if not (root / "ur" / "validated.tsv").exists() or not (root / ".done").exists():
        subprocess.run(["curl", "-L", "-C", "-", "--retry", "5", "-sS", "-o", str(tgz), CV23_URL], check=True)
        with tarfile.open(tgz, "r|gz") as tf:  # pass 1: tables
            for m in tf:
                if m.isfile() and m.name.endswith(".tsv"):
                    dst = root / "ur" / Path(m.name).name
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    dst.write_bytes(tf.extractfile(m).read())

        def rows(name: str) -> list[dict]:
            p = root / "ur" / name
            if not p.exists():
                return []
            with open(p, encoding="utf-8") as f:
                return list(csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE))

        held = rows("dev.tsv") + rows("test.tsv")
        held_spk = {r["client_id"] for r in held}
        held_sent = {r["sentence"].strip() for r in held}
        want = {r["path"] for name in ("train.tsv", "dev.tsv", "test.tsv", "validated.tsv") for r in rows(name)}
        want |= {r["path"] for r in rows("other.tsv")
                 if r["client_id"] not in held_spk and r["sentence"].strip() not in held_sent}
        print(f"cv23: unpacking {len(want)} clips", flush=True)
        (root / "ur" / "clips").mkdir(exist_ok=True)
        with tarfile.open(tgz, "r|gz") as tf:  # pass 2: clips
            for m in tf:
                name = Path(m.name).name
                if m.isfile() and name in want:
                    (root / "ur" / "clips" / name).write_bytes(tf.extractfile(m).read())
        tgz.unlink()
        (root / ".done").touch()
    print(f"cv23 ready: {root / 'ur'}  (use prepare_data.py --cv {root / 'ur'})", flush=True)


# ---------------------------------------------------------------------------- IndicVoices
_IV_TAG = re.compile(r"<[^>]*>")
_IV_GLOSS = re.compile(r"\s*\[([^\]]*)\]")


def iv_text(normalized: str) -> tuple[str, str]:
    """IndicVoices 'normalized' transcript -> (Urdu-script text, variant with English words in Latin).

    Noise/disfluency tags such as <breathing> are dropped. English words are written in Urdu script
    followed by a gloss: ``ڈش [dish]``. The first form drops the gloss; the second replaces the Urdu-
    script word by the gloss, for experiments with Latin-script English.
    """
    t = _IV_TAG.sub(" ", normalized)
    native = " ".join(_IV_GLOSS.sub("", t).split())
    latin = " ".join(re.sub(r"\S+\s*\[([^\]]*)\]", r"\1", t).split())
    return native, latin


def fetch_indicvoices(out: Path, jobs: int, versions: list[int], splits: list[str]) -> None:
    root = out / "indicvoices"
    man = Manifest(root / "manifest.jsonl")
    for v in versions:
        for split in splits:
            done = root / f".done_v{v}_{split}"
            if done.exists():
                continue
            proc = curl_stream(INDICVOICES.format(v=v, split=split))
            pending: dict[str, dict] = {}
            sem = threading.Semaphore(jobs * 3)
            n_rec = n_seg = 0

            def work(rec: str, wav: Path, meta: dict, v=v, split=split) -> None:
                try:
                    segs, args = [], ["-i", str(wav)]
                    for i, seg in enumerate(meta.get("normalized") or []):
                        start, end = float(seg["start"]), float(seg["end"])
                        native, latin = iv_text(seg.get("text", ""))
                        if not native or not 0.3 <= end - start <= 30.0:
                            continue
                        dst = root / f"v{v}" / split / f"{rec}_{i:03d}.opus"
                        segs.append((i, start, end, native, latin, dst))
                        if not dst.exists():
                            args += ["-ss", f"{max(start - 0.05, 0):.3f}", "-to", f"{end + 0.05:.3f}", *OPUS, str(dst)]
                    if len(args) > 2 and not ffmpeg(args):
                        return
                    for i, start, end, native, latin, dst in segs:
                        if dst.exists():
                            extra = {"scenario": meta.get("scenario", ""), "state": meta.get("state", ""),
                                     "district": meta.get("district", ""), "gender": meta.get("gender", "")}
                            if latin != native:
                                extra["text_latin"] = latin
                            # 'validation' recordings are split later into dev and test by recording id
                            man.add({"audio": str(dst.resolve()), "text": native, "source": "indicvoices",
                                     "split": "train" if split == "train" else "validation",
                                     "license": "CC-BY-4.0", "speaker": f"iv-{meta.get('speaker_id', rec)}",
                                     "duration": round(end - start + 0.1, 3), "rec": rec, "seg": i,
                                     "start": round(start, 3), "extra": extra})
                finally:
                    wav.unlink(missing_ok=True)
                    sem.release()

            (root / f"v{v}" / split).mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=root) as tmp, ThreadPoolExecutor(jobs) as pool:
                try:
                    with tarfile.open(fileobj=proc.stdout, mode="r|gz") as tf:
                        for m in tf:
                            if not m.isfile() or not m.name.endswith((".wav", ".json")):
                                continue
                            rec = Path(m.name).stem
                            slot = pending.setdefault(rec, {})
                            if m.name.endswith(".json"):
                                slot["meta"] = json.loads(tf.extractfile(m).read().decode("utf-8"))
                            else:
                                slot["wav"] = Path(tmp) / f"{rec}.wav"
                                with open(slot["wav"], "wb") as f:
                                    src = tf.extractfile(m)
                                    while chunk := src.read(1 << 20):
                                        f.write(chunk)
                            if len(slot) == 2:
                                del pending[rec]
                                sem.acquire()
                                pool.submit(work, rec, slot["wav"], slot["meta"])
                                n_rec += 1
                                n_seg += len(slot["meta"].get("normalized") or [])
                                if n_rec % 500 == 0:
                                    print(f"indicvoices v{v} {split}: {n_rec} recordings, {n_seg} segments", flush=True)
                    ok = proc.wait() == 0
                except (tarfile.ReadError, EOFError) as e:
                    ok = False
                    print(f"indicvoices v{v} {split}: stream broke ({e}); rerun to finish", flush=True)
            print(f"indicvoices v{v} {split}: {n_rec} recordings, {n_seg} segments, complete={ok}", flush=True)
            if ok:
                done.touch()


# ----------------------------------------------------------------------------- UrduSpeech
class RateLimiter:
    def __init__(self, per_second: float):
        self.gap, self.next, self.lock = 1.0 / per_second, 0.0, threading.Lock()

    def wait(self) -> None:
        with self.lock:
            now = time.time()
            self.next = max(self.next, now) + self.gap
            delay = self.next - self.gap - now
        if delay > 0:
            time.sleep(delay)


def http_get(url: str, limiter: RateLimiter | None = None, tries: int = 6) -> bytes:
    for attempt in range(tries):
        if limiter:
            limiter.wait()
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "python-fetch"})
            with urllib.request.urlopen(req, timeout=120) as r:
                return r.read()
        except Exception as e:  # 429 / transient network errors
            code = getattr(e, "code", None)
            if code in (401, 403, 404):
                raise
            time.sleep(min(300, 20 * (attempt + 1)) if code == 429 else 3 * (attempt + 1))
    raise RuntimeError(f"failed: {url}")


_DEVANAGARI = re.compile("[ऀ-ॿ]")


def fetch_urduspeech(out: Path, jobs: int, subsets: list[str], rate: float) -> None:
    """ASLP-lab/UrduSpeech corpus (not its benchmark). 73k loose 44.1 kHz WAVs, 100 GB -> ~2 GB Opus.

    Transcripts were produced by Gemini 2.5 Pro, not by people. Rows whose transcript contains
    Devanagari (a known failure of that labelling) or that are longer than 30 s are skipped.
    """
    from huggingface_hub import HfApi

    repo = "ASLP-lab/UrduSpeech"
    root = out / "urduspeech"
    man = Manifest(root / "manifest.jsonl")
    files = set(HfApi().list_repo_files(repo, repo_type="dataset"))
    limiter = RateLimiter(rate)
    tables = sorted(f for f in files if f.startswith("corpus/") and f.endswith("_final_transcription.jsonl")
                    and f.split("/")[1] in subsets)
    todo = []
    for table in tables:
        folder = table.rsplit("/", 1)[0]
        subset, length, category = table.split("/")[1:4]
        for line in http_get(HF.format(repo=repo, path=table), limiter).decode("utf-8").splitlines():
            try:
                d = json.loads(line)
            except json.JSONDecodeError:
                continue
            text, dur = d.get("Transcription") or "", float(d.get("Duration_seconds") or 0)
            wav = f"{folder}/audio/{d.get('Audio_Clip')}"
            if not text or _DEVANAGARI.search(text) or not 0.4 <= dur <= 30.0 or wav not in files:
                continue
            dst = root / subset / length / category / (Path(wav).stem + ".opus")
            todo.append((wav, dst, {"audio": str(dst.resolve()), "text": text, "source": "urduspeech",
                                    "split": "train", "license": "CC-BY-4.0", "duration": dur,
                                    "speaker": f"us-{category}-{d.get('Speaker_id', '')}",
                                    "lang": "en" if subset == "US-EngPk" else "ur",
                                    "extra": {"subset": subset, "category": category,
                                              "confidence": d.get("Confidence_score")}}))
    print(f"urduspeech: {len(todo)} clips, {sum(t[2]['duration'] for t in todo) / 3600:.1f} h to fetch", flush=True)
    counter = {"n": 0}

    def work(item) -> None:
        wav, dst, row = item
        try:
            if not dst.exists():
                dst.parent.mkdir(parents=True, exist_ok=True)
                data = http_get(HF.format(repo=repo, path=wav), limiter)
                tmp = dst.with_suffix(".tmp.opus")
                if not ffmpeg(["-i", "pipe:0", *OPUS, "-f", "opus", str(tmp)], stdin=data):
                    tmp.unlink(missing_ok=True)
                    return
                tmp.rename(dst)
            man.add(row)
        except Exception as e:
            print(f"urduspeech: {wav}: {e}", flush=True)
        counter["n"] += 1
        if counter["n"] % 2000 == 0:
            print(f"urduspeech: {counter['n']}/{len(todo)}", flush=True)

    with ThreadPoolExecutor(jobs) as pool:
        list(pool.map(work, todo))
    print(f"urduspeech: done, {len(man.seen)} clips in manifest", flush=True)


# ------------------------------------------------------------------------------ eval sets
def _parquet_rows(repo: str, pattern: str):
    import pyarrow.parquet as pq
    from huggingface_hub import HfApi, hf_hub_download

    for path in sorted(f for f in HfApi().list_repo_files(repo, repo_type="dataset") if re.fullmatch(pattern, f)):
        table = pq.ParquetFile(hf_hub_download(repo, path, repo_type="dataset"))
        for batch in table.iter_batches(batch_size=64):
            yield from batch.to_pylist()


def fetch_evalsets(out: Path, jobs: int) -> None:
    """Held-out test sets that are never trained on (see docs/RESEARCH.md for what each one measures)."""
    specs = [
        # name, repo, file pattern, text column, licence
        ("urduspeech_std", "meetkai/urdu-asr-eval", r"urduspeech_std/test-.*\.parquet", "transcription", "CC-BY-4.0"),
        ("urduspeech_cs", "meetkai/urdu-asr-eval", r"urduspeech_cs/test-.*\.parquet", "transcription", "CC-BY-4.0"),
        ("svq", "meetkai/urdu-asr-eval", r"svq_ur_pk/test-.*\.parquet", "transcription", "CC-BY-4.0"),
        ("csalt", "urdu-asr/csalt-voice", r".*\.parquet", "raw_transcription", "unknown (evaluation only)"),
    ]
    for name, repo, pattern, text_col, lic in specs:
        root = out / "eval" / name
        if (root / ".done").exists():
            continue
        man = Manifest(root / "manifest.jsonl")
        n = 0
        for ex in _parquet_rows(repo, pattern):
            audio = ex.get("audio") or {}
            data = audio.get("bytes")
            if not data or not ex.get(text_col):
                continue
            dst = root / f"{n:06d}.flac"
            if not dst.exists():
                dst.parent.mkdir(parents=True, exist_ok=True)
                if not ffmpeg(["-i", "pipe:0", "-ac", "1", "-ar", "16000", "-f", "flac", str(dst)], stdin=data):
                    continue
            man.add({"audio": str(dst.resolve()), "text": ex[text_col], "source": name, "split": "test",
                     "license": lic, "speaker": str(ex.get("speaker_id", name)), "duration": probe_duration(dst)})
            n += 1
        (root / ".done").touch()
        print(f"evalset {name}: {n} utterances", flush=True)


# ------------------------------------------------------------------------- noise and probes
MUSAN_URL = "https://www.openslr.org/resources/17/musan.tar.gz"
DEMAND_URL = "https://zenodo.org/records/1227121/files/{env}_16k.zip"
# DEMAND environments without intelligible speech: these recordings also become speech-free
# training windows, so cafeterias, stations and meetings are left out.
DEMAND_ENVS = ["DKITCHEN", "DLIVING", "DWASHING", "NFIELD", "NPARK", "NRIVER", "OHALLWAY", "OOFFICE",
               "STRAFFIC", "TCAR"]
ESC50_URL = "https://github.com/karoldvl/ESC-50/archive/master.zip"


def fetch_noise(out: Path) -> None:
    """Recorded noise for training (``train.py --noise-dir data/raw/noise``): MUSAN is CC BY 4.0, DEMAND is
    CC BY-SA 3.0 (zenodo.org/records/1227121) and has to be credited with that licence in a model card.

    MUSAN's ``noise`` folder (about 6 h of sound effects and ambiences) is read out of the 11 GB
    archive as a stream, so the music and speech parts never touch the disk. From DEMAND one
    microphone channel of each speech-free environment is kept.
    """
    root = out / "noise"
    musan = root / "musan"
    if not (musan / ".done").exists():
        musan.mkdir(parents=True, exist_ok=True)
        proc = curl_stream(MUSAN_URL)
        n, seen = 0, False
        with tarfile.open(fileobj=proc.stdout, mode="r|gz") as tf:
            for m in tf:
                is_noise = "/noise/" in m.name
                if seen and not is_noise and m.isfile():
                    break  # the noise folder is one contiguous block; nothing after it is needed
                if is_noise and m.isfile() and m.name.endswith(".wav"):
                    seen = True
                    (musan / Path(m.name).name).write_bytes(tf.extractfile(m).read())
                    n += 1
        proc.kill()
        if n:
            (musan / ".done").touch()
        print(f"MUSAN noise: {n} files", flush=True)
    demand = root / "demand"
    demand.mkdir(parents=True, exist_ok=True)
    for env in DEMAND_ENVS:
        dst = demand / f"{env}.wav"
        if dst.exists():
            continue
        import io
        import zipfile

        try:
            with zipfile.ZipFile(io.BytesIO(http_get(DEMAND_URL.format(env=env)))) as z:
                dst.write_bytes(z.read(next(x for x in z.namelist() if x.endswith("ch01.wav"))))
            print(f"DEMAND {env}", flush=True)
        except Exception as e:  # noqa: BLE001 - one missing environment must not stop the rest
            print(f"DEMAND {env} failed: {e!r}", flush=True)


def fetch_probes(out: Path) -> None:
    """Test-only material that is not part of the frozen benchmark (see scripts/probes.py).

    * ``nonspeech``: the 2,000 ESC-50 environmental sound clips (CC BY-NC, evaluation only) plus
      generated silence. A dictation model should write nothing for any of them.
    * ``english``: FLEURS en_us test, to see how much English a fine-tuned model has kept.
    """
    import io
    import zipfile

    import numpy as np
    import soundfile as sf
    from huggingface_hub import hf_hub_download

    root = out / "probes"
    man_path = root / "nonspeech" / "manifest.jsonl"
    if not (root / "nonspeech" / ".done").exists():
        man = Manifest(man_path)
        with zipfile.ZipFile(io.BytesIO(http_get(ESC50_URL))) as z:
            meta = next(x for x in z.namelist() if x.endswith("meta/esc50.csv"))
            cats = {r["filename"]: r["category"] for r in csv.DictReader(io.StringIO(z.read(meta).decode()))}
            for name in sorted(x for x in z.namelist() if "/audio/" in x and x.endswith(".wav")):
                dst = root / "nonspeech" / (Path(name).stem + ".flac")
                if not dst.exists():
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    if not ffmpeg(["-i", "pipe:0", "-ac", "1", "-ar", "16000", "-f", "flac", str(dst)],
                                  stdin=z.read(name)):
                        continue
                man.add({"audio": str(dst.resolve()), "text": "", "source": "esc50", "split": "test",
                         "license": "CC-BY-NC-3.0 (evaluation only)", "duration": probe_duration(dst),
                         "extra": {"category": cats.get(Path(name).name, "")}})
        rng = np.random.default_rng(0)
        for i in range(200):  # digital silence and faint hiss, 2-30 s
            dst = root / "nonspeech" / f"silence_{i:03d}.flac"
            n = int(rng.uniform(2, 30) * 16000)
            wav = np.zeros(n, dtype=np.float32) if i % 2 == 0 else \
                (rng.standard_normal(n) * 10 ** (rng.uniform(-70, -45) / 20)).astype(np.float32)
            sf.write(dst, wav, 16000)
            man.add({"audio": str(dst.resolve()), "text": "", "source": "silence", "split": "test",
                     "license": "generated", "duration": round(n / 16000, 3),
                     "extra": {"category": "silence" if i % 2 == 0 else "hiss"}})
        (root / "nonspeech" / ".done").touch()
    if not (root / "english" / ".done").exists():
        man = Manifest(root / "english" / "manifest.jsonl")
        tsv = hf_hub_download("google/fleurs", "data/en_us/test.tsv", repo_type="dataset")
        tgz = hf_hub_download("google/fleurs", "data/en_us/audio/test.tar.gz", repo_type="dataset")
        audio_dir = root / "english" / "audio"
        if not audio_dir.exists():
            audio_dir.mkdir(parents=True)
            with tarfile.open(tgz) as tf:
                tf.extractall(audio_dir, filter="data")
        index = {p.name: p for p in audio_dir.rglob("*.wav")}
        with open(tsv, encoding="utf-8") as f:
            for row in csv.reader(f, delimiter="\t", quoting=csv.QUOTE_NONE):
                if row[1] in index:
                    man.add({"audio": str(index[row[1]].resolve()), "text": row[2], "source": "fleurs_en",
                             "split": "test", "license": "CC-BY-4.0", "duration": int(row[5]) / 16000.0})
        (root / "english" / ".done").touch()
    for name in ("nonspeech", "english"):
        with open(root / name / "manifest.jsonl", encoding="utf-8") as f:
            print(f"probe {name}: {sum(1 for _ in f)} clips", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("corpus", choices=["kathbath", "cv23", "indicvoices", "urduspeech", "evalsets", "noise", "probes"])
    ap.add_argument("--out", default="data/raw")
    ap.add_argument("--jobs", type=int, default=min(16, os.cpu_count() or 4))
    ap.add_argument("--versions", default="4,6,1,2,5,3", help="IndicVoices release parts, smallest first")
    ap.add_argument("--splits", default="valid,train", help="IndicVoices splits to fetch")
    ap.add_argument("--subsets", default="US-Std,US-CS,US-EngPk", help="UrduSpeech subsets")
    ap.add_argument("--rate", type=float, default=8.0, help="UrduSpeech requests per second (anonymous HF limit ~10)")
    args = ap.parse_args()
    out = Path(args.out)
    if args.corpus == "kathbath":
        fetch_kathbath(out, args.jobs)
    elif args.corpus == "cv23":
        fetch_cv23(out, args.jobs)
    elif args.corpus == "indicvoices":
        fetch_indicvoices(out, args.jobs, [int(v) for v in args.versions.split(",")], args.splits.split(","))
    elif args.corpus == "urduspeech":
        fetch_urduspeech(out, args.jobs, args.subsets.split(","), args.rate)
    elif args.corpus == "noise":
        fetch_noise(out)
    elif args.corpus == "probes":
        fetch_probes(out)
    else:
        fetch_evalsets(out, args.jobs)


if __name__ == "__main__":
    sys.exit(main())
