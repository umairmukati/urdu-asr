"""Training examples in Whisper's native format: full 30 s windows with timestamp tokens.

Why this exists. Whisper always encodes a 30 s window. The corpora here are short read sentences
(Common Voice ~5 s, FLEURS ~10 s), so one-utterance-per-window training

* wastes most of every forward pass on padding, and
* teaches the model only ``<|notimestamps|>`` short clips. whisper.cpp (and therefore Handy)
  decodes with timestamp tokens ON and walks through long audio using the timestamps the model
  predicts; a model fine-tuned without them degrades exactly where dictation needs it - audio
  longer than a sentence.

So several utterances are concatenated into one window and the target is written the way Whisper
was pre-trained:

    <|startoftranscript|><|ur|><|transcribe|><|0.00|> first sentence<|4.30|><|4.56|> second<|9.10|><|endoftext|>

or, for a share of the examples, the plain form used for short dictation:

    <|startoftranscript|><|ur|><|transcribe|><|notimestamps|> first sentence second<|endoftext|>

Some windows are left as single utterances so short-utterance accuracy is kept.
"""
from __future__ import annotations

import pickle
import random
from dataclasses import dataclass

import numpy as np

from .audio import SR, augment_window, load_audio, noise_only, speed_perturb

WINDOW_S = 30.0
TIME_PRECISION = 0.02  # seconds per timestamp token step
MAX_INITIAL_TIMESTAMP_S = 1.0


@dataclass
class PackConfig:
    p_single: float = 0.3        # share of windows that hold exactly one utterance
    p_timestamps: float = 0.5    # share of windows whose target carries timestamp tokens
    min_fill_s: float = 12.0     # multi-utterance windows are filled to U(min_fill_s, max_fill_s)
    max_fill_s: float = 29.0     # raw seconds (a window too full to slow down is not slowed)
    lookahead: int = 40          # candidates examined when filling a window
    max_gap_s: float = 0.5       # random silence between utterances
    max_label_tokens: int = 440  # Whisper's decoder context is 448
    p_augment: float = 0.5
    p_edge_silence: float = 0.5  # single-utterance windows: random silence before/after the speech.
    max_edge_silence_s: float = 2.0  # (people pause before they start dictating; read corpora do not)
    nospeech_share: float = 0.01  # extra windows of noise/silence whose target is <|nospeech|>
    p_cut_tail: float = 0.0      # share of windows filled to 30 s whose last utterance is cut off by the
                                 # window edge; its label is the start timestamp alone, as in Whisper's
                                 # own training, so the engine resumes at that point in a long recording
    speed: tuple = (0.9, 1.0, 1.1)


def make_groups(rows: list[dict], token_lens: list[int], cfg: PackConfig, epochs: int, seed: int) -> list[list[int]]:
    """Plan every window of every epoch up front: a list of lists of row indices.

    Utterances are only packed with others of the same source, so a window stays in one recording
    condition and one transcript convention. Each epoch is planned with a different shuffle, so the
    same utterance meets different neighbours every time. An empty group is a no-speech window.
    """
    by_source: dict[str, list[int]] = {}
    for i, r in enumerate(rows):
        by_source.setdefault(f'{r.get("source", "")}/{r.get("lang", "")}', []).append(i)
    out: list[list[int]] = []
    for epoch in range(epochs):
        rng = random.Random(seed * 1000 + epoch)
        epoch_groups: list[list[int]] = []
        for src in sorted(by_source):
            pool = _shuffled_pool(rows, by_source[src], rng)
            while pool:
                first = pool.pop()
                cur, cur_s, cur_tok = [first], float(rows[first]["duration"]), token_lens[first] + 2
                if rng.random() >= cfg.p_single:
                    target = rng.uniform(cfg.min_fill_s, cfg.max_fill_s)
                    # First fit over the next few candidates, so long utterances (FLEURS ~12 s)
                    # still get a partner instead of ending the window early.
                    j, scanned = len(pool) - 1, 0
                    while j >= 0 and scanned < cfg.lookahead and cur_s < target - 1.0:
                        d = float(rows[pool[j]]["duration"]) + cfg.max_gap_s / 2
                        t = token_lens[pool[j]] + 2  # +2 timestamp tokens
                        same_rec = rows[pool[j]].get("rec") and rows[pool[j]].get("rec") == rows[cur[-1]].get("rec")
                        if cur_s + d <= target and cur_tok + t <= cfg.max_label_tokens:
                            cur.append(pool.pop(j))
                            cur_s += d
                            cur_tok += t
                        elif same_rec:
                            break  # never skip over the next segment of a recording
                        j -= 1
                        scanned += 1
                epoch_groups.append(cur)
        epoch_groups += [[] for _ in range(int(round(cfg.nospeech_share * len(epoch_groups))))]
        rng.shuffle(epoch_groups)
        out += epoch_groups
    return out


def _shuffled_pool(rows: list[dict], idx: list[int], rng: random.Random) -> list[int]:
    """Shuffle utterances, but keep the segments of one recording together and in order.

    Corpora cut from long recordings (IndicVoices) carry ``rec``/``seg``. Their windows are then
    filled with consecutive segments of the same recording - one speaker, one room, a transcript
    that continues - which is what a real long dictation looks like. The pool is consumed from
    its end, so each recording is stored reversed.
    """
    by_rec: dict[str, list[int]] = {}
    loose: list[list[int]] = []
    for i in idx:
        rec = rows[i].get("rec")
        if rec:
            by_rec.setdefault(rec, []).append(i)
        else:
            loose.append([i])
    blocks = loose + [sorted(v, key=lambda i: rows[i].get("seg", 0), reverse=True) for v in by_rec.values()]
    rng.shuffle(blocks)
    return [i for block in blocks for i in block]


class RowStore:
    """Manifest rows kept as one block of bytes, read like a list of dicts.

    A dataloader worker is a fork of the trainer and shares its memory until one of them writes to
    it. Reading a Python object writes its reference count, so with a plain list of dicts every
    worker ends up with its own copy of the whole manifest (about 0.5 GB each for 365,000 rows,
    growing through the run). A numpy block is read without being written to and stays shared.
    A row repeated by upsampling is stored once.
    """

    def __init__(self, rows: list[dict]):
        first: dict[int, int] = {}
        blobs: list[bytes] = []
        index = np.empty(len(rows), dtype=np.int64)
        for j, r in enumerate(rows):
            k = first.get(id(r))
            if k is None:
                k = first[id(r)] = len(blobs)
                blobs.append(pickle.dumps(r, protocol=pickle.HIGHEST_PROTOCOL))
            index[j] = k
        self.index = index
        self.offsets = np.zeros(len(blobs) + 1, dtype=np.int64)
        np.cumsum([len(b) for b in blobs], out=self.offsets[1:])
        self.blob = np.frombuffer(b"".join(blobs), dtype=np.uint8)

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, j: int) -> dict:
        k = self.index[j]
        return pickle.loads(self.blob[self.offsets[k]:self.offsets[k + 1]].data)


class GroupStore:
    """Planned windows (lists of row numbers) as two numpy arrays, for the same reason as RowStore."""

    def __init__(self, groups: list[list[int]]):
        self.offsets = np.zeros(len(groups) + 1, dtype=np.int64)
        np.cumsum([len(g) for g in groups], out=self.offsets[1:])
        self.flat = np.fromiter((j for g in groups for j in g), dtype=np.int64, count=int(self.offsets[-1]))

    def __len__(self) -> int:
        return len(self.offsets) - 1

    def __getitem__(self, i: int) -> list[int]:
        return self.flat[self.offsets[i]:self.offsets[i + 1]].tolist()


class PackedSpeechDataset:
    """Map-style dataset over planned windows. ``train=False`` gives plain single utterances."""

    def __init__(self, rows: list[dict], groups: list[list[int]], processor, cfg: PackConfig,
                 train: bool, language: str = "ur", noise_files: list[str] | None = None):
        self.proc, self.cfg, self.train = processor, cfg, train
        self.groups = GroupStore(groups)
        tok = processor.tokenizer
        self.sot = tok.convert_tokens_to_ids("<|startoftranscript|>")
        self.default_lang = language
        self.lang_ids = {code: tok.convert_tokens_to_ids(f"<|{code}|>") for code in (language, "en", "hi")}
        self.task = tok.convert_tokens_to_ids("<|transcribe|>")
        self.notimestamps = tok.convert_tokens_to_ids("<|notimestamps|>")
        self.ts0 = tok.convert_tokens_to_ids("<|0.00|>")
        self.eot = tok.eos_token_id
        self.nospeech = tok.convert_tokens_to_ids("<|nospeech|>")
        assert self.ts0 == self.notimestamps + 1, "unexpected Whisper vocabulary layout"
        self.noise_files = noise_files or []
        by_source: dict[str, list[int]] = {}
        if train and cfg.p_cut_tail > 0:
            for j, r in enumerate(rows):
                by_source.setdefault(f'{r.get("source", "")}/{r.get("lang", "")}', []).append(j)
        self.by_source = {k: np.asarray(v, dtype=np.int64) for k, v in by_source.items()}
        self.rows = RowStore(rows)

    def __len__(self) -> int:
        return len(self.groups)

    def _lang(self, row: dict) -> int:
        return self.lang_ids.get(row.get("lang") or self.default_lang, self.lang_ids[self.default_lang])

    def _text_ids(self, text: str) -> list[int]:
        # Whisper's own transcripts start every segment with a space.
        return self.proc.tokenizer.encode(" " + text.strip(), add_special_tokens=False)

    def _ts(self, seconds: float) -> int:
        return self.ts0 + int(round(min(max(seconds, 0.0), WINDOW_S) / TIME_PRECISION))

    def __getitem__(self, i: int) -> dict:
        # One unreadable file must not end a run that takes half a day: the window is rebuilt
        # without it, and if nothing is left another window is used instead.
        for attempt in range(8):
            try:
                return self._build((i + attempt * 7919) % len(self.groups))
            except Exception as e:  # noqa: BLE001 - audio decoding errors come in many types
                print(f"warning: window {i} failed ({type(e).__name__}: {e!r}); using another", flush=True)
        raise RuntimeError(f"8 consecutive training windows failed, starting at {i}")

    def _load(self, row: dict) -> np.ndarray | None:
        try:
            wav = load_audio(row["audio"])
            return wav if len(wav) >= SR // 10 else None
        except Exception as e:  # noqa: BLE001
            print(f"warning: unreadable audio skipped: {row['audio']} ({type(e).__name__})", flush=True)
            return None

    def _build(self, i: int) -> dict:
        import torch

        cfg, group = self.cfg, self.groups[i]
        if not self.train:
            r = self.rows[group[0]]
            wav = load_audio(r["audio"])
            labels = [self.sot, self._lang(r), self.task, self.notimestamps, *self._text_ids(r["text"]), self.eot]
            return self._features(wav, labels)

        # torch gives every dataloader worker (and every epoch) a different initial seed.
        rng = random.Random(torch.initial_seed() * 1_000_003 + i)
        if not group:
            # Noise or silence only. Whisper marks these with <|nospeech|> in the language slot;
            # whisper.cpp reads that token's probability to skip silent stretches. Fine-tuning
            # without such examples erodes it and the model starts inventing text on silence.
            n = int(rng.uniform(1.0, WINDOW_S) * SR)
            wav = np.zeros(n, dtype=np.float32)
            if rng.random() < 0.9:
                wav = noise_only(n, rng, self.noise_files)
            return self._features(wav, [self.sot, self.nospeech, self.eot])
        do_aug = rng.random() < cfg.p_augment
        speed = rng.choice(cfg.speed) if do_aug else 1.0
        if speed < 1.0 and sum(float(self.rows[j]["duration"]) for j in group) / speed > WINDOW_S - 0.5:
            speed = 1.0  # slowing down would push audio (but not its label) past the 30 s window
        pieces, spans, pos = [], [], 0
        k = 0
        for j in group:
            r = self.rows[j]
            wav = self._load(r)
            if wav is None:
                continue
            if speed != 1.0:
                wav = speed_perturb(wav, speed)
            if do_aug:  # per-utterance level, as if different takes
                wav = wav * (10 ** (rng.uniform(-6, 3) / 20))
            if k:
                gap = int(rng.uniform(0, cfg.max_gap_s) * SR)
                pieces.append(np.zeros(gap, dtype=np.float32))
                pos += gap
            if (pos + len(wav)) / SR > WINDOW_S and k:
                break  # would not fit after speed change; keep what we have
            pieces.append(wav)
            spans.append((pos / SR, (pos + len(wav)) / SR, r["text"]))
            pos += len(wav)
            k += 1
        if not spans:
            raise ValueError("no readable audio in this window")
        cut_start = None
        if cfg.p_cut_tail > 0 and rng.random() < cfg.p_cut_tail:
            # A long recording is decoded window by window, and a window usually ends in the middle
            # of a sentence. Keep adding utterances of the same corpus until one crosses the 30 s
            # edge; that one is heard only in part and labelled with its start time alone.
            first = self.rows[group[0]]
            pool = self.by_source[f'{first.get("source", "")}/{first.get("lang", "")}']
            n_tok = sum(len(self._text_ids(t)) + 2 for _, _, t in spans)
            for _ in range(12):
                r = self.rows[pool[rng.randrange(len(pool))]]
                wav = self._load(r)
                if wav is None:
                    continue
                if speed != 1.0:
                    wav = speed_perturb(wav, speed)
                if do_aug:
                    wav = wav * (10 ** (rng.uniform(-6, 3) / 20))
                gap = int(rng.uniform(0, cfg.max_gap_s) * SR)
                start = pos + gap
                room = int(WINDOW_S * SR) - start
                if room < SR // 2:
                    break  # no space for a recognisable beginning; leave the window as it is
                pieces.append(np.zeros(gap, dtype=np.float32))
                if len(wav) > room + SR // 2:  # at least half a second is lost: a real cut
                    pieces.append(wav[:room])
                    cut_start, pos = start / SR, start + room
                    break
                if len(wav) > room or n_tok + len(self._text_ids(r["text"])) + 2 > cfg.max_label_tokens - 2:
                    pieces.pop()
                    continue  # ends too close to the edge to call either way, or the label is full
                pieces.append(wav)
                spans.append((start / SR, (start + len(wav)) / SR, r["text"]))
                n_tok += len(self._text_ids(r["text"])) + 2
                pos = start + len(wav)
        if cut_start is None and len(spans) == 1 and rng.random() < cfg.p_edge_silence:
            room = max(0.0, WINDOW_S - 0.2 - spans[0][1])
            # Decoders only allow a first timestamp up to 1.0 s (max_initial_timestamp), so the
            # speech never starts later than that in a training window.
            lead = int(min(rng.uniform(0, min(cfg.max_edge_silence_s, MAX_INITIAL_TIMESTAMP_S)), room) * SR)
            tail = int(min(rng.uniform(0, cfg.max_edge_silence_s), room - lead / SR) * SR)
            pieces = [np.zeros(lead, dtype=np.float32), pieces[0], np.zeros(tail, dtype=np.float32)]
            spans = [(spans[0][0] + lead / SR, spans[0][1] + lead / SR, spans[0][2])]
        wav = np.concatenate(pieces) if len(pieces) > 1 else pieces[0]
        if do_aug:
            wav = augment_window(wav, rng, self.noise_files)

        lang = self._lang(self.rows[group[0]])
        if cut_start is not None or rng.random() < cfg.p_timestamps:
            labels = [self.sot, lang, self.task]
            for start, end, text in spans:
                labels += [self._ts(start), *self._text_ids(text), self._ts(end)]
            if cut_start is not None:
                labels.append(self._ts(cut_start))
        else:
            labels = [self.sot, lang, self.task, self.notimestamps]
            for _, _, text in spans:
                labels += self._text_ids(text)
        labels = labels[:447] + [self.eot]
        return self._features(wav, labels)

    def _features(self, wav: np.ndarray, labels: list[int]) -> dict:
        out = self.proc.feature_extractor(wav, sampling_rate=SR, return_attention_mask=self.train)
        item = {"input_features": out.input_features[0], "labels": labels}
        if self.train:  # lets SpecAugment place its masks on the audio, not on the padding
            item["attention_mask"] = out.attention_mask[0]
        return item
