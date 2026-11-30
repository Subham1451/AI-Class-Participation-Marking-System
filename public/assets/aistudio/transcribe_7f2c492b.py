"""
Step 1 of the audio pipeline: speech-to-text (version 3).

Reads every file named session1_scene* in data/raw_audio, transcribes it with
Whisper (via faster-whisper) and writes two files in data/processed:
  session1_asr.csv    one row per segment (for reading)
  session1_words.csv  one row per WORD with start and end time

Version 3 adds two safety nets that came from the error analysis of version 2:
  1. GAP RECOVERY: Whisper sometimes skips short or quiet lines. We look for gaps
     longer than 1.5 s that still contain sound, and transcribe just those pieces
     again with less strict settings.
  2. HALLUCINATION FILTER: at the very end of a recording Whisper can invent text
     such as "Thank you for watching". Such lines are removed (and reported).

Run from the project folder:
    python src\\transcribe.py
Options (all optional):
    python src\\transcribe.py medium         slower, more accurate model
    python src\\transcribe.py small novad    switch the silence filter off
"""
import csv
import re
import sys
from pathlib import Path

import numpy as np
from faster_whisper import WhisperModel
from faster_whisper.audio import decode_audio

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw_audio"
OUT = ROOT / "data" / "processed"
EXTENSIONS = {".m4a", ".mp3", ".wav", ".aac", ".ogg", ".opus", ".mp4", ".flac"}
SR = 16000
GAP_MIN = 1.5          # seconds: gaps at least this long are checked for missed speech
SPEECH_ABOVE_FLOOR_DB = 12   # a frame counts as sound if this far above the noise floor
SPEECH_FRACTION = 0.25       # at least this share of the gap must contain sound
HALLUCINATIONS = {"thank you for watching", "thanks for watching", "thank you for listening",
                  "please subscribe", "bye", "thank you"}

# A plain-sentence hint of the class vocabulary (helps spell technical words).
VOCAB_HINT = ("A class discussion about decision trees, random forests, "
              "overfitting, clustering and k-means.")


def find_scene_files():
    return sorted(
        p for p in RAW.iterdir()
        if p.stem.lower().startswith("session1_scene") and p.suffix.lower() in EXTENSIONS
    )


def write_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8-sig") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def norm(text):
    return re.sub(r"[^a-z ]", "", text.lower()).strip()


def frame_db(audio):
    n = int(0.02 * SR)
    frames = audio[: len(audio) // n * n].reshape(-1, n)
    return 20 * np.log10(np.sqrt((frames ** 2).mean(1)) + 1e-9)


def find_gaps(words, total_seconds):
    gaps, prev_end = [], 0.0
    for w in sorted(words, key=lambda x: x["start"]):
        if w["start"] - prev_end >= GAP_MIN:
            gaps.append((prev_end, w["start"]))
        prev_end = max(prev_end, w["end"])
    if total_seconds - prev_end >= GAP_MIN:
        gaps.append((prev_end, total_seconds))
    return gaps


def has_sound(db, floor, start, end):
    a, b = int(start / 0.02), int(end / 0.02)
    chunk = db[a:b]
    if len(chunk) == 0:
        return False
    return float((chunk > floor + SPEECH_ABOVE_FLOOR_DB).mean()) >= SPEECH_FRACTION


def drop_hallucinations(segs, words, total_seconds, scene):
    """Remove stock phrases Whisper invents at the very end of a recording."""
    kept_segs = []
    for s in segs:
        if norm(s["text"]) in HALLUCINATIONS and s["start"] >= total_seconds - 3.0:
            print(f"  removed likely hallucination at {s['start']:.1f}s: \"{s['text']}\"")
            words[:] = [w for w in words if w["segment_id"] != s["segment_id"]]
        else:
            kept_segs.append(s)
    return kept_segs


def recover_gaps(model, audio, segs, words, scene, counter):
    """Re-transcribe gaps that contain sound but no words."""
    db = frame_db(audio)
    floor = float(np.percentile(db, 10))
    total = len(audio) / SR
    for gs, ge in find_gaps(words, total):
        if not has_sound(db, floor, gs, ge):
            continue
        piece = audio[int(gs * SR): int(ge * SR)]
        try:
            found, _ = model.transcribe(
                piece, language="en", beam_size=5, vad_filter=False,
                temperature=0.0, condition_on_previous_text=False,
                initial_prompt=VOCAB_HINT, word_timestamps=True,
                no_speech_threshold=None, log_prob_threshold=None,
            )
            found = list(found)
        except Exception as exc:  # recovery must never stop the main run
            print(f"  (gap {gs:.1f}-{ge:.1f}s could not be re-checked: {exc})")
            continue
        for s in found:
            text = s.text.strip()
            if not text:
                continue
            counter[0] += 1
            seg_id = f"rec_{counter[0]:03d}"
            note = "recovered" + (", low confidence" if s.avg_logprob < -1.0 else "")
            segs.append({"segment_id": seg_id, "scene": scene,
                         "start": round(gs + s.start, 2), "end": round(gs + s.end, 2),
                         "text": text, "avg_logprob": round(s.avg_logprob, 2),
                         "no_speech_prob": round(s.no_speech_prob, 2), "note": note})
            for w in (s.words or []):
                words.append({"scene": scene, "segment_id": seg_id, "word": w.word.strip(),
                              "start": round(gs + w.start, 2), "end": round(gs + w.end, 2),
                              "prob": round(w.probability, 2), "recovered": "yes"})
            print(f"  recovered [{gs + s.start:7.2f} - {gs + s.end:7.2f}] {text}  ({note})")


def main(model_size="small", use_vad=True):
    files = find_scene_files()
    if not files:
        sys.exit(f"No files named session1_scene* found in {RAW}")
    OUT.mkdir(parents=True, exist_ok=True)

    print(f"Loading Whisper model '{model_size}' (first run downloads it)...")
    model = WhisperModel(model_size, device="cpu", compute_type="int8")

    all_segs, all_words = [], []
    counter, n = [0], 0
    for f in files:
        print(f"\nTranscribing {f.name} ...")
        options = dict(language="en", beam_size=5, condition_on_previous_text=False,
                       initial_prompt=VOCAB_HINT, word_timestamps=True)
        if use_vad:
            options.update(vad_filter=True, vad_parameters=dict(
                threshold=0.3, min_silence_duration_ms=250,
                min_speech_duration_ms=100, speech_pad_ms=300))
        segments, _ = model.transcribe(str(f), **options)

        segs, words = [], []
        for s in segments:
            n += 1
            seg_id = f"seg_{n:03d}"
            segs.append({"segment_id": seg_id, "scene": f.stem,
                         "start": round(s.start, 2), "end": round(s.end, 2),
                         "text": s.text.strip(), "avg_logprob": round(s.avg_logprob, 2),
                         "no_speech_prob": round(s.no_speech_prob, 2), "note": ""})
            for w in (s.words or []):
                words.append({"scene": f.stem, "segment_id": seg_id, "word": w.word.strip(),
                              "start": round(w.start, 2), "end": round(w.end, 2),
                              "prob": round(w.probability, 2), "recovered": "no"})
            print(f"  [{s.start:7.2f} - {s.end:7.2f}] {s.text.strip()}")

        audio = decode_audio(str(f), sampling_rate=SR)
        segs = drop_hallucinations(segs, words, len(audio) / SR, f.stem)
        recover_gaps(model, audio, segs, words, f.stem, counter)
        all_segs += sorted(segs, key=lambda x: x["start"])
        all_words += sorted(words, key=lambda x: x["start"])

    write_csv(OUT / "session1_asr.csv", all_segs)
    write_csv(OUT / "session1_words.csv", all_words)
    recovered = sum(1 for w in all_words if w["recovered"] == "yes")
    print(f"\nSaved {len(all_segs)} segments and {len(all_words)} words "
          f"({recovered} recovered) to {OUT}")


if __name__ == "__main__":
    args = [a.lower() for a in sys.argv[1:]]
    size = next((a for a in args if a in {"tiny", "base", "small", "medium", "large-v3"}), "small")
    main(size, use_vad="novad" not in args)
