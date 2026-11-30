"""
Step 1 of the audio pipeline: speech-to-text (version 3).

Preserves exact decoding parameters, VAD settings, gap recovery, and hallucination
filtering from transcribe.py v3, packaged for both CLI and FastAPI background execution.
"""
import csv
import re
import sys
from pathlib import Path

import numpy as np

from backend.config import (
    DEFAULT_VOCAB_HINT,
    EXTENSIONS,
    GAP_MIN_SECONDS,
    HALLUCINATIONS,
    HALLUCINATION_TAIL_SECONDS,
    LOW_LOGPROB_THRESHOLD,
    RAW_AUDIO_DIR,
    SAMPLE_RATE,
    SPEECH_ABOVE_FLOOR_DB,
    SPEECH_FRACTION,
    VAD_PARAMS,
    WHISPER_COMPUTE_TYPE,
    WHISPER_DEVICE,
    WHISPER_MODEL_SIZE,
)

ROOT = Path(__file__).resolve().parents[2]
RAW = RAW_AUDIO_DIR
OUT = ROOT / "data" / "processed"
SR = SAMPLE_RATE
GAP_MIN = GAP_MIN_SECONDS
VOCAB_HINT = DEFAULT_VOCAB_HINT


def find_scene_files(raw_dir=RAW):
    return sorted(
        p
        for p in Path(raw_dir).iterdir()
        if p.stem.lower().startswith("session1_scene") and p.suffix.lower() in EXTENSIONS
    )


def write_csv(path, rows):
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8-sig") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def norm(text):
    return re.sub(r"[^a-z ]", "", text.lower()).strip()


def frame_db(audio):
    n = int(0.02 * SR)
    usable = len(audio) // n * n
    if usable == 0:
        return np.array([], dtype=np.float32)
    frames = audio[:usable].reshape(-1, n)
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


def drop_hallucinations(segs, words, total_seconds, scene, removed_log=None):
    """Remove stock phrases Whisper invents at the very end of a recording."""
    kept_segs = []
    for s in segs:
        if norm(s["text"]) in HALLUCINATIONS and s["start"] >= total_seconds - HALLUCINATION_TAIL_SECONDS:
            msg = f"removed likely hallucination at {s['start']:.1f}s: \"{s['text']}\""
            print(f"  {msg}")
            if removed_log is not None:
                removed_log.append({
                    "scene": scene,
                    "start": s["start"],
                    "end": s["end"],
                    "text": s["text"],
                })
            words[:] = [w for w in words if w["segment_id"] != s["segment_id"]]
        else:
            kept_segs.append(s)
    return kept_segs


def recover_gaps(model, audio, segs, words, scene, counter, vocab_hint=VOCAB_HINT):
    """Re-transcribe gaps that contain sound but no words."""
    db = frame_db(audio)
    if len(db) == 0:
        return
    floor = float(np.percentile(db, 10))
    total = len(audio) / SR
    for gs, ge in find_gaps(words, total):
        if not has_sound(db, floor, gs, ge):
            continue
        piece = audio[int(gs * SR): int(ge * SR)]
        try:
            found, _ = model.transcribe(
                piece,
                language="en",
                beam_size=5,
                vad_filter=False,
                temperature=0.0,
                condition_on_previous_text=False,
                initial_prompt=vocab_hint,
                word_timestamps=True,
                no_speech_threshold=None,
                log_prob_threshold=None,
            )
            found = list(found)
        except Exception as exc:
            print(f"  (gap {gs:.1f}-{ge:.1f}s could not be re-checked: {exc})")
            continue
        for s in found:
            text = s.text.strip()
            if not text:
                continue
            counter[0] += 1
            seg_id = f"rec_{counter[0]:03d}"
            note = "recovered" + (", low confidence" if s.avg_logprob < LOW_LOGPROB_THRESHOLD else "")
            segs.append({
                "segment_id": seg_id,
                "scene": scene,
                "start": round(gs + s.start, 2),
                "end": round(gs + s.end, 2),
                "text": text,
                "avg_logprob": round(s.avg_logprob, 2),
                "no_speech_prob": round(s.no_speech_prob, 2),
                "note": note,
            })
            for w in (s.words or []):
                words.append({
                    "scene": scene,
                    "segment_id": seg_id,
                    "word": w.word.strip(),
                    "start": round(gs + w.start, 2),
                    "end": round(gs + w.end, 2),
                    "prob": round(w.probability, 2),
                    "recovered": "yes",
                })
            print(f"  recovered [{gs + s.start:7.2f} - {gs + s.end:7.2f}] {text}  ({note})")


def load_whisper_model(model_size=WHISPER_MODEL_SIZE):
    from faster_whisper import WhisperModel
    return WhisperModel(model_size, device=WHISPER_DEVICE, compute_type=WHISPER_COMPUTE_TYPE)


def transcribe_file(
    model,
    audio_path,
    scene_name=None,
    vocab_hint=VOCAB_HINT,
    use_vad=True,
    seg_counter=None,
    rec_counter=None,
    on_phase=None,
):
    """Transcribe one audio file, filter end hallucinations, and recover missed speech gaps."""
    from faster_whisper.audio import decode_audio

    path = Path(audio_path)
    scene = scene_name or path.stem
    if seg_counter is None:
        seg_counter = [0]
    if rec_counter is None:
        rec_counter = [0]

    options = dict(
        language="en",
        beam_size=5,
        condition_on_previous_text=False,
        initial_prompt=vocab_hint or VOCAB_HINT,
        word_timestamps=True,
    )
    if use_vad:
        options.update(vad_filter=True, vad_parameters=dict(VAD_PARAMS))

    if on_phase:
        on_phase("speech_to_text")
    segments, _ = model.transcribe(str(path), **options)

    segs, words = [], []
    for s in segments:
        seg_counter[0] += 1
        seg_id = f"seg_{seg_counter[0]:03d}"
        note = "low confidence" if s.avg_logprob < LOW_LOGPROB_THRESHOLD else ""
        segs.append({
            "segment_id": seg_id,
            "scene": scene,
            "start": round(s.start, 2),
            "end": round(s.end, 2),
            "text": s.text.strip(),
            "avg_logprob": round(s.avg_logprob, 2),
            "no_speech_prob": round(s.no_speech_prob, 2),
            "note": note,
        })
        for w in (s.words or []):
            words.append({
                "scene": scene,
                "segment_id": seg_id,
                "word": w.word.strip(),
                "start": round(w.start, 2),
                "end": round(w.end, 2),
                "prob": round(w.probability, 2),
                "recovered": "no",
            })

    audio = decode_audio(str(path), sampling_rate=SR)
    duration = len(audio) / SR
    removed = []
    segs = drop_hallucinations(segs, words, duration, scene, removed_log=removed)

    if on_phase:
        on_phase("checking_missed_speech")
    recover_gaps(model, audio, segs, words, scene, rec_counter, vocab_hint=vocab_hint or VOCAB_HINT)

    segs = sorted(segs, key=lambda x: x["start"])
    words = sorted(words, key=lambda x: x["start"])
    return segs, words, removed, duration


def main(model_size=WHISPER_MODEL_SIZE, use_vad=True):
    files = find_scene_files()
    if not files:
        sys.exit(f"No files named session1_scene* found in {RAW}")
    OUT.mkdir(parents=True, exist_ok=True)

    print(f"Loading Whisper model '{model_size}' (first run downloads it)...")
    model = load_whisper_model(model_size)

    all_segs, all_words, all_removed = [], [], []
    rec_counter, seg_counter = [0], [0]
    for f in files:
        print(f"\nTranscribing {f.name} ...")
        segs, words, removed, _ = transcribe_file(
            model, f, scene_name=f.stem, vocab_hint=VOCAB_HINT, use_vad=use_vad,
            seg_counter=seg_counter, rec_counter=rec_counter
        )
        all_segs.extend(segs)
        all_words.extend(words)
        all_removed.extend(removed)

    write_csv(OUT / "session1_asr.csv", all_segs)
    write_csv(OUT / "session1_words.csv", all_words)
    recovered = sum(1 for w in all_words if w["recovered"] == "yes")
    print(f"\nSaved {len(all_segs)} segments and {len(all_words)} words "
          f"({recovered} recovered, {len(all_removed)} hallucinations removed) to {OUT}")


if __name__ == "__main__":
    args = [a.lower() for a in sys.argv[1:]]
    size = next((a for a in args if a in {"tiny", "base", "small", "medium", "large-v3"}), "small")
    main(size, use_vad="novad" not in args)
