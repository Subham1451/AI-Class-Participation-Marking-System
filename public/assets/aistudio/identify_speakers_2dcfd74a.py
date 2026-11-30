"""
Step 2 of the audio pipeline: who is speaking, and when? (version 2)

Whisper's segments can contain two people (for example the end of a student's
answer and the teacher's next question), so we do NOT match speakers per
segment. Instead:
  1. Slide a 1.5-second window across the audio and match each window with the
     enrolled voices (voice embedding + cosine similarity).
  2. Give every WORD the speaker of the windows around it.
  3. Smooth out tiny flickers, then join consecutive words of the same speaker
     into one utterance.

Needs: data/processed/session1_words.csv (from transcribe.py) and enrollment
clips named enroll_<ID> in data/raw_audio (enroll_T, enroll_S01, ...).

Run:
    python src\\identify_speakers.py
Writes data/processed/session1_utterances.csv and session1_words_labeled.csv
"""
import csv
import sys
from pathlib import Path

import numpy as np
from faster_whisper.audio import decode_audio

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw_audio"
PROC = ROOT / "data" / "processed"
EXTENSIONS = {".m4a", ".mp3", ".wav", ".aac", ".ogg", ".opus", ".mp4", ".flac"}
SR = 16000
WIN = 1.5            # window length in seconds
HOP = 0.5            # step between windows in seconds
MIN_RUN_SECONDS = 0.5  # speaker runs shorter than this are treated as flicker
LOW_SCORE = 0.25     # flag utterances whose mean similarity is below this
LOW_MARGIN = 0.05    # flag utterances whose lead over the runner-up is below this


# ---------- model part (needs torch and speechbrain) ----------
def load_classifier():
    from speechbrain.inference.speaker import EncoderClassifier
    kwargs = {}
    try:  # on Windows, copying files avoids a symlink permission error
        from speechbrain.utils.fetching import LocalStrategy
        kwargs["local_strategy"] = LocalStrategy.COPY
    except Exception:
        pass
    return EncoderClassifier.from_hparams(
        source="speechbrain/spkrec-ecapa-voxceleb",
        savedir=str(ROOT / "pretrained_models" / "spkrec-ecapa"),
        run_opts={"device": "cpu"},
        **kwargs,
    )


def embed(classifier, wave):
    import torch
    tensor = torch.from_numpy(wave.astype(np.float32)).unsqueeze(0)
    with torch.no_grad():
        emb = classifier.encode_batch(tensor).squeeze().cpu().numpy()
    return emb / np.linalg.norm(emb)


def enroll(classifier):
    voices = {}
    for p in sorted(RAW.iterdir()):
        if p.stem.lower().startswith("enroll_") and p.suffix.lower() in EXTENSIONS:
            name = p.stem[len("enroll_"):].upper()
            voices[name] = embed(classifier, decode_audio(str(p), sampling_rate=SR))
            print(f"Enrolled {name} from {p.name}")
    return voices


def window_similarities(classifier, wave, matrix):
    """Return window centre times and the similarity of each window to each voice."""
    total = len(wave) / SR
    starts = np.arange(0.0, max(total - WIN, 0.0) + 1e-9, HOP)
    centres, sims = [], []
    for s in starts:
        clip = wave[int(s * SR): int((s + WIN) * SR)]
        if len(clip) < 0.5 * SR:
            continue
        centres.append(s + len(clip) / SR / 2)
        sims.append(matrix @ embed(classifier, clip))
    return np.array(centres), np.array(sims)


# ---------- pure logic (no models needed) ----------
def label_words(words, centres, sims):
    """Average the nearby windows' similarities for each word."""
    avg = np.zeros((len(words), sims.shape[1]))
    for i, w in enumerate(words):
        mid = (w["start"] + w["end"]) / 2
        d = np.abs(centres - mid)
        idx = np.where(d <= WIN / 2)[0]
        if len(idx) == 0:
            idx = np.array([int(np.argmin(d))])
        weight = 1.0 / (0.2 + d[idx])
        avg[i] = (sims[idx] * weight[:, None]).sum(0) / weight.sum()
    return avg.argmax(1).tolist(), avg


def make_runs(labels):
    runs, start = [], 0
    for i in range(1, len(labels) + 1):
        if i == len(labels) or labels[i] != labels[start]:
            runs.append((labels[start], start, i - 1))
            start = i
    return runs


def merge_short_runs(labels, avg, words, min_seconds=MIN_RUN_SECONDS):
    """Give very short speaker runs to the neighbouring speaker who fits better."""
    labels = list(labels)
    while True:
        runs = make_runs(labels)
        if len(runs) <= 1:
            return labels
        for k, (lab, a, b) in enumerate(runs):
            if words[b]["end"] - words[a]["start"] < min_seconds:
                neighbours = []
                if k > 0:
                    neighbours.append(runs[k - 1][0])
                if k < len(runs) - 1:
                    neighbours.append(runs[k + 1][0])
                best = max(neighbours, key=lambda c: avg[a:b + 1, c].mean())
                for i in range(a, b + 1):
                    labels[i] = best
                break
        else:
            return labels


def build_utterances(scene, words, labels, avg, names):
    rows = []
    for k, (lab, a, b) in enumerate(make_runs(labels), start=1):
        seg = avg[a:b + 1]
        order = np.sort(seg, axis=1)
        best = float(seg[:, lab].mean())
        margin = float((order[:, -1] - order[:, -2]).mean()) if seg.shape[1] > 1 else 0.0
        rows.append({
            "scene": scene,
            "utt_in_scene": k,
            "start": words[a]["start"],
            "end": words[b]["end"],
            "speaker_pred": names[lab],
            "mean_score": round(best, 3),
            "margin": round(margin, 3),
            "n_words": b - a + 1,
            "flag": "low_confidence" if (best < LOW_SCORE or margin < LOW_MARGIN) else "",
            "text": " ".join(w["word"] for w in words[a:b + 1]),
        })
    return rows


def main():
    words_file = PROC / "session1_words.csv"
    if not words_file.exists():
        sys.exit("Run transcribe.py first (session1_words.csv not found).")

    classifier = load_classifier()
    voices = enroll(classifier)
    if len(voices) < 2:
        sys.exit("Need at least two enrollment files named enroll_<ID> in data/raw_audio.")
    if "T" not in voices:
        print("\nNOTE: no enroll_T file found, so the teacher's lines will be "
              "matched to the nearest student. Add enroll_T and run again.\n")
    names = list(voices)
    matrix = np.stack([voices[n] for n in names])

    scene_files = {p.stem: p for p in RAW.iterdir() if p.suffix.lower() in EXTENSIONS}
    by_scene = {}
    with open(words_file, newline="", encoding="utf-8-sig") as fh:
        for r in csv.DictReader(fh):
            r["start"], r["end"] = float(r["start"]), float(r["end"])
            by_scene.setdefault(r["scene"], []).append(r)

    all_rows, word_out = [], []
    for scene in sorted(by_scene):
        print(f"\n{scene}")
        wave = decode_audio(str(scene_files[scene]), sampling_rate=SR)
        centres, sims = window_similarities(classifier, wave, matrix)
        words = sorted(by_scene[scene], key=lambda w: w["start"])
        labels, avg = label_words(words, centres, sims)
        labels = merge_short_runs(labels, avg, words)
        rows = build_utterances(scene, words, labels, avg, names)
        for w, lab in zip(words, labels):
            word_out.append({"scene": scene, "word": w["word"], "start": w["start"],
                             "end": w["end"], "speaker_pred": names[lab]})
        for r in rows:
            print(f"  [{r['start']:6.2f}-{r['end']:6.2f}] {r['speaker_pred']:4} "
                  f"score={r['mean_score']:.2f} {r['flag']:15} {r['text'][:70]}")
        all_rows.extend(rows)

    out_file = PROC / "session1_utterances.csv"
    with open(out_file, "w", newline="", encoding="utf-8-sig") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(all_rows[0].keys()))
        writer.writeheader()
        writer.writerows(all_rows)
    with open(PROC / "session1_words_labeled.csv", "w", newline="", encoding="utf-8-sig") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(word_out[0].keys()))
        writer.writeheader()
        writer.writerows(word_out)
    print(f"\nSaved {len(all_rows)} utterances to {out_file}")
    print("Saved word-level speaker labels to session1_words_labeled.csv")


if __name__ == "__main__":
    main()
