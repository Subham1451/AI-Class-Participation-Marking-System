"""
Command-line acceptance test on Session 1 recordings in data/raw_audio (Section 8).

Run on Windows 11 after installing requirements:
    python -m tests.run_session1_cli
"""
import sys
from pathlib import Path

from backend.config import MODELS_DIR, RAW_AUDIO_DIR, SYNTHETIC_CSV_PATH
from backend.pipeline.cp_model import CPModel, summarize_students
from backend.pipeline.identify_speakers import enroll, identify_file_speakers, load_classifier
from backend.pipeline.transcribe import find_scene_files, load_whisper_model, transcribe_file

SCENE_TOPICS = {
    "session1_scene1": "Decision Trees",
    "session1_scene2": "Random Forest",
    "session1_scene3": "Overfitting",
    "session1_scene4": "Clustering",
}


def main():
    scene_files = find_scene_files(RAW_AUDIO_DIR)
    if not scene_files:
        sys.exit(f"No session1_scene* files found in {RAW_AUDIO_DIR}")

    print("1/4 Loading Whisper small (int8, cpu)...")
    whisper = load_whisper_model()

    print("2/4 Loading SpeechBrain ECAPA-TDNN classifier and enrolling speakers...")
    classifier = load_classifier()
    voices = enroll(classifier, RAW_AUDIO_DIR)
    if len(voices) < 2:
        sys.exit(f"Need at least 2 enroll_<ID> clips in {RAW_AUDIO_DIR}")

    print("3/4 Loading / training CPModel...")
    cp = CPModel.load_or_train(SYNTHETIC_CSV_PATH, MODELS_DIR)

    print("4/4 Running pipeline on Session 1 scenes...")
    all_utts = []
    prev_text = ""
    order = 0
    for sf in scene_files:
        topic = SCENE_TOPICS.get(sf.stem.lower(), "Decision Trees")
        segs, words, removed, duration = transcribe_file(whisper, sf, scene_name=sf.stem)
        print(f"\n[{sf.name}] duration={duration:.1f}s segments={len(segs)} words={len(words)} hallucinations_removed={len(removed)}")
        utts, _ = identify_file_speakers(classifier, sf, sf.stem, words, voices)
        for u in utts:
            order += 1
            spk = u["speaker_pred"]
            if spk == "T":
                all_utts.append({
                    "id": str(order),
                    "speaker_final": "T",
                    "category_final": 0,
                    "form_final": "TEACHER",
                    "Q_final": None,
                    "text": u["text"],
                })
                print(f"  [{u['start']:5.1f}-{u['end']:5.1f}] T   : {u['text']}")
            else:
                pred = cp.suggest([u["text"]], [topic], [prev_text] if prev_text else None)[0]
                cat = pred["category_pred"]
                q_val = None if cat == 8 else pred["Q_pred"]
                all_utts.append({
                    "id": str(order),
                    "speaker_final": spk,
                    "category_final": cat,
                    "form_final": pred["form_pred"],
                    "Q_final": q_val,
                    "text": u["text"],
                })
                print(
                    f"  [{u['start']:5.1f}-{u['end']:5.1f}] {spk:3} : "
                    f"form={pred['form_pred']:9} cat={cat} Q={q_val} | {u['text']}"
                )
            prev_text = u["text"]

    print("\n=== Student-level Summary (Section 4.6) ===")
    summary = summarize_students(all_utts)
    for s in sorted(summary, key=lambda x: x["avg_quality"], reverse=True):
        print(
            f"  {s['speaker']:4} | avg_Q={s['avg_quality']:.2f} | suggested={s['suggested_score']:.2f}/10 | "
            f"best={s['best_quality']:.2f} | utts={s['utterance_count']} scored={s['scored_count']} "
            f"zeros={s['zero_count']} review={s['review_count']}"
        )


if __name__ == "__main__":
    main()
