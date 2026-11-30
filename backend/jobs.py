"""Background pipeline job runner with step-by-step progress tracking and model warm-loading."""
import threading
import time
import uuid
from pathlib import Path

from backend.config import MODELS_DIR, SYNTHETIC_CSV_PATH
from backend.database import (
    get_session,
    get_topics_dict,
    save_words_and_utterances,
    update_session_status,
)
from backend.pipeline.cp_model import CPModel
from backend.pipeline.identify_speakers import enroll_clip, identify_file_speakers, load_classifier
from backend.pipeline.transcribe import load_whisper_model, transcribe_file


class ModelRegistry:
    """Holds preloaded models so startup is fast and background model loading reports status."""

    def __init__(self):
        self.lock = threading.Lock()
        self.cp_model: CPModel | None = None
        self.whisper_model = None
        self.speaker_classifier = None
        self.cp_status = "loading"      # loading | ready | error
        self.audio_status = "loading"   # loading | ready | error
        self.error_detail = ""

    def load_all_async(self):
        t = threading.Thread(target=self._load_sequence, daemon=True)
        t.start()

    def _load_sequence(self):
        try:
            # 1. Fast load or one-time train of CPModel + SentenceTransformer
            cp = CPModel.load_or_train(csv_path=SYNTHETIC_CSV_PATH, model_dir=MODELS_DIR)
            topics = {t["name"]: t["snippets"] for t in get_topics_dict()}
            if topics:
                cp.set_topics(topics)
            with self.lock:
                self.cp_model = cp
                self.cp_status = "ready"
        except Exception as exc:
            with self.lock:
                self.cp_status = "error"
                self.error_detail = str(exc)
            return

        # 2. Heavy audio models in background thread
        try:
            whisper = load_whisper_model()
            clf = load_classifier()
            with self.lock:
                self.whisper_model = whisper
                self.speaker_classifier = clf
                self.audio_status = "ready"
        except Exception as exc:
            with self.lock:
                self.audio_status = "error"
                self.error_detail = str(exc)

    def get_cp_model(self) -> CPModel:
        with self.lock:
            if self.cp_model is None:
                cp = CPModel.load_or_train(csv_path=SYNTHETIC_CSV_PATH, model_dir=MODELS_DIR)
                self.cp_model = cp
                self.cp_status = "ready"
            topics = {t["name"]: t["snippets"] for t in get_topics_dict()}
            if topics:
                self.cp_model.set_topics(topics)
            return self.cp_model

    def get_audio_models(self):
        with self.lock:
            if self.whisper_model is None:
                self.whisper_model = load_whisper_model()
            if self.speaker_classifier is None:
                self.speaker_classifier = load_classifier()
            self.audio_status = "ready"
            return self.whisper_model, self.speaker_classifier

    def status_payload(self):
        with self.lock:
            overall = "ready" if (self.cp_status == "ready" and self.audio_status == "ready") else (
                "error" if ("error" in (self.cp_status, self.audio_status)) else "loading"
            )
            return {
                "overall": overall,
                "text_models": self.cp_status,
                "audio_models": self.audio_status,
                "error": self.error_detail,
            }


REGISTRY = ModelRegistry()


def run_session_pipeline(session_id: str):
    """Execute the 6-step audio + NLP pipeline in a background thread."""
    t0 = time.monotonic()
    try:
        session = get_session(session_id)
        if not session:
            return
        audio_files = session["audio_files"]
        speakers = session["speakers"]
        if not audio_files:
            raise ValueError("No class audio files uploaded for this session.")
        if len(speakers) < 2:
            raise ValueError("Please upload at least two speaker enrollment clips.")

        update_session_status(session_id, status="processing", current_step="Reading audio", progress=8, elapsed_seconds=0.0)

        whisper, classifier = REGISTRY.get_audio_models()
        cp = REGISTRY.get_cp_model()

        # Enroll speakers
        voices = {}
        for sp in speakers:
            voices[sp["speaker_id"].upper()] = enroll_clip(classifier, sp["stored_path"])

        all_words = []
        raw_utterances = []
        all_hallucinations = []
        seg_counter, rec_counter = [0], [0]

        n_files = len(audio_files)
        for idx, af in enumerate(audio_files):
            scene = Path(af["filename"]).stem
            base_pct = 12 + int((idx / n_files) * 58)

            def on_phase(phase):
                if phase == "speech_to_text":
                    update_session_status(
                        session_id,
                        current_step="Speech to text",
                        progress=base_pct,
                        elapsed_seconds=round(time.monotonic() - t0, 1),
                    )
                elif phase == "checking_missed_speech":
                    update_session_status(
                        session_id,
                        current_step="Checking missed speech",
                        progress=min(base_pct + 12, 72),
                        elapsed_seconds=round(time.monotonic() - t0, 1),
                    )

            segs, words, removed, duration = transcribe_file(
                whisper,
                af["stored_path"],
                scene_name=scene,
                vocab_hint=session["vocab_hint"],
                use_vad=True,
                seg_counter=seg_counter,
                rec_counter=rec_counter,
                on_phase=on_phase,
            )
            all_hallucinations.extend(removed)

            update_session_status(
                session_id,
                current_step="Identifying speakers",
                progress=min(base_pct + 20, 78),
                elapsed_seconds=round(time.monotonic() - t0, 1),
            )
            utts, labeled_words = identify_file_speakers(
                classifier, af["stored_path"], scene, words, voices
            )
            all_words.extend(labeled_words)
            for u in utts:
                u["audio_file_id"] = af["id"]
                u["default_topic"] = af["topic"]
            raw_utterances.extend(utts)

        # Step 5: Analysing contributions
        update_session_status(
            session_id,
            current_step="Analysing contributions",
            progress=85,
            elapsed_seconds=round(time.monotonic() - t0, 1),
        )

        current_topic = audio_files[0]["topic"]
        final_utterances = []
        prev_text = ""
        for idx, u in enumerate(raw_utterances, start=1):
            spk = u["speaker_pred"]
            assigned_topic = u["default_topic"]
            auto_detected = ""

            if session["auto_topic"] and spk.upper() == "T":
                detected, _sim = cp.detect_topic(u["text"])
                if detected:
                    current_topic = detected
                    auto_detected = detected
            elif not session["auto_topic"]:
                current_topic = assigned_topic

            effective_topic = current_topic if session["auto_topic"] else assigned_topic

            if spk.upper() == "T":
                final_utterances.append({
                    "id": str(uuid.uuid4()),
                    "audio_file_id": u["audio_file_id"],
                    "scene": u["scene"],
                    "utt_order": idx,
                    "start": u["start"],
                    "end": u["end"],
                    "speaker_pred": "T",
                    "speaker_final": "T",
                    "mean_score": u["mean_score"],
                    "margin": u["margin"],
                    "low_confidence": u["flag"] == "low_confidence",
                    "recovered": bool(u.get("recovered")),
                    "needs_review": False,
                    "text_original": u["text"],
                    "text_final": u["text"],
                    "topic": effective_topic,
                    "topic_auto_detected": auto_detected,
                    "form_pred": "TEACHER",
                    "form_final": "TEACHER",
                    "category_pred": 0,
                    "category_final": 0,
                    "category_name": "Teacher context",
                    "Q_pred": None,
                    "Q_final": None,
                    "relevance_topic": 0.0,
                    "relevance_course": 0.0,
                    "connection_to_previous": None,
                    "rules_fired": ["Teacher utterance (context only, never scored)"],
                    "explanation": "Teacher utterance (context only, never scored).",
                })
            else:
                pred = cp.suggest([u["text"]], [effective_topic], [prev_text])[0]
                cat = pred["category_pred"]
                final_utterances.append({
                    "id": str(uuid.uuid4()),
                    "audio_file_id": u["audio_file_id"],
                    "scene": u["scene"],
                    "utt_order": idx,
                    "start": u["start"],
                    "end": u["end"],
                    "speaker_pred": spk,
                    "speaker_final": spk,
                    "mean_score": u["mean_score"],
                    "margin": u["margin"],
                    "low_confidence": u["flag"] == "low_confidence",
                    "recovered": bool(u.get("recovered")),
                    "needs_review": cat == 8,
                    "text_original": u["text"],
                    "text_final": u["text"],
                    "topic": effective_topic,
                    "topic_auto_detected": "",
                    "form_pred": pred["form_pred"],
                    "form_final": pred["form_pred"],
                    "category_pred": cat,
                    "category_final": cat,
                    "category_name": pred["category_name"],
                    "Q_pred": None if cat == 8 else pred["Q_pred"],
                    "Q_final": None if cat == 8 else pred["Q_pred"],
                    "relevance_topic": pred["relevance_topic"],
                    "relevance_course": pred["relevance_course"],
                    "connection_to_previous": pred["connection_to_previous"],
                    "rules_fired": pred["rules_fired"],
                    "explanation": pred["explanation"],
                })
            prev_text = u["text"]

        # Step 6: Computing scores
        update_session_status(
            session_id,
            current_step="Computing scores",
            progress=95,
            elapsed_seconds=round(time.monotonic() - t0, 1),
        )
        save_words_and_utterances(session_id, all_words, final_utterances)
        update_session_status(
            session_id,
            status="completed",
            current_step="Completed",
            progress=100,
            elapsed_seconds=round(time.monotonic() - t0, 1),
            hallucinations=all_hallucinations,
        )
    except Exception as exc:
        update_session_status(
            session_id,
            status="error",
            current_step="Error",
            error_message=str(exc),
            elapsed_seconds=round(time.monotonic() - t0, 1),
        )


def start_session_job(session_id: str):
    t = threading.Thread(target=run_session_pipeline, args=(session_id,), daemon=True)
    t.start()
