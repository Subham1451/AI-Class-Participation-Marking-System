"""FastAPI backend for ClassVoice (local CPU execution on Windows 11 / Python 3.11)."""
import csv
import io
import json
import math
import shutil
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from backend.config import (
    CATEGORY_NAMES,
    DEFAULT_VOCAB_HINT,
    EXTENSIONS,
    RAW_AUDIO_DIR,
    ROOT_DIR,
    RUBRIC_DIMENSIONS,
    SCORING_WEIGHTS,
    SESSIONS_DIR,
)
from backend.database import (
    add_audio_file,
    add_speaker,
    create_session,
    delete_session,
    delete_topic,
    get_conn,
    get_session,
    get_topics_dict,
    get_utterance,
    init_db,
    list_sessions,
    save_student_override,
    save_utterance_manual_rating,
    update_utterance_auto,
    upsert_topic,
)
from backend.demo_data import DEMO_AUDIO_FILES, DEMO_SESSION_ID, ensure_demo_session
from backend.jobs import REGISTRY, start_session_job
from backend.pipeline.cp_model import compute_manual_rating, summarize_students


@asynccontextmanager
async def lifespan(_app: FastAPI):
    init_db()
    ensure_demo_session()
    REGISTRY.load_all_async()
    yield


app = FastAPI(title="ClassVoice Local API", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class TrySentenceRequest(BaseModel):
    text: str
    topic: str
    previous_text: str = ""


class TopicRequest(BaseModel):
    name: str
    snippets: list[str]


class UtteranceEditRequest(BaseModel):
    text_final: str
    speaker_final: str
    topic: str | None = None


class ManualRatingRequest(BaseModel):
    R: float = Field(ge=0, le=5)
    C: float = Field(ge=0, le=5)
    D: float = Field(ge=0, le=5)
    CT: float = Field(ge=0, le=5)
    E: float = Field(ge=0, le=5)
    A: float = Field(ge=0, le=5)
    form: str = "ANSWER"
    is_unclear: bool = False
    is_repeat: bool = False
    is_bare_agreement: bool = False
    is_elaboration_new: bool = False
    reason: str = ""


class OverrideScoreRequest(BaseModel):
    speaker_id: str
    final_score: float = Field(ge=0, le=10)
    reason: str


@app.get("/api/health")
def health():
    return {
        "ok": True,
        "mode": "python-fastapi",
        "models": REGISTRY.status_payload(),
        "default_vocab_hint": DEFAULT_VOCAB_HINT,
    }


@app.get("/api/framework")
def get_framework():
    return {
        "weights": SCORING_WEIGHTS,
        "dimensions": RUBRIC_DIMENSIONS,
        "categories": CATEGORY_NAMES,
    }


@app.get("/api/topics")
def api_get_topics():
    return {"topics": get_topics_dict()}


@app.post("/api/topics")
def api_upsert_topic(req: TopicRequest):
    if not req.name.strip() or not any(s.strip() for s in req.snippets):
        raise HTTPException(status_code=400, detail="Please enter a topic name and at least one short description sentence.")
    upsert_topic(req.name, req.snippets)
    return {"topics": get_topics_dict()}


@app.delete("/api/topics/{topic_name}")
def api_delete_topic(topic_name: str):
    delete_topic(topic_name)
    return {"topics": get_topics_dict()}


@app.post("/api/try-sentence")
def api_try_sentence(req: TrySentenceRequest):
    if not req.text.strip():
        raise HTTPException(status_code=400, detail="Please enter a sentence to analyse.")
    cp = REGISTRY.get_cp_model()
    res = cp.suggest([req.text], [req.topic], [req.previous_text] if req.previous_text.strip() else None)[0]
    q_val = res["Q_pred"]
    if isinstance(q_val, float) and math.isnan(q_val):
        q_val = None
    return {**res, "Q_pred": q_val}


@app.post("/api/demo")
def api_load_demo():
    session = ensure_demo_session()
    return _attach_summary(session)


@app.get("/api/sessions")
def api_list_sessions():
    return {"sessions": list_sessions()}


@app.post("/api/sessions")
async def api_create_session(
    title: str = Form("Classroom Session"),
    vocab_hint: str = Form(DEFAULT_VOCAB_HINT),
    auto_topic: bool = Form(False),
    consent_confirmed: bool = Form(False),
    audio_topics_json: str = Form("[]"),
    speaker_ids_json: str = Form("[]"),
    audio_files: list[UploadFile] = File(...),
    speaker_clips: list[UploadFile] = File(...),
):
    if not consent_confirmed:
        raise HTTPException(status_code=400, detail="Please confirm that all speakers gave permission to be recorded and processed.")
    if not audio_files:
        raise HTTPException(status_code=400, detail="Please upload at least one class audio file.")
    if len(speaker_clips) < 2:
        raise HTTPException(status_code=400, detail="Please upload enrollment clips for at least two speakers (for example T and S01).")

    audio_topics = json.loads(audio_topics_json)
    speaker_ids = json.loads(speaker_ids_json)

    session_id = str(uuid.uuid4())
    session_dir = SESSIONS_DIR / session_id
    audio_dir = session_dir / "audio"
    enroll_dir = session_dir / "enroll"
    audio_dir.mkdir(parents=True, exist_ok=True)
    enroll_dir.mkdir(parents=True, exist_ok=True)

    create_session(session_id, title.strip() or "Classroom Session", vocab_hint.strip() or DEFAULT_VOCAB_HINT, auto_topic, True)

    for idx, upload in enumerate(audio_files):
        ext = Path(upload.filename or "audio.wav").suffix.lower()
        if ext not in EXTENSIONS:
            shutil.rmtree(session_dir, ignore_errors=True)
            delete_session(session_id)
            raise HTTPException(status_code=400, detail="We could not read this audio file. Try mp3, m4a, wav, or mpeg.")
        file_id = str(uuid.uuid4())
        safe_name = f"scene_{idx + 1:02d}_{Path(upload.filename or 'audio').name}"
        dest = audio_dir / safe_name
        with open(dest, "wb") as out_f:
            out_f.write(await upload.read())
        topic = audio_topics[idx] if idx < len(audio_topics) else "Decision Trees"
        add_audio_file(file_id, session_id, idx + 1, upload.filename or safe_name, dest, topic)

    for idx, clip in enumerate(speaker_clips):
        ext = Path(clip.filename or "clip.wav").suffix.lower()
        if ext not in EXTENSIONS:
            shutil.rmtree(session_dir, ignore_errors=True)
            delete_session(session_id)
            raise HTTPException(status_code=400, detail="We could not read an enrollment audio clip. Try mp3, m4a, wav, or mpeg.")
        spk_id = (speaker_ids[idx] if idx < len(speaker_ids) else f"S{idx:02d}").strip().upper()
        dest = enroll_dir / f"enroll_{spk_id}{ext}"
        with open(dest, "wb") as out_f:
            out_f.write(await clip.read())
        add_speaker(str(uuid.uuid4()), session_id, spk_id, clip.filename or dest.name, dest)

    start_session_job(session_id)
    return {"session_id": session_id, "status": "processing"}


def _attach_summary(session):
    if not session:
        return None
    summary = summarize_students(session["utterances"], session.get("overrides", {}))
    return {**session, "summary": summary}


@app.get("/api/sessions/{session_id}")
def api_get_session(session_id: str):
    session = get_session(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found.")
    return _attach_summary(session)


@app.get("/api/sessions/{session_id}/audio/{audio_file_id}")
def api_stream_audio(session_id: str, audio_file_id: str):
    session = get_session(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found.")
    match = next((f for f in session["audio_files"] if f["id"] == audio_file_id), None)
    if not match:
        raise HTTPException(status_code=404, detail="Audio file not found.")
    path = Path(match["stored_path"])
    if not path.is_absolute():
        path = ROOT_DIR / path
    if not path.exists() and session_id == DEMO_SESSION_ID:
        demo_f = next((d for d in DEMO_AUDIO_FILES if d["id"] == audio_file_id), None)
        if demo_f:
            alt = ROOT_DIR / demo_f["local_rel"]
            if alt.exists():
                path = alt
    if not path.exists():
        raise HTTPException(status_code=404, detail="Audio file is no longer on disk.")
    return FileResponse(str(path), media_type="audio/mpeg")


@app.patch("/api/utterances/{utterance_id}")
def api_edit_and_rescore_utterance(utterance_id: str, req: UtteranceEditRequest):
    found = get_utterance(utterance_id)
    if not found:
        raise HTTPException(status_code=404, detail="Utterance not found.")
    utt, prev_utt = found
    spk = req.speaker_final.strip().upper()
    text = req.text_final.strip()
    topic = req.topic or utt["topic"]

    if spk == "T":
        update_utterance_auto(
            utterance_id,
            speaker_final="T",
            text_final=text,
            form_final="TEACHER",
            category_final=0,
            category_name="Teacher context",
            q_final=None,
            relevance_topic=0.0,
            relevance_course=0.0,
            connection_to_previous=None,
            rules_fired=["Teacher utterance (context only, never scored)"],
            explanation="Teacher utterance (context only, never scored).",
            needs_review=False,
        )
    else:
        cp = REGISTRY.get_cp_model()
        prev_txt = prev_utt["text_final"] if prev_utt else ""
        pred = cp.suggest([text], [topic], [prev_txt] if prev_txt else None)[0]
        cat = pred["category_pred"]
        q_val = None if cat == 8 else pred["Q_pred"]
        update_utterance_auto(
            utterance_id,
            speaker_final=spk,
            text_final=text,
            form_final=pred["form_pred"],
            category_final=cat,
            category_name=pred["category_name"],
            q_final=q_val,
            relevance_topic=pred["relevance_topic"],
            relevance_course=pred["relevance_course"],
            connection_to_previous=pred["connection_to_previous"],
            rules_fired=pred["rules_fired"],
            explanation=pred["explanation"],
            needs_review=(cat == 8),
        )
    return _attach_summary(get_session(utt["session_id"]))


@app.post("/api/utterances/{utterance_id}/rate")
def api_rate_utterance_manual(utterance_id: str, req: ManualRatingRequest):
    found = get_utterance(utterance_id)
    if not found:
        raise HTTPException(status_code=404, detail="Utterance not found.")
    utt, _ = found
    result = compute_manual_rating(
        req.R,
        req.C,
        req.D,
        req.CT,
        req.E,
        req.A,
        form=req.form,
        is_unclear=req.is_unclear,
        is_repeat=req.is_repeat,
        is_bare_agreement=req.is_bare_agreement,
        is_elaboration_new=req.is_elaboration_new,
    )
    save_utterance_manual_rating(utterance_id, result, req.reason)
    return _attach_summary(get_session(utt["session_id"]))


@app.post("/api/sessions/{session_id}/override")
def api_override_student_score(session_id: str, req: OverrideScoreRequest):
    session = get_session(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found.")
    if not req.reason.strip():
        raise HTTPException(status_code=400, detail="Please provide a short reason for changing the score.")
    summary = summarize_students(session["utterances"], session.get("overrides", {}))
    stu = next((s for s in summary if s["speaker"] == req.speaker_id.upper()), None)
    suggested = stu["suggested_score"] if stu else 0.0
    save_student_override(session_id, req.speaker_id.upper(), suggested, req.final_score, req.reason.strip())
    return _attach_summary(get_session(session_id))


@app.get("/api/sessions/{session_id}/export.csv")
def api_export_csv(session_id: str):
    session = get_session(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found.")
    summary = summarize_students(session["utterances"], session.get("overrides", {}))
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow([
        "speaker_id", "utterances", "scored", "zero_scored", "questions",
        "needs_review", "average_quality_0_5", "best_contribution_0_5",
        "suggested_score_0_10", "final_score_0_10", "override_reason",
    ])
    for s in summary:
        writer.writerow([
            s["speaker"], s["utterance_count"], s["scored_count"], s["zero_count"],
            s["question_count"], s["review_count"], s["avg_quality"], s["best_quality"],
            s["suggested_score"], s["final_score"], s["override_reason"],
        ])
    return PlainTextResponse(
        buf.getvalue(),
        media_type="text/csv",
        headers={"Content-Disposition": f'attachment; filename="participation_{session_id}.csv"'},
    )


@app.delete("/api/sessions/{session_id}")
def api_delete_session(session_id: str):
    session_dir = SESSIONS_DIR / session_id
    if session_dir.exists():
        shutil.rmtree(session_dir, ignore_errors=True)
    delete_session(session_id)
    return {"deleted": True, "session_id": session_id}


# Serve built frontend if dist/ exists (for one-command production start on Windows 11)
DIST_DIR = ROOT_DIR / "dist"
if DIST_DIR.exists():
    app.mount("/assets", StaticFiles(directory=str(DIST_DIR / "assets")), name="dist_assets")

    @app.get("/{full_path:path}")
    def serve_spa(full_path: str):
        candidate = DIST_DIR / full_path
        if full_path and candidate.exists() and candidate.is_file():
            return FileResponse(str(candidate))
        return FileResponse(str(DIST_DIR / "index.html"))
