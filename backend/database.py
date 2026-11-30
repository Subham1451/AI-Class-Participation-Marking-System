"""SQLite persistence layer for sessions, audio files, utterances, topics, and teacher decisions."""
import json
import math
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

from backend.config import DB_PATH
from backend.pipeline.cp_model import DEFAULT_TOPIC_SNIPPETS


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def get_conn(db_path=DB_PATH):
    Path(db_path).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


def init_db(db_path=DB_PATH):
    conn = get_conn(db_path)
    cur = conn.cursor()
    cur.executescript(
        """
        CREATE TABLE IF NOT EXISTS sessions (
            id TEXT PRIMARY KEY,
            title TEXT NOT NULL,
            vocab_hint TEXT NOT NULL,
            auto_topic INTEGER NOT NULL DEFAULT 0,
            consent_confirmed INTEGER NOT NULL DEFAULT 0,
            status TEXT NOT NULL DEFAULT 'created',
            current_step TEXT NOT NULL DEFAULT '',
            progress INTEGER NOT NULL DEFAULT 0,
            elapsed_seconds REAL NOT NULL DEFAULT 0,
            error_message TEXT DEFAULT '',
            hallucinations_json TEXT NOT NULL DEFAULT '[]',
            is_demo INTEGER NOT NULL DEFAULT 0,
            created_at TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS audio_files (
            id TEXT PRIMARY KEY,
            session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
            file_order INTEGER NOT NULL,
            filename TEXT NOT NULL,
            stored_path TEXT NOT NULL,
            topic TEXT NOT NULL,
            duration_seconds REAL NOT NULL DEFAULT 0
        );

        CREATE TABLE IF NOT EXISTS speakers (
            id TEXT PRIMARY KEY,
            session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
            speaker_id TEXT NOT NULL,
            clip_filename TEXT NOT NULL,
            stored_path TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS words (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
            scene TEXT NOT NULL,
            word TEXT NOT NULL,
            start REAL NOT NULL,
            end REAL NOT NULL,
            speaker_pred TEXT NOT NULL,
            recovered INTEGER NOT NULL DEFAULT 0
        );

        CREATE TABLE IF NOT EXISTS utterances (
            id TEXT PRIMARY KEY,
            session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
            audio_file_id TEXT NOT NULL,
            scene TEXT NOT NULL,
            utt_order INTEGER NOT NULL,
            start REAL NOT NULL,
            end REAL NOT NULL,
            speaker_pred TEXT NOT NULL,
            speaker_final TEXT NOT NULL,
            mean_score REAL NOT NULL DEFAULT 0,
            margin REAL NOT NULL DEFAULT 0,
            low_confidence INTEGER NOT NULL DEFAULT 0,
            recovered INTEGER NOT NULL DEFAULT 0,
            needs_review INTEGER NOT NULL DEFAULT 0,
            text_original TEXT NOT NULL,
            text_final TEXT NOT NULL,
            topic TEXT NOT NULL,
            topic_auto_detected TEXT DEFAULT '',
            form_pred TEXT NOT NULL DEFAULT '',
            form_final TEXT NOT NULL DEFAULT '',
            category_pred INTEGER NOT NULL DEFAULT 6,
            category_final INTEGER NOT NULL DEFAULT 6,
            category_name TEXT NOT NULL DEFAULT '',
            Q_pred REAL,
            Q_final REAL,
            relevance_topic REAL NOT NULL DEFAULT 0,
            relevance_course REAL NOT NULL DEFAULT 0,
            connection_to_previous REAL,
            rules_fired_json TEXT NOT NULL DEFAULT '[]',
            explanation TEXT NOT NULL DEFAULT '',
            manual_ratings_json TEXT DEFAULT NULL,
            manual_reason TEXT DEFAULT '',
            edited INTEGER NOT NULL DEFAULT 0
        );

        CREATE TABLE IF NOT EXISTS student_overrides (
            session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
            speaker_id TEXT NOT NULL,
            suggested_score REAL NOT NULL,
            final_score REAL NOT NULL,
            reason TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            PRIMARY KEY (session_id, speaker_id)
        );

        CREATE TABLE IF NOT EXISTS topics (
            name TEXT PRIMARY KEY,
            snippets_json TEXT NOT NULL,
            is_default INTEGER NOT NULL DEFAULT 0,
            updated_at TEXT NOT NULL
        );
        """
    )

    # Seed default topics if empty
    existing = cur.execute("SELECT COUNT(*) FROM topics").fetchone()[0]
    if existing == 0:
        now = utc_now()
        for name, snippets in DEFAULT_TOPIC_SNIPPETS.items():
            cur.execute(
                "INSERT INTO topics (name, snippets_json, is_default, updated_at) VALUES (?, ?, 1, ?)",
                (name, json.dumps(snippets), now),
            )
    conn.commit()
    conn.close()


def get_topics_dict(db_path=DB_PATH):
    conn = get_conn(db_path)
    rows = conn.execute("SELECT name, snippets_json, is_default, updated_at FROM topics ORDER BY is_default DESC, name ASC").fetchall()
    conn.close()
    return [
        {
            "name": r["name"],
            "snippets": json.loads(r["snippets_json"]),
            "is_default": bool(r["is_default"]),
            "updated_at": r["updated_at"],
        }
        for r in rows
    ]


def upsert_topic(name, snippets, db_path=DB_PATH):
    conn = get_conn(db_path)
    conn.execute(
        """
        INSERT INTO topics (name, snippets_json, is_default, updated_at)
        VALUES (?, ?, 0, ?)
        ON CONFLICT(name) DO UPDATE SET
          snippets_json = excluded.snippets_json,
          updated_at = excluded.updated_at
        """,
        (name.strip(), json.dumps([s.strip() for s in snippets if s.strip()]), utc_now()),
    )
    conn.commit()
    conn.close()


def delete_topic(name, db_path=DB_PATH):
    conn = get_conn(db_path)
    conn.execute("DELETE FROM topics WHERE name = ? AND is_default = 0", (name,))
    conn.commit()
    conn.close()


def create_session(session_id, title, vocab_hint, auto_topic, consent_confirmed, is_demo=False, db_path=DB_PATH):
    conn = get_conn(db_path)
    conn.execute(
        """
        INSERT INTO sessions (id, title, vocab_hint, auto_topic, consent_confirmed, status, current_step, progress, is_demo, created_at)
        VALUES (?, ?, ?, ?, ?, 'created', 'Queued', 0, ?, ?)
        """,
        (session_id, title, vocab_hint, int(bool(auto_topic)), int(bool(consent_confirmed)), int(bool(is_demo)), utc_now()),
    )
    conn.commit()
    conn.close()


def update_session_status(session_id, *, status=None, current_step=None, progress=None, elapsed_seconds=None, error_message=None, hallucinations=None, db_path=DB_PATH):
    fields, values = [], []
    if status is not None:
        fields.append("status = ?")
        values.append(status)
    if current_step is not None:
        fields.append("current_step = ?")
        values.append(current_step)
    if progress is not None:
        fields.append("progress = ?")
        values.append(int(progress))
    if elapsed_seconds is not None:
        fields.append("elapsed_seconds = ?")
        values.append(float(elapsed_seconds))
    if error_message is not None:
        fields.append("error_message = ?")
        values.append(error_message)
    if hallucinations is not None:
        fields.append("hallucinations_json = ?")
        values.append(json.dumps(hallucinations))
    if not fields:
        return
    values.append(session_id)
    conn = get_conn(db_path)
    conn.execute(f"UPDATE sessions SET {', '.join(fields)} WHERE id = ?", values)
    conn.commit()
    conn.close()


def add_audio_file(file_id, session_id, file_order, filename, stored_path, topic, duration_seconds=0.0, db_path=DB_PATH):
    conn = get_conn(db_path)
    conn.execute(
        """
        INSERT INTO audio_files (id, session_id, file_order, filename, stored_path, topic, duration_seconds)
        VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
        (file_id, session_id, file_order, filename, str(stored_path), topic, duration_seconds),
    )
    conn.commit()
    conn.close()


def add_speaker(rec_id, session_id, speaker_id, clip_filename, stored_path, db_path=DB_PATH):
    conn = get_conn(db_path)
    conn.execute(
        """
        INSERT INTO speakers (id, session_id, speaker_id, clip_filename, stored_path)
        VALUES (?, ?, ?, ?, ?)
        """,
        (rec_id, session_id, speaker_id.upper(), clip_filename, str(stored_path)),
    )
    conn.commit()
    conn.close()


def save_words_and_utterances(session_id, words, utterances, db_path=DB_PATH):
    conn = get_conn(db_path)
    conn.execute("DELETE FROM words WHERE session_id = ?", (session_id,))
    conn.execute("DELETE FROM utterances WHERE session_id = ?", (session_id,))
    conn.executemany(
        """
        INSERT INTO words (session_id, scene, word, start, end, speaker_pred, recovered)
        VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
        [
            (
                session_id,
                w["scene"],
                w["word"],
                float(w["start"]),
                float(w["end"]),
                w["speaker_pred"],
                1 if w.get("recovered") in (True, "yes", 1) else 0,
            )
            for w in words
        ],
    )
    for u in utterances:
        q_pred = u.get("Q_pred")
        if q_pred is not None and isinstance(q_pred, float) and math.isnan(q_pred):
            q_pred = None
        q_final = u.get("Q_final", q_pred)
        if q_final is not None and isinstance(q_final, float) and math.isnan(q_final):
            q_final = None
        conn.execute(
            """
            INSERT INTO utterances (
                id, session_id, audio_file_id, scene, utt_order, start, end,
                speaker_pred, speaker_final, mean_score, margin, low_confidence,
                recovered, needs_review, text_original, text_final, topic,
                topic_auto_detected, form_pred, form_final, category_pred,
                category_final, category_name, Q_pred, Q_final,
                relevance_topic, relevance_course, connection_to_previous,
                rules_fired_json, explanation, manual_ratings_json, manual_reason, edited
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                u["id"],
                session_id,
                u["audio_file_id"],
                u["scene"],
                u["utt_order"],
                float(u["start"]),
                float(u["end"]),
                u["speaker_pred"],
                u.get("speaker_final", u["speaker_pred"]),
                float(u.get("mean_score", 0.0)),
                float(u.get("margin", 0.0)),
                1 if u.get("low_confidence") else 0,
                1 if u.get("recovered") else 0,
                1 if u.get("needs_review") else 0,
                u.get("text_original", u.get("text", "")),
                u.get("text_final", u.get("text", "")),
                u["topic"],
                u.get("topic_auto_detected", ""),
                u.get("form_pred", ""),
                u.get("form_final", u.get("form_pred", "")),
                int(u.get("category_pred", 6)),
                int(u.get("category_final", u.get("category_pred", 6))),
                u.get("category_name", ""),
                q_pred,
                q_final,
                float(u.get("relevance_topic", 0.0)),
                float(u.get("relevance_course", 0.0)),
                u.get("connection_to_previous"),
                json.dumps(u.get("rules_fired", [])),
                u.get("explanation", ""),
                json.dumps(u["manual_ratings"]) if u.get("manual_ratings") else None,
                u.get("manual_reason", ""),
                1 if u.get("edited") else 0,
            ),
        )
    conn.commit()
    conn.close()


def _row_to_utterance(r):
    return {
        "id": r["id"],
        "session_id": r["session_id"],
        "audio_file_id": r["audio_file_id"],
        "scene": r["scene"],
        "utt_order": r["utt_order"],
        "start": r["start"],
        "end": r["end"],
        "speaker_pred": r["speaker_pred"],
        "speaker_final": r["speaker_final"],
        "mean_score": r["mean_score"],
        "margin": r["margin"],
        "low_confidence": bool(r["low_confidence"]),
        "recovered": bool(r["recovered"]),
        "needs_review": bool(r["needs_review"]),
        "text_original": r["text_original"],
        "text_final": r["text_final"],
        "text": r["text_final"],
        "topic": r["topic"],
        "topic_auto_detected": r["topic_auto_detected"],
        "form_pred": r["form_pred"],
        "form_final": r["form_final"],
        "category_pred": r["category_pred"],
        "category_final": r["category_final"],
        "category_name": r["category_name"],
        "Q_pred": r["Q_pred"],
        "Q_final": r["Q_final"],
        "relevance_topic": r["relevance_topic"],
        "relevance_course": r["relevance_course"],
        "connection_to_previous": r["connection_to_previous"],
        "rules_fired": json.loads(r["rules_fired_json"]),
        "explanation": r["explanation"],
        "manual_ratings": json.loads(r["manual_ratings_json"]) if r["manual_ratings_json"] else None,
        "manual_reason": r["manual_reason"] or "",
        "edited": bool(r["edited"]),
    }


def list_sessions(db_path=DB_PATH):
    conn = get_conn(db_path)
    rows = conn.execute("SELECT * FROM sessions ORDER BY created_at DESC").fetchall()
    conn.close()
    return [
        {
            "id": r["id"],
            "title": r["title"],
            "vocab_hint": r["vocab_hint"],
            "auto_topic": bool(r["auto_topic"]),
            "consent_confirmed": bool(r["consent_confirmed"]),
            "status": r["status"],
            "current_step": r["current_step"],
            "progress": r["progress"],
            "elapsed_seconds": r["elapsed_seconds"],
            "error_message": r["error_message"],
            "hallucinations": json.loads(r["hallucinations_json"]),
            "is_demo": bool(r["is_demo"]),
            "created_at": r["created_at"],
        }
        for r in rows
    ]


def get_session(session_id, db_path=DB_PATH):
    conn = get_conn(db_path)
    s = conn.execute("SELECT * FROM sessions WHERE id = ?", (session_id,)).fetchone()
    if not s:
        conn.close()
        return None
    files = conn.execute(
        "SELECT * FROM audio_files WHERE session_id = ? ORDER BY file_order ASC", (session_id,)
    ).fetchall()
    speakers = conn.execute(
        "SELECT * FROM speakers WHERE session_id = ? ORDER BY speaker_id ASC", (session_id,)
    ).fetchall()
    utts = conn.execute(
        "SELECT * FROM utterances WHERE session_id = ? ORDER BY utt_order ASC", (session_id,)
    ).fetchall()
    overrides = conn.execute(
        "SELECT * FROM student_overrides WHERE session_id = ?", (session_id,)
    ).fetchall()
    conn.close()
    return {
        "id": s["id"],
        "title": s["title"],
        "vocab_hint": s["vocab_hint"],
        "auto_topic": bool(s["auto_topic"]),
        "consent_confirmed": bool(s["consent_confirmed"]),
        "status": s["status"],
        "current_step": s["current_step"],
        "progress": s["progress"],
        "elapsed_seconds": s["elapsed_seconds"],
        "error_message": s["error_message"],
        "hallucinations": json.loads(s["hallucinations_json"]),
        "is_demo": bool(s["is_demo"]),
        "created_at": s["created_at"],
        "audio_files": [dict(f) for f in files],
        "speakers": [dict(sp) for sp in speakers],
        "utterances": [_row_to_utterance(u) for u in utts],
        "overrides": {
            o["speaker_id"]: {
                "suggested_score": o["suggested_score"],
                "final_score": o["final_score"],
                "reason": o["reason"],
                "updated_at": o["updated_at"],
            }
            for o in overrides
        },
    }


def get_utterance(utterance_id, db_path=DB_PATH):
    conn = get_conn(db_path)
    row = conn.execute("SELECT * FROM utterances WHERE id = ?", (utterance_id,)).fetchone()
    if not row:
        conn.close()
        return None
    prev_row = conn.execute(
        "SELECT * FROM utterances WHERE session_id = ? AND utt_order < ? ORDER BY utt_order DESC LIMIT 1",
        (row["session_id"], row["utt_order"]),
    ).fetchone()
    conn.close()
    return _row_to_utterance(row), (_row_to_utterance(prev_row) if prev_row else None)


def update_utterance_auto(utterance_id, *, speaker_final, text_final, form_final, category_final, category_name, q_final, relevance_topic, relevance_course, connection_to_previous, rules_fired, explanation, needs_review, db_path=DB_PATH):
    conn = get_conn(db_path)
    conn.execute(
        """
        UPDATE utterances SET
            speaker_final = ?,
            text_final = ?,
            form_final = ?,
            category_final = ?,
            category_name = ?,
            Q_final = ?,
            relevance_topic = ?,
            relevance_course = ?,
            connection_to_previous = ?,
            rules_fired_json = ?,
            explanation = ?,
            needs_review = ?,
            manual_ratings_json = NULL,
            manual_reason = '',
            edited = 1
        WHERE id = ?
        """,
        (
            speaker_final,
            text_final,
            form_final,
            category_final,
            category_name,
            q_final,
            relevance_topic,
            relevance_course,
            connection_to_previous,
            json.dumps(rules_fired),
            explanation,
            1 if needs_review else 0,
            utterance_id,
        ),
    )
    conn.commit()
    conn.close()


def save_utterance_manual_rating(utterance_id, manual_result, reason, db_path=DB_PATH):
    conn = get_conn(db_path)
    conn.execute(
        """
        UPDATE utterances SET
            category_final = ?,
            category_name = ?,
            Q_final = ?,
            rules_fired_json = ?,
            needs_review = ?,
            manual_ratings_json = ?,
            manual_reason = ?,
            edited = 1
        WHERE id = ?
        """,
        (
            manual_result["category"],
            manual_result["category_name"],
            manual_result["Q"],
            json.dumps(manual_result["rules_fired"]),
            1 if "needs_review" in manual_result.get("flags", []) else 0,
            json.dumps(manual_result),
            reason or "",
            utterance_id,
        ),
    )
    conn.commit()
    conn.close()


def save_student_override(session_id, speaker_id, suggested_score, final_score, reason, db_path=DB_PATH):
    conn = get_conn(db_path)
    conn.execute(
        """
        INSERT INTO student_overrides (session_id, speaker_id, suggested_score, final_score, reason, updated_at)
        VALUES (?, ?, ?, ?, ?, ?)
        ON CONFLICT(session_id, speaker_id) DO UPDATE SET
            suggested_score = excluded.suggested_score,
            final_score = excluded.final_score,
            reason = excluded.reason,
            updated_at = excluded.updated_at
        """,
        (session_id, speaker_id, float(suggested_score), float(final_score), reason, utc_now()),
    )
    conn.commit()
    conn.close()


def delete_session(session_id, db_path=DB_PATH):
    conn = get_conn(db_path)
    conn.execute("DELETE FROM sessions WHERE id = ?", (session_id,))
    conn.commit()
    conn.close()
