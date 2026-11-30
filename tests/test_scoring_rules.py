"""Automated unit tests for ClassVoice pipeline logic and scoring rules (Section 8)."""
import math
import os
from pathlib import Path

os.environ.setdefault("CP_FAKE_EMBED", "1")

import numpy as np
import pandas as pd
import pytest

from backend.config import MODELS_DIR, SYNTHETIC_CSV_PATH
from backend.pipeline.cp_model import (
    CPModel,
    compute_manual_rating,
    looks_unclear,
    summarize_students,
)
from backend.pipeline.identify_speakers import (
    build_utterances,
    label_words,
    merge_short_runs,
)
from backend.pipeline.transcribe import drop_hallucinations, find_gaps, has_sound


@pytest.fixture(scope="module")
def trained_model():
    df = pd.read_csv(SYNTHETIC_CSV_PATH)
    return CPModel(fake_embed=True).fit(df)


def test_unclear_transcript_category_8(trained_model):
    assert looks_unclear("no, no, no, no, no, no") is True
    assert looks_unclear("... ---") is True
    assert looks_unclear("Overfitting happens when a model learns noise.") is False

    res = trained_model.suggest(["no, no, no, no, no, no"], ["Overfitting"])[0]
    assert res["category_pred"] == 8
    assert math.isnan(res["Q_pred"])
    assert "review" in res["explanation"].lower()


def test_bare_agreement_scores_zero(trained_model):
    for phrase in ["Yes sir.", "Exactly.", "Right sir.", "Okay."]:
        res = trained_model.suggest([phrase], ["Decision Trees"])[0]
        assert res["form_pred"] == "AGREE"
        assert res["category_pred"] == 6
        assert res["Q_pred"] == 0.0


def test_repeat_previous_line_scores_zero(trained_model):
    prev = "A random forest combines many decision trees and takes a majority vote."
    curr = "A random forest combines many decision trees and takes a majority vote."
    res = trained_model.suggest([curr], ["Random Forest"], [prev])[0]
    assert res["form_pred"] == "REPEAT"
    assert res["category_pred"] == 6
    assert res["Q_pred"] == 0.0
    assert res["connection_to_previous"] >= 0.85


def test_unrelated_scores_zero(trained_model):
    res = trained_model.suggest(["What time is the next class?"], ["Clustering"])[0]
    assert res["category_pred"] == 7
    assert res["Q_pred"] == 0.0


def test_superficial_capped_at_1_5(trained_model):
    res = trained_model.suggest(["Sir, AI is everywhere nowadays."], ["Decision Trees"])[0]
    assert res["category_pred"] in (6, 7)
    assert res["Q_pred"] <= 1.5


def test_five_demo_sentences_sensible_behavior(trained_model):
    examples = [
        ("Can you explain what overfitting means?", "Overfitting"),
        ("Sir, AI is everywhere nowadays.", "Decision Trees"),
        (
            "If the decision tree is allowed to keep splitting until every training observation "
            "is classified correctly, it may memorize noise and therefore perform poorly on unseen data.",
            "Overfitting",
        ),
        (
            "Can we use this clustering method to identify groups of households that need different "
            "government welfare interventions?",
            "Clustering",
        ),
        ("What time is the next class?", "Clustering"),
    ]
    preds = [trained_model.suggest([t], [top])[0] for t, top in examples]
    assert preds[1]["Q_pred"] <= 1.5  # superficial
    assert preds[4]["Q_pred"] == 0.0  # unrelated
    assert preds[2]["Q_pred"] > preds[1]["Q_pred"]  # strong explanation > superficial
    assert preds[2]["Q_pred"] > preds[4]["Q_pred"]


def test_model_save_and_load(tmp_path):
    df = pd.read_csv(SYNTHETIC_CSV_PATH)
    m = CPModel(fake_embed=True).fit(df)
    m.save(tmp_path)
    loaded = CPModel.load(tmp_path, fake_embed=True)
    assert loaded is not None
    r1 = m.suggest(["What time is the next class?"], ["Clustering"])[0]
    r2 = loaded.suggest(["What time is the next class?"], ["Clustering"])[0]
    assert r1["category_pred"] == r2["category_pred"]
    assert r1["Q_pred"] == r2["Q_pred"]


def test_manual_six_dimension_formula_exact():
    # Example from synthetic_utterances SYN001: R=5, C=5, D=4, CT=0, E=2, A=4 -> V=4, Q=4.45, cat=1
    res = compute_manual_rating(5, 5, 4, 0, 2, 4, form="ANSWER")
    assert res["D_eff"] == 4.0
    assert res["V"] == 4.0
    assert res["Q"] == 4.45
    assert res["category"] == 1

    # D capped at C + 1
    capped_d = compute_manual_rating(4, 1, 5, 0, 0, 0, form="ANSWER")
    assert capped_d["D_eff"] == 2.0
    assert capped_d["V"] == 0.0  # C < 3 -> V = 0
    assert capped_d["category"] == 6
    assert "misconception" in capped_d["flags"]

    # R=1 caps Q at 1.5
    r1 = compute_manual_rating(1, 5, 5, 5, 5, 5, form="ANSWER")
    assert r1["Q"] == 1.5

    # R=0 forces Q=0 and Cat 7
    r0 = compute_manual_rating(0, 5, 5, 5, 5, 5, form="QUESTION")
    assert r0["Q"] == 0.0
    assert r0["category"] == 7

    # Unclear forces Cat 8 and Q=None
    u = compute_manual_rating(3, 3, 3, 0, 0, 0, is_unclear=True)
    assert u["category"] == 8
    assert u["Q"] is None


def test_student_summary_excludes_cat8_includes_zeros():
    utts = [
        {"id": "1", "speaker_final": "T", "category_final": 0, "form_final": "TEACHER", "Q_final": None, "text": "Prompt"},
        {"id": "2", "speaker_final": "S01", "category_final": 1, "form_final": "ANSWER", "Q_final": 4.0, "text": "Good answer"},
        {"id": "3", "speaker_final": "S01", "category_final": 6, "form_final": "AGREE", "Q_final": 0.0, "text": "Yes sir"},
        {"id": "4", "speaker_final": "S01", "category_final": 8, "form_final": "OTHER", "Q_final": None, "text": "no no no no no"},
    ]
    summary = summarize_students(utts)
    assert len(summary) == 1
    s = summary[0]
    assert s["speaker"] == "S01"
    assert s["utterance_count"] == 3
    assert s["scored_count"] == 2
    assert s["zero_count"] == 1
    assert s["review_count"] == 1
    assert s["avg_quality"] == 2.0
    assert s["suggested_score"] == 4.0
    assert s["best_quality"] == 4.0


def test_speaker_smoothing_and_hallucination_filter():
    words = [
        {"word": "A", "start": 0.0, "end": 0.6, "recovered": "no"},
        {"word": "tiny", "start": 0.6, "end": 0.8, "recovered": "no"},
        {"word": "tree", "start": 0.8, "end": 1.6, "recovered": "no"},
    ]
    centres = np.array([0.5, 1.0, 1.5])
    sims = np.array([[0.8, 0.2], [0.4, 0.5], [0.8, 0.2]])
    labels, avg = label_words(words, centres, sims)
    smoothed = merge_short_runs(labels, avg, words, min_seconds=0.5)
    assert smoothed == [0, 0, 0]
    utts = build_utterances("s1", words, smoothed, avg, ["T", "S01"])
    assert len(utts) == 1
    assert utts[0]["speaker_pred"] == "T"

    segs = [
        {"segment_id": "seg_1", "start": 1.0, "end": 3.0, "text": "Decision trees split data."},
        {"segment_id": "seg_2", "start": 48.0, "end": 49.5, "text": "Thank you for watching."},
    ]
    seg_words = [
        {"segment_id": "seg_1", "word": "Decision"},
        {"segment_id": "seg_2", "word": "Thank"},
    ]
    removed = []
    kept = drop_hallucinations(segs, seg_words, 50.0, "s1", removed_log=removed)
    assert len(kept) == 1
    assert len(removed) == 1
    assert len(seg_words) == 1
    assert find_gaps([{"start": 0.5, "end": 1.0}, {"start": 3.0, "end": 4.0}], 6.0) == [(1.0, 3.0), (4.0, 6.0)]
