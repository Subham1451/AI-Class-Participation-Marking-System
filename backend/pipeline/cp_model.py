"""
Step 4: relevance, contribution form, category and quality score.

Preserves exact features, LogisticRegression / Ridge hyperparameters, post-model
rules, and topic snippets from cp_model.py, adding disk persistence (data/models/),
custom topic updates, experimental teacher-utterance topic detection, and the
exact 6-dimension manual rating formula from Section 6A.
"""
import math
import os
import pickle
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_predict

from backend.config import (
    AUTO_TOPIC_THRESHOLD,
    CATEGORY_NAMES,
    EMBEDDING_MODEL_NAME,
    LOGISTIC_C,
    LOGISTIC_MAX_ITER,
    MODELS_DIR,
    REPEAT_SIMILARITY_THRESHOLD,
    RIDGE_ALPHA,
    SCORING_WEIGHTS,
    SUPERFICIAL_CAP,
    SYNTHETIC_CSV_PATH,
)

ROOT = Path(os.environ.get("CP_ROOT", Path(__file__).resolve().parents[2]))
SYN = SYNTHETIC_CSV_PATH
SHEET = ROOT / "data" / "annotations" / "cp_labelling_sheet.xlsx"
OUT = ROOT / "data" / "processed"

DEFAULT_TOPIC_SNIPPETS = {
    "Decision Trees": [
        "A decision tree asks a series of yes or no questions about features to reach a prediction.",
        "Splits are chosen using impurity measures such as Gini impurity or entropy so groups become pure.",
        "Each branch leads to a leaf node that gives a class or a number, as in classification and regression trees.",
        "A tree that keeps splitting can memorise the training data.",
    ],
    "Random Forest": [
        "A random forest combines many decision trees and takes a majority vote.",
        "Each tree is trained on a random sample of the data and a random subset of features.",
        "Averaging many different trees reduces variance and overfitting and makes trees less correlated.",
        "A forest is more accurate than a single tree but slower and harder to interpret.",
    ],
    "Overfitting": [
        "Overfitting happens when a model learns noise in the training data and performs poorly on new data.",
        "A large gap between training accuracy and test accuracy signals overfitting.",
        "Pruning, limiting depth, more data and cross-validation help control overfitting.",
        "Underfitting is the opposite problem, where the model is too simple.",
    ],
    "Clustering": [
        "Clustering groups similar items together without labels and is unsupervised learning.",
        "K-means assigns points to the nearest centre and moves centres to the group average until nothing changes.",
        "The number of clusters k must be chosen, for example using the elbow of the within-group distance.",
        "Clustering households by income and healthcare access can target different welfare schemes.",
    ],
}

TOPIC_SNIPPETS = {k: list(v) for k, v in DEFAULT_TOPIC_SNIPPETS.items()}

COURSE_EXTRA_SNIPPETS = [
    "Supervised learning uses labelled data while unsupervised learning finds patterns without labels.",
    "Machine learning models are trained on training data and evaluated on a test set.",
]
COURSE_SNIPPETS = [s for v in TOPIC_SNIPPETS.values() for s in v] + COURSE_EXTRA_SNIPPETS

AGREE_WORDS = {"yes", "exactly", "right", "okay", "ok", "correct", "agree", "sure", "yeah"}
CUES = {
    "challenge": [
        "but ", "however", "disagree", "isn't", "wouldn't", "doesn't", "don't agree",
        "not convinced", "seems wrong", "risky", "instead", "always",
    ],
    "elaborate": [
        "adding to", "add to", "building on", "extending", "following on",
        "continuing", "also,", "on that",
    ],
    "example": [
        "for example", "for instance", "such as", "like a", "imagine",
        "could cluster", "could group",
    ],
    "question": [
        "how ", "what ", "why ", "can you", "can we", "does ", "is ", "would ", "could ",
    ],
}


def looks_unclear(text):
    """True if the transcript is a repetition loop (for example 'no, no, no, no, no') or has no real words."""
    low = (text or "").lower()
    if re.search(r"\b([a-z']+)(?:\W+\1\b){4,}", low):
        return True
    return len(re.findall(r"[a-z']{2,}", low)) == 0


def compute_manual_rating(
    R,
    C,
    D,
    CT,
    E,
    A,
    *,
    form="ANSWER",
    is_unclear=False,
    is_repeat=False,
    is_bare_agreement=False,
    is_elaboration_new=False,
):
    """
    Compute D_eff, V, Q, category, category_name, flags, and rules_fired using
    the exact 6-dimension formula in Section 6A.
    """
    R = max(0.0, min(5.0, float(R)))
    C = max(0.0, min(5.0, float(C)))
    D = max(0.0, min(5.0, float(D)))
    CT = max(0.0, min(5.0, float(CT)))
    E = max(0.0, min(5.0, float(E)))
    A = max(0.0, min(5.0, float(A)))

    d_eff = min(D, C + 1.0)
    v = max(CT, E, A) if C >= 3.0 else 0.0

    q_raw = 5.0 * (
        SCORING_WEIGHTS["R"] * (R / 5.0)
        + SCORING_WEIGHTS["C"] * (C / 5.0)
        + SCORING_WEIGHTS["D_eff"] * (d_eff / 5.0)
        + SCORING_WEIGHTS["V"] * (v / 5.0)
    )

    rules_fired = []
    flags = []
    q_final = q_raw

    if is_unclear:
        return {
            "R": R,
            "C": C,
            "D": D,
            "D_eff": round(d_eff, 2),
            "CT": CT,
            "E": E,
            "A": A,
            "V": round(v, 2),
            "Q": None,
            "category": 8,
            "category_name": CATEGORY_NAMES[8],
            "flags": ["needs_review"],
            "rules_fired": ["Evidence unclear -> Category 8 (no score, sent for review)"],
        }

    if is_repeat:
        q_final = 0.0
        rules_fired.append("Repeat of previous line -> Q = 0")
    elif is_bare_agreement or form == "AGREE":
        q_final = 0.0
        rules_fired.append("Bare agreement -> Q = 0")
    elif R == 0:
        q_final = 0.0
        rules_fired.append("Relevance R = 0 -> Q = 0")
    elif R == 1:
        if q_final > SUPERFICIAL_CAP:
            rules_fired.append("Relevance R = 1 -> Q capped at 1.5")
        q_final = min(q_final, SUPERFICIAL_CAP)

    q_final = round(max(0.0, min(5.0, q_final)), 2)

    # Category precedence (Section 6A exact order, stop at first match):
    # evidence unclear: 8; R = 0: 7; challenge with CT >= 3: 5;
    # question with R >= 2: 3; elaboration building on previous line adding something new: 4;
    # Q >= 3.5 and V >= 3: 1; R >= 3, C >= 3 and Q >= 1.5: 2;
    # otherwise 6 (flag "misconception" if R >= 3 and C < 3)
    if R == 0:
        cat = 7
    elif is_repeat or is_bare_agreement or form == "AGREE":
        cat = 6
    elif form == "CHALLENGE" and CT >= 3:
        cat = 5
    elif form == "QUESTION" and R >= 2:
        cat = 3
    elif (form == "ELABORATE" or is_elaboration_new) and is_elaboration_new:
        cat = 4
    elif q_final >= 3.5 and v >= 3:
        cat = 1
    elif R >= 3 and C >= 3 and q_final >= 1.5:
        cat = 2
    else:
        cat = 6
        if R >= 3 and C < 3:
            flags.append("misconception")
            rules_fired.append("R >= 3 and C < 3 -> flagged as misconception")

    if C < 3 and max(CT, E, A) > 0:
        rules_fired.append("C < 3 -> value-add V = 0")

    return {
        "R": R,
        "C": C,
        "D": D,
        "D_eff": round(d_eff, 2),
        "CT": CT,
        "E": E,
        "A": A,
        "V": round(v, 2),
        "Q": q_final,
        "category": cat,
        "category_name": CATEGORY_NAMES[cat],
        "flags": flags,
        "rules_fired": rules_fired,
    }


class Embedder:
    """Sentence embeddings (all-MiniLM-L6-v2). CP_FAKE_EMBED=1 uses a TF-IDF stand-in for offline tests."""

    def __init__(self, fake=None):
        self.fake = (os.environ.get("CP_FAKE_EMBED") == "1") if fake is None else fake
        self.vec = None
        self.svd = None
        self.model = None
        if not self.fake:
            from sentence_transformers import SentenceTransformer
            self.model = SentenceTransformer(EMBEDDING_MODEL_NAME)

    def fit_fake(self, texts):
        from sklearn.decomposition import TruncatedSVD
        self.vec = TfidfVectorizer(ngram_range=(1, 2), min_df=1).fit(texts)
        n_comp = min(48, max(2, len(texts) - 1), self.vec.transform(texts).shape[1] - 1)
        self.svd = TruncatedSVD(n_components=max(2, n_comp), random_state=0).fit(
            self.vec.transform(texts)
        )

    def encode(self, texts):
        if not texts:
            return np.zeros((0, 384 if not self.fake else 48), dtype=np.float32)
        if self.fake:
            x = self.svd.transform(self.vec.transform(texts))
        else:
            x = self.model.encode(list(texts), normalize_embeddings=True, show_progress_bar=False)
        n = np.linalg.norm(x, axis=1, keepdims=True)
        return x / np.where(n == 0, 1, n)


class CPModel:
    def __init__(self, fake_embed=None, topic_snippets=None):
        self.emb = Embedder(fake=fake_embed)
        self.topic_snippets = {
            k: list(v) for k, v in (topic_snippets or DEFAULT_TOPIC_SNIPPETS).items()
        }
        self.topic_vecs = None
        self.course_vecs = None
        self.form_clf = None
        self.cat_clf = None
        self.q_reg = None
        self.X_train = None

    # ---------- features ----------
    def _prepare_topics(self):
        self.topic_vecs = {
            t: self.emb.encode(s) for t, s in self.topic_snippets.items() if s
        }
        all_course = [s for v in self.topic_snippets.values() for s in v] + COURSE_EXTRA_SNIPPETS
        self.course_vecs = self.emb.encode(all_course)

    def set_topics(self, topic_snippets):
        """Update topic snippet sets at runtime (from Settings) without retraining."""
        self.topic_snippets = {k: list(v) for k, v in topic_snippets.items() if v}
        self._prepare_topics()

    def detect_topic(self, text, threshold=AUTO_TOPIC_THRESHOLD):
        """Experimental: match a teacher utterance to topic snippets and return best topic if >= threshold."""
        if not text or not self.topic_vecs:
            return None, 0.0
        vec = self.emb.encode([text])[0]
        best_topic, best_sim = None, 0.0
        for topic, mat in self.topic_vecs.items():
            sim = float((mat @ vec).max())
            if sim > best_sim:
                best_sim = sim
                best_topic = topic
        if best_sim >= threshold:
            return best_topic, round(best_sim, 3)
        return None, round(best_sim, 3)

    def relevance(self, e, topics):
        """Cosine similarity to the current topic and to the whole course (best matching snippet)."""
        rt = np.array([
            float((self.topic_vecs[t] @ v).max()) if t in self.topic_vecs else 0.0
            for t, v in zip(topics, e)
        ])
        rc = (self.course_vecs @ e.T).max(0)
        return rt, rc

    def features(self, texts, topics):
        e = self.emb.encode(texts)
        rt, rc = self.relevance(e, topics)
        hand = []
        for t in texts:
            low = " " + t.lower().strip() + " "
            words = re.findall(r"[a-z']+", low)
            first = words[0] if words else ""
            row = [
                min(len(words), 40) / 40.0,
                1.0 if "?" in t else 0.0,
                1.0 if first in AGREE_WORDS else 0.0,
                1.0 if first == "sir" else 0.0,
            ]
            for k in ("challenge", "elaborate", "example", "question"):
                row.append(1.0 if any(c in low for c in CUES[k]) else 0.0)
            hand.append(row)
        return np.hstack([e, rt[:, None], rc[:, None], np.array(hand)]), e, rt, rc

    # ---------- training and evaluation ----------
    def fit(self, df):
        texts, topics = df["text"].tolist(), df["topic"].tolist()
        if self.emb.fake:
            all_course = [s for v in self.topic_snippets.values() for s in v] + COURSE_EXTRA_SNIPPETS
            self.emb.fit_fake(texts + all_course)
        self._prepare_topics()
        X, *_ = self.features(texts, topics)
        self.form_clf = LogisticRegression(
            max_iter=LOGISTIC_MAX_ITER, C=LOGISTIC_C, class_weight="balanced"
        ).fit(X, df["form"])
        mask = df["category"].between(1, 7)
        self.cat_clf = LogisticRegression(
            max_iter=LOGISTIC_MAX_ITER, C=LOGISTIC_C, class_weight="balanced"
        ).fit(X[mask], df.loc[mask, "category"])
        self.q_reg = Ridge(alpha=RIDGE_ALPHA).fit(X, df["Q"])
        self.X_train = X
        return self

    def save(self, model_dir=MODELS_DIR):
        model_dir = Path(model_dir)
        model_dir.mkdir(parents=True, exist_ok=True)
        suffix = "fake" if self.emb.fake else "minilm"
        path = model_dir / f"cp_model_{suffix}.pkl"
        payload = {
            "fake": self.emb.fake,
            "vec": self.emb.vec if self.emb.fake else None,
            "svd": self.emb.svd if self.emb.fake else None,
            "form_clf": self.form_clf,
            "cat_clf": self.cat_clf,
            "q_reg": self.q_reg,
            "topic_snippets": self.topic_snippets,
        }
        with open(path, "wb") as fh:
            pickle.dump(payload, fh)
        return path

    @classmethod
    def load(cls, model_dir=MODELS_DIR, fake_embed=None):
        fake = (os.environ.get("CP_FAKE_EMBED") == "1") if fake_embed is None else fake_embed
        suffix = "fake" if fake else "minilm"
        path = Path(model_dir) / f"cp_model_{suffix}.pkl"
        if not path.exists():
            return None
        with open(path, "rb") as fh:
            payload = pickle.load(fh)
        obj = cls(fake_embed=fake, topic_snippets=payload["topic_snippets"])
        if fake:
            obj.emb.vec = payload["vec"]
            obj.emb.svd = payload["svd"]
        obj.form_clf = payload["form_clf"]
        obj.cat_clf = payload["cat_clf"]
        obj.q_reg = payload["q_reg"]
        obj._prepare_topics()
        return obj

    @classmethod
    def load_or_train(cls, csv_path=SYN, model_dir=MODELS_DIR, fake_embed=None):
        loaded = cls.load(model_dir=model_dir, fake_embed=fake_embed)
        if loaded is not None:
            return loaded
        df = pd.read_csv(csv_path)
        obj = cls(fake_embed=fake_embed).fit(df)
        obj.save(model_dir=model_dir)
        return obj

    def cross_validate(self, df):
        X = self.X_train
        skf = StratifiedKFold(5, shuffle=True, random_state=0)
        kf = KFold(5, shuffle=True, random_state=0)
        out = {}
        for name, col, mk in [
            ("form", "form", lambda: LogisticRegression(max_iter=LOGISTIC_MAX_ITER, C=LOGISTIC_C, class_weight="balanced")),
            ("category", "category", lambda: LogisticRegression(max_iter=LOGISTIC_MAX_ITER, C=LOGISTIC_C, class_weight="balanced")),
        ]:
            y = df[col]
            pred = cross_val_predict(mk(), X, y, cv=skf)
            train_acc = accuracy_score(y, mk().fit(X, y).predict(X))
            majority = y.value_counts(normalize=True).iloc[0]
            tf = TfidfVectorizer(ngram_range=(1, 2)).fit_transform(df["text"])
            base = cross_val_predict(
                LogisticRegression(max_iter=LOGISTIC_MAX_ITER, class_weight="balanced"), tf, y, cv=skf
            )
            out[name] = dict(
                train_acc=train_acc,
                cv_acc=accuracy_score(y, pred),
                cv_f1=f1_score(y, pred, average="macro"),
                tfidf_acc=accuracy_score(y, base),
                majority=majority,
                pred=pred,
            )
        qp = cross_val_predict(Ridge(alpha=RIDGE_ALPHA), X, df["Q"], cv=kf)
        out["quality"] = dict(
            cv_mae=mean_absolute_error(df["Q"], np.clip(qp, 0, 5)),
            train_mae=mean_absolute_error(df["Q"], np.clip(self.q_reg.predict(X), 0, 5)),
            baseline_mae=mean_absolute_error(df["Q"], np.full(len(df), df["Q"].mean())),
        )
        return out

    # ---------- prediction ----------
    def suggest(self, texts, topics, prev_texts=None):
        if not texts:
            return []
        X, e, rt, rc = self.features(texts, topics)
        forms = self.form_clf.predict(X).tolist()
        cats = self.cat_clf.predict(X).tolist()
        q = np.clip(self.q_reg.predict(X), 0, 5)
        conn = [None] * len(texts)
        if prev_texts is not None:
            pe = self.emb.encode([p if p else " " for p in prev_texts])
            for i, p in enumerate(prev_texts):
                if p:
                    conn[i] = float(e[i] @ pe[i])
        rows = []
        for i, t in enumerate(texts):
            form, cat, score, why, rules_fired = forms[i], int(cats[i]), float(q[i]), [], []
            if looks_unclear(t):
                rules_fired.append("Unclear transcript rule -> Category 8 (no score, sent for review)")
                rows.append({
                    "form_pred": "OTHER",
                    "category_pred": 8,
                    "category_name": CATEGORY_NAMES[8],
                    "Q_pred": float("nan"),
                    "relevance_topic": round(float(rt[i]), 2),
                    "relevance_course": round(float(rc[i]), 2),
                    "connection_to_previous": None,
                    "rules_fired": rules_fired,
                    "explanation": (
                        "transcript looks like a repetition loop or has no usable words "
                        "(unclear audio): no score, sent to the teacher for review"
                    ),
                })
                continue
            if conn[i] is not None and conn[i] >= REPEAT_SIMILARITY_THRESHOLD and "?" not in t:
                form, cat, score = "REPEAT", 6, 0.0
                rules_fired.append(f"Repeat rule (similarity {conn[i]:.2f} >= 0.85, no '?') -> REPEAT, Category 6, Q = 0")
                why.append(f"almost identical to the previous line (similarity {conn[i]:.2f}): repeat scores 0")
            elif form == "AGREE":
                cat, score = 6, 0.0
                rules_fired.append("Bare agreement rule (form AGREE) -> Category 6, Q = 0")
                why.append("bare agreement scores 0")
            elif cat == 7:
                score = 0.0
                rules_fired.append("Unrelated gate (Category 7) -> Q = 0")
                why.append("not related to the course: gate gives 0")
            elif cat == 6:
                score = min(score, SUPERFICIAL_CAP)
                rules_fired.append("Superficial cap (Category 6) -> Q capped at 1.5")
                why.append("superficial or off the current topic: capped at 1.5")
            else:
                rules_fired.append("Model prediction accepted (no penalty gate triggered)")
            rows.append({
                "form_pred": form,
                "category_pred": cat,
                "category_name": CATEGORY_NAMES[cat],
                "Q_pred": round(score, 2),
                "relevance_topic": round(float(rt[i]), 2),
                "relevance_course": round(float(rc[i]), 2),
                "connection_to_previous": None if conn[i] is None else round(conn[i], 2),
                "rules_fired": rules_fired,
                "explanation": "; ".join(why)
                or f"form {form}, relevance {rt[i]:.2f}, category {CATEGORY_NAMES[cat]}",
            })
        return rows


def summarize_students(utterances, overrides=None):
    """
    Compute Section 4.6 student-level results from utterance dicts.
    Teacher ('T') utterances and Category 8 utterances are excluded from averages;
    zeros are included in average Q; suggested participation = 2 * average_Q.
    """
    overrides = overrides or {}
    by_student = {}
    for u in utterances:
        spk = u.get("speaker_final") or u.get("speaker_pred") or u.get("speaker")
        if not spk or spk.upper() == "T":
            continue
        by_student.setdefault(spk, []).append(u)

    results = []
    for spk in sorted(by_student):
        items = by_student[spk]
        scored = []
        zero_count = 0
        question_count = 0
        review_count = 0
        for item in items:
            cat = item.get("category_final") if item.get("category_final") is not None else item.get("category_pred")
            form = item.get("form_final") or item.get("form_pred")
            q_val = item.get("Q_final") if item.get("Q_final") is not None else item.get("Q_pred")
            if form == "QUESTION":
                question_count += 1
            if cat == 8 or q_val is None or (isinstance(q_val, float) and math.isnan(q_val)):
                review_count += 1
                continue
            q_num = float(q_val)
            scored.append((q_num, item))
            if q_num == 0.0:
                zero_count += 1

        avg_q = round(sum(q for q, _ in scored) / len(scored), 2) if scored else 0.0
        best_q, best_item = max(scored, key=lambda x: x[0]) if scored else (0.0, None)
        suggested_cp = round(2.0 * avg_q, 2)
        ov = overrides.get(spk)
        results.append({
            "speaker": spk,
            "utterance_count": len(items),
            "scored_count": len(scored),
            "zero_count": zero_count,
            "question_count": question_count,
            "review_count": review_count,
            "avg_quality": avg_q,
            "best_quality": round(best_q, 2),
            "best_utterance_id": best_item.get("id") if best_item else None,
            "best_utterance_text": best_item.get("text") if best_item else "",
            "suggested_score": suggested_cp,
            "final_score": ov["final_score"] if ov else suggested_cp,
            "override_reason": ov["reason"] if ov else "",
            "overridden": bool(ov),
        })
    return results


def report_cv(res):
    print("\n=== Cross-validation on the synthetic data (5 folds) ===")
    for k in ("form", "category"):
        r = res[k]
        print(
            f"{k:9}: train accuracy {r['train_acc']:.2f} | test accuracy {r['cv_acc']:.2f} | "
            f"macro-F1 {r['cv_f1']:.2f} | TF-IDF baseline {r['tfidf_acc']:.2f} | always-majority {r['majority']:.2f}"
        )
    q = res["quality"]
    print(
        f"quality  : train MAE {q['train_mae']:.2f} | test MAE {q['cv_mae']:.2f} | "
        f"predict-the-mean MAE {q['baseline_mae']:.2f}"
    )
    gap = res["category"]["train_acc"] - res["category"]["cv_acc"]
    print(f"Overfitting check (category): train minus test accuracy = {gap:.2f}")


def read_sheet(path):
    import openpyxl

    ws = openpyxl.load_workbook(path, data_only=True)["Labels"]
    head = [c.value for c in ws[1]]
    ix = {h: i for i, h in enumerate(head)}
    rows = []
    for r in ws.iter_rows(min_row=2, values_only=True):
        if not r[ix["utterance_id"]]:
            continue
        txt = r[ix["corrected_transcript"]] or r[ix["script_text"]] or ""
        rows.append({
            "id": r[ix["utterance_id"]],
            "speaker": r[ix["speaker_id"]],
            "topic": r[ix["current_topic"]],
            "text": str(txt),
            "form": r[ix["form"]],
            "category": r[ix["category"]],
            "Q": r[ix["Q_final"]],
        })
    return rows


def evaluate_session1(model):
    if not SHEET.exists():
        print(f"\n(No labelled sheet found at {SHEET}. Copy your filled cp_labelling_sheet.xlsx there to test on Session 1.)")
        return
    rows = read_sheet(SHEET)
    idx = [i for i, r in enumerate(rows) if r["form"] != "TEACHER" and isinstance(r["category"], (int, float))]
    if not idx:
        print("\nThe labelling sheet has no completed student rows yet (category column is empty).")
        return
    texts = [rows[i]["text"] for i in idx]
    topics = [rows[i]["topic"] for i in idx]
    prevs = [rows[i - 1]["text"] if i > 0 else "" for i in idx]
    pred = model.suggest(texts, topics, prevs)
    recs = []
    for i, p in zip(idx, pred):
        r = rows[i]
        recs.append({
            "id": r["id"],
            "speaker": r["speaker"],
            "text": r["text"][:60],
            "your_form": r["form"],
            "pred_form": p["form_pred"],
            "your_cat": int(r["category"]),
            "pred_cat": p["category_pred"],
            "your_Q": r["Q"],
            "pred_Q": p["Q_pred"],
            "explanation": p["explanation"],
        })
    df = pd.DataFrame(recs)
    skipped = df[df.your_cat == 8]
    df = df[df.your_cat != 8]
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "session1_predictions.csv", index=False, encoding="utf-8-sig")
    print("\n=== Session 1: model vs YOUR labels ===")
    print(df[["id", "speaker", "your_form", "pred_form", "your_cat", "pred_cat", "your_Q", "pred_Q"]].to_string(index=False))
    print(f"\nForm accuracy     : {(df.your_form == df.pred_form).mean():.2f}")
    print(f"Category accuracy : {(df.your_cat == df.pred_cat).mean():.2f}")
    qq = df.dropna(subset=["your_Q", "pred_Q"])
    print(f"Quality MAE       : {mean_absolute_error(qq.your_Q.astype(float), qq.pred_Q):.2f} points (0 to 5 scale)")


def main():
    if not SYN.exists():
        sys.exit(f"Missing {SYN}. Copy synthetic_utterances.csv into data/annotations.")
    df = pd.read_csv(SYN)
    model = CPModel().fit(df)
    saved_path = model.save()
    print(f"Saved trained CPModel to {saved_path}")
    report_cv(model.cross_validate(df))
    evaluate_session1(model)


if __name__ == "__main__":
    main()
