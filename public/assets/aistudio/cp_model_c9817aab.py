"""
Step 4: relevance, contribution form, category and quality score.

What this script does (run it from the project folder):
    python src\\cp_model.py

  1. Trains three small models on data/annotations/synthetic_utterances.csv:
       * form classifier      (answer / question / example / elaborate / challenge / agree / other)
       * category classifier  (categories 1 to 7)
       * quality regressor    (score Q from 0 to 5)
     Features = sentence embedding + relevance to the current topic + a few
     simple text cues (question mark, "but", "adding to", "for example", ...).
  2. Reports honest accuracy using 5-fold cross-validation, and compares with a
     simple baseline, so overfitting is visible (training score vs test score).
  3. If data/annotations/cp_labelling_sheet.xlsx exists (your filled Session 1
     labels), it predicts each Session 1 line, compares with YOUR labels, and
     computes each student's suggested score (zeros count; best contribution shown).

Rules applied after the models (from the framework document):
    * bare agreement or a repeat of the previous line  -> score 0
    * predicted category 7 (unrelated)                 -> score 0
    * predicted category 6 (superficial)               -> score capped at 1.5
The data is SYNTHETIC (written by us, clearly marked), so the cross-validation
numbers say how well the method learns our framework, not how it will do on
real classrooms. Your real Session 1 labels are the proper test.

Needs: pip install openpyxl
"""
import csv
import os
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, mean_absolute_error
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_predict

ROOT = Path(os.environ.get("CP_ROOT", Path(__file__).resolve().parents[1]))
SYN = ROOT / "data" / "annotations" / "synthetic_utterances.csv"
SHEET = ROOT / "data" / "annotations" / "cp_labelling_sheet.xlsx"
OUT = ROOT / "data" / "processed"
CATEGORY_NAMES = {1: "High-value", 2: "Relevant basic", 3: "Clarification question", 4: "Extension",
                  5: "Critical", 6: "Superficial", 7: "Unrelated", 8: "Insufficient evidence"}

# Short descriptions of each class topic. In the full system these come from the
# teacher's speech and slides; here they are written by hand.
TOPIC_SNIPPETS = {
    "Decision Trees": [
        "A decision tree asks a series of yes or no questions about features to reach a prediction.",
        "Splits are chosen using impurity measures such as Gini impurity or entropy so groups become pure.",
        "Each branch leads to a leaf node that gives a class or a number, as in classification and regression trees.",
        "A tree that keeps splitting can memorise the training data."],
    "Random Forest": [
        "A random forest combines many decision trees and takes a majority vote.",
        "Each tree is trained on a random sample of the data and a random subset of features.",
        "Averaging many different trees reduces variance and overfitting and makes trees less correlated.",
        "A forest is more accurate than a single tree but slower and harder to interpret."],
    "Overfitting": [
        "Overfitting happens when a model learns noise in the training data and performs poorly on new data.",
        "A large gap between training accuracy and test accuracy signals overfitting.",
        "Pruning, limiting depth, more data and cross-validation help control overfitting.",
        "Underfitting is the opposite problem, where the model is too simple."],
    "Clustering": [
        "Clustering groups similar items together without labels and is unsupervised learning.",
        "K-means assigns points to the nearest centre and moves centres to the group average until nothing changes.",
        "The number of clusters k must be chosen, for example using the elbow of the within-group distance.",
        "Clustering households by income and healthcare access can target different welfare schemes."],
}
COURSE_SNIPPETS = [s for v in TOPIC_SNIPPETS.values() for s in v] + [
    "Supervised learning uses labelled data while unsupervised learning finds patterns without labels.",
    "Machine learning models are trained on training data and evaluated on a test set."]

AGREE_WORDS = {"yes", "exactly", "right", "okay", "ok", "correct", "agree", "sure", "yeah"}
CUES = {
    "challenge": ["but ", "however", "disagree", "isn't", "wouldn't", "doesn't", "don't agree", "not convinced",
                  "seems wrong", "risky", "instead", "always"],
    "elaborate": ["adding to", "add to", "building on", "extending", "following on", "continuing", "also,", "on that"],
    "example": ["for example", "for instance", "such as", "like a", "imagine", "could cluster", "could group"],
    "question": ["how ", "what ", "why ", "can you", "can we", "does ", "is ", "would ", "could "],
}


def looks_unclear(text):
    """True if the transcript is a repetition loop (for example 'no, no, no, no, no') or has no real words.
    Whisper produces such loops when the audio is unintelligible, for example overlapping speakers."""
    low = text.lower()
    if re.search(r"\b([a-z']+)(?:\W+\1\b){4,}", low):
        return True
    return len(re.findall(r"[a-z']{2,}", low)) == 0


class Embedder:
    """Sentence embeddings (all-MiniLM-L6-v2). CP_FAKE_EMBED=1 uses a TF-IDF stand-in for offline tests."""
    def __init__(self):
        self.fake = os.environ.get("CP_FAKE_EMBED") == "1"
        if self.fake:
            self.vec = None
        else:
            from sentence_transformers import SentenceTransformer
            self.model = SentenceTransformer("all-MiniLM-L6-v2")

    def fit_fake(self, texts):
        from sklearn.decomposition import TruncatedSVD
        self.vec = TfidfVectorizer(ngram_range=(1, 2), min_df=1).fit(texts)
        self.svd = TruncatedSVD(n_components=48, random_state=0).fit(self.vec.transform(texts))

    def encode(self, texts):
        if self.fake:
            x = self.svd.transform(self.vec.transform(texts))
        else:
            x = self.model.encode(list(texts), normalize_embeddings=True, show_progress_bar=False)
        n = np.linalg.norm(x, axis=1, keepdims=True)
        return x / np.where(n == 0, 1, n)


class CPModel:
    def __init__(self):
        self.emb = Embedder()
        self.topic_vecs = None

    # ---------- features ----------
    def _prepare_topics(self):
        self.topic_vecs = {t: self.emb.encode(s) for t, s in TOPIC_SNIPPETS.items()}
        self.course_vecs = self.emb.encode(COURSE_SNIPPETS)

    def relevance(self, e, topics):
        """Cosine similarity to the current topic and to the whole course (best matching snippet)."""
        rt = np.array([float((self.topic_vecs[t] @ v).max()) if t in self.topic_vecs else 0.0
                       for t, v in zip(topics, e)])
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
            row = [min(len(words), 40) / 40.0, 1.0 if "?" in t else 0.0,
                   1.0 if first in AGREE_WORDS else 0.0, 1.0 if first == "sir" else 0.0]
            for k in ("challenge", "elaborate", "example", "question"):
                row.append(1.0 if any(c in low for c in CUES[k]) else 0.0)
            hand.append(row)
        return np.hstack([e, rt[:, None], rc[:, None], np.array(hand)]), e, rt, rc

    # ---------- training and evaluation ----------
    def fit(self, df):
        texts, topics = df["text"].tolist(), df["topic"].tolist()
        if self.emb.fake:
            self.emb.fit_fake(texts + COURSE_SNIPPETS)
        self._prepare_topics()
        X, *_ = self.features(texts, topics)
        self.form_clf = LogisticRegression(max_iter=3000, C=2.0, class_weight="balanced").fit(X, df["form"])
        mask = df["category"].between(1, 7)
        self.cat_clf = LogisticRegression(max_iter=3000, C=2.0, class_weight="balanced").fit(X[mask], df.loc[mask, "category"])
        self.q_reg = Ridge(alpha=1.0).fit(X, df["Q"])
        self.X_train = X
        return self

    def cross_validate(self, df):
        X = self.X_train
        skf = StratifiedKFold(5, shuffle=True, random_state=0)
        kf = KFold(5, shuffle=True, random_state=0)
        out = {}
        for name, col, mk in [("form", "form", lambda: LogisticRegression(max_iter=3000, C=2.0, class_weight="balanced")),
                              ("category", "category", lambda: LogisticRegression(max_iter=3000, C=2.0, class_weight="balanced"))]:
            y = df[col]
            pred = cross_val_predict(mk(), X, y, cv=skf)
            train_acc = accuracy_score(y, mk().fit(X, y).predict(X))
            majority = y.value_counts(normalize=True).iloc[0]
            tf = TfidfVectorizer(ngram_range=(1, 2)).fit_transform(df["text"])
            base = cross_val_predict(LogisticRegression(max_iter=3000, class_weight="balanced"), tf, y, cv=skf)
            out[name] = dict(train_acc=train_acc, cv_acc=accuracy_score(y, pred),
                             cv_f1=f1_score(y, pred, average="macro"),
                             tfidf_acc=accuracy_score(y, base), majority=majority, pred=pred)
        qp = cross_val_predict(Ridge(alpha=1.0), X, df["Q"], cv=kf)
        out["quality"] = dict(cv_mae=mean_absolute_error(df["Q"], np.clip(qp, 0, 5)),
                              train_mae=mean_absolute_error(df["Q"], np.clip(self.q_reg.predict(X), 0, 5)),
                              baseline_mae=mean_absolute_error(df["Q"], np.full(len(df), df["Q"].mean())))
        return out

    # ---------- prediction ----------
    def suggest(self, texts, topics, prev_texts=None):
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
            form, cat, score, why = forms[i], int(cats[i]), float(q[i]), []
            if looks_unclear(t):
                rows.append({"form_pred": "OTHER", "category_pred": 8, "category_name": CATEGORY_NAMES[8],
                             "Q_pred": float("nan"), "relevance_topic": round(float(rt[i]), 2),
                             "relevance_course": round(float(rc[i]), 2), "connection_to_previous": None,
                             "explanation": "transcript looks like a repetition loop or has no usable words (unclear audio): "
                                            "no score, sent to the teacher for review"})
                continue
            if conn[i] is not None and conn[i] >= 0.85 and "?" not in t:
                form, cat, score = "REPEAT", 6, 0.0
                why.append(f"almost identical to the previous line (similarity {conn[i]:.2f}): repeat scores 0")
            elif form == "AGREE":
                cat, score = 6, 0.0
                why.append("bare agreement scores 0")
            elif cat == 7:
                score = 0.0
                why.append("not related to the course: gate gives 0")
            elif cat == 6:
                score = min(score, 1.5)
                why.append("superficial or off the current topic: capped at 1.5")
            rows.append({"form_pred": form, "category_pred": cat, "category_name": CATEGORY_NAMES[cat],
                         "Q_pred": round(score, 2), "relevance_topic": round(float(rt[i]), 2),
                         "relevance_course": round(float(rc[i]), 2),
                         "connection_to_previous": None if conn[i] is None else round(conn[i], 2),
                         "explanation": "; ".join(why) or f"form {form}, relevance {rt[i]:.2f}, category {CATEGORY_NAMES[cat]}"})
        return rows


def report_cv(res):
    print("\n=== Cross-validation on the synthetic data (5 folds) ===")
    for k in ("form", "category"):
        r = res[k]
        print(f"{k:9}: train accuracy {r['train_acc']:.2f} | test accuracy {r['cv_acc']:.2f} | macro-F1 {r['cv_f1']:.2f} "
              f"| TF-IDF baseline {r['tfidf_acc']:.2f} | always-majority {r['majority']:.2f}")
    q = res["quality"]
    print(f"quality  : train MAE {q['train_mae']:.2f} | test MAE {q['cv_mae']:.2f} | predict-the-mean MAE {q['baseline_mae']:.2f}")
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
        rows.append({"id": r[ix["utterance_id"]], "speaker": r[ix["speaker_id"]], "topic": r[ix["current_topic"]],
                     "text": str(txt), "form": r[ix["form"]], "category": r[ix["category"]],
                     "Q": r[ix["Q_final"]]})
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
        recs.append({"id": r["id"], "speaker": r["speaker"], "text": r["text"][:60],
                     "your_form": r["form"], "pred_form": p["form_pred"],
                     "your_cat": int(r["category"]), "pred_cat": p["category_pred"],
                     "your_Q": r["Q"], "pred_Q": p["Q_pred"], "explanation": p["explanation"]})
    df = pd.DataFrame(recs)
    skipped = df[df.your_cat == 8]
    df = df[df.your_cat != 8]
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "session1_predictions.csv", index=False, encoding="utf-8-sig")
    print("\n=== Session 1: model vs YOUR labels ===")
    print(df[["id", "speaker", "your_form", "pred_form", "your_cat", "pred_cat", "your_Q", "pred_Q"]].to_string(index=False))
    print(f"\nForm accuracy     : {(df.your_form == df.pred_form).mean():.2f}")
    print(f"Category accuracy : {(df.your_cat == df.pred_cat).mean():.2f}")
    abstained = df[df.pred_cat == 8]
    qq = df.dropna(subset=["your_Q", "pred_Q"])
    print(f"Quality MAE       : {mean_absolute_error(qq.your_Q.astype(float), qq.pred_Q):.2f} points (0 to 5 scale)")
    print("\n=== Student-level scores (zeros count; category 8 excluded) ===")
    g = qq.groupby("speaker").agg(utterances=("id", "count"), your_avg=("your_Q", "mean"),
                                  pred_avg=("pred_Q", "mean"), your_best=("your_Q", "max"), pred_best=("pred_Q", "max"))
    g["suggested_CP_(0-10)"] = g["pred_avg"] * 2
    print(g.round(2).to_string())
    if len(skipped):
        print(f"\n{len(skipped)} line(s) you marked as insufficient evidence (category 8) were left out: "
              "the system should abstain on these and hand them to the teacher.")
    print(f"\nSaved {OUT / 'session1_predictions.csv'}")


def main():
    if not SYN.exists():
        sys.exit(f"Missing {SYN}. Copy synthetic_utterances.csv into data/annotations.")
    df = pd.read_csv(SYN)
    model = CPModel().fit(df)
    report_cv(model.cross_validate(df))
    evaluate_session1(model)


if __name__ == "__main__":
    main()
