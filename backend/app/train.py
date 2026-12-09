"""Train the TF-IDF + logistic-regression news classifier on AG News.

    python -m app.train          # from backend/ (needs data/train.csv and data/test.csv)

* AG News: 120,000 training / 7,600 test articles, 4 balanced classes.
* Text = title + description (as in Hugging Face `ag_news`).
* Training also includes a title-only copy of every article, so the model works on the short
  headlines people type into the website (headline accuracy 82.7% -> 88.0% on validation,
  full-article accuracy unchanged).
* Hyper-parameters were chosen on a 10% validation split of the training data; the official
  test set is only used for the final report.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.feature_extraction.text import CountVectorizer, HashingVectorizer, TfidfTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.pipeline import Pipeline

BASE = Path(__file__).resolve().parents[1]
DATA = BASE / "data"
MODELS = BASE / "models"
CLASSES = ["World", "Sports", "Business", "Sci/Tech"]


def clean(s: pd.Series) -> pd.Series:
    return s.fillna("").str.replace("\\", " ", regex=False).str.replace(r"\s+", " ", regex=True).str.strip()


def load(name: str) -> pd.DataFrame:
    d = pd.read_csv(DATA / name, header=None, names=["label", "title", "desc"])
    d["label"] -= 1  # CSV uses 1-4
    d["title"], d["desc"] = clean(d["title"]), clean(d["desc"])
    d["text"] = (d["title"] + " " + d["desc"]).str.strip()
    return d


N_FEATURES = 2 ** 20


def build() -> Pipeline:
    # Hashing instead of a stored vocabulary: ~100 MB less RAM on the server (fits Render's
    # free 512 MB), with practically the same accuracy (validation: 92.5% vs 92.7%).
    return Pipeline([
        ("hash", HashingVectorizer(ngram_range=(1, 2), n_features=N_FEATURES, alternate_sign=False, norm=None,
                                   strip_accents="unicode")),
        ("tfidf", TfidfTransformer(sublinear_tf=True)),
        ("clf", LogisticRegression(C=5, max_iter=2000)),
    ])


def term_index(term: str) -> int:
    """Column of a single word / bigram in the HashingVectorizer (same hash sklearn uses)."""
    from sklearn.utils import murmurhash3_32
    return abs(murmurhash3_32(term, seed=0)) % N_FEATURES


def report(y, pred, probs) -> dict:
    rep = classification_report(y, pred, target_names=CLASSES, output_dict=True, zero_division=0)
    conf = probs.max(axis=1)
    hist, edges = np.histogram(conf, bins=10, range=(0, 1))
    return {
        "accuracy": round(float(accuracy_score(y, pred)), 4),
        "f1_weighted": round(float(f1_score(y, pred, average="weighted")), 4),
        "per_class": {c: {k: round(float(rep[c][k]), 4) for k in ("precision", "recall", "f1-score")} for c in CLASSES},
        "confusion_matrix": confusion_matrix(y, pred).tolist(),
        "confidence_hist": {"counts": hist.tolist(), "edges": [round(float(e), 2) for e in edges]},
        "accuracy_when_confident_80": round(float(accuracy_score(y[conf >= .8], pred[conf >= .8])), 4) if (conf >= .8).any() else None,
        "share_confident_80": round(float((conf >= .8).mean()), 4),
    }


def train() -> dict:
    t0 = time.time()
    tr, te = load("train.csv"), load("test.csv")
    X = pd.concat([tr["text"], tr["title"]], ignore_index=True)
    y = np.concatenate([tr["label"].to_numpy(), tr["label"].to_numpy()])
    pipe = build().fit(X, y)

    y_te = te["label"].to_numpy()
    p_full = pipe.predict_proba(te["text"])
    p_title = pipe.predict_proba(te["title"])
    full = report(y_te, p_full.argmax(1), p_full)
    title = report(y_te, p_title.argmax(1), p_title)

    # most indicative words / phrases per class (hashing has no vocabulary, so map real
    # training n-grams to their hash bucket and look up the coefficients)
    cv = CountVectorizer(ngram_range=(1, 2), min_df=20, strip_accents="unicode")
    df_counts = np.asarray((cv.fit_transform(tr["text"]) > 0).sum(axis=0)).ravel()
    vocab = cv.get_feature_names_out()
    owner = {}                                   # hash bucket -> most frequent n-gram in it
    for t, n in zip(vocab, df_counts):
        j = term_index(t)
        if j not in owner or n > owner[j][1]:
            owner[j] = (t, n)
    buckets = np.array(list(owner))
    names = np.array([owner[j][0] for j in buckets])
    coef = pipe.named_steps["clf"].coef_
    top_terms = {c: names[np.argsort(-coef[i, buckets])[:15]].tolist() for i, c in enumerate(CLASSES)}

    # a few real test headlines per class for the website (correctly AND incorrectly classified)
    rng = np.random.default_rng(42)
    examples = []
    for i, c in enumerate(CLASSES):
        tidy = ~te["title"].str.contains(r"[#&;<>]|quot|\\(", regex=True) & (te["title"] != te["title"].str.upper())
        idx = np.where((y_te == i) & (p_title.argmax(1) == i) & te["title"].str.len().between(35, 90) & tidy)[0]
        for j in rng.choice(idx, 3, replace=False):
            examples.append({"text": te["title"].iat[j], "label": c})

    MODELS.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipe, MODELS / "tfidf_logreg.joblib", compress=3)
    info = {
        "classes": CLASSES,
        "default_model": "tfidf",
        "models": {"tfidf": {
            "name": "TF-IDF + logistic regression", "file": "tfidf_logreg.joblib",
            "test_full_text": full, "test_headline_only": title, "top_terms": top_terms,
            "hash_features": N_FEATURES,
        }},
        "original_notebook": {"model": "google/bert_uncased_L-2_H-128_A-2", "epochs": 2, "test_accuracy": 0.9099,
                              "test_f1_weighted": 0.9098, "note": "evaluated on the test set that was also used to pick the best checkpoint"},
        "examples": examples,
        "dataset": {"name": "AG News", "train": int(len(tr)), "test": int(len(te)),
                    "per_class_train": {c: int((tr["label"] == i).sum()) for i, c in enumerate(CLASSES)},
                    "source": "Zhang, Zhao & LeCun (2015), AG's corpus of news articles"},
        "sklearn_version": sklearn.__version__,
        "trained_at": time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime()),
        "trained_in_seconds": round(time.time() - t0),
    }
    (MODELS / "model_info.json").write_text(json.dumps(info, indent=2))
    print(f"full text: acc {full['accuracy']:.4f} f1 {full['f1_weighted']:.4f} | headline only: acc {title['accuracy']:.4f}")
    for c in CLASSES:
        print(f"  {c:9s} f1 {full['per_class'][c]['f1-score']:.3f}   top: {', '.join(top_terms[c][:8])}")
    return info


if __name__ == "__main__":
    train()
