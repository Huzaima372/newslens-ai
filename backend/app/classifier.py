"""News topic models: TF-IDF + logistic regression (always) and BERT via ONNX Runtime (optional)."""
from __future__ import annotations

import json
import logging
import threading
import unicodedata
from pathlib import Path

import joblib
import numpy as np

log = logging.getLogger("news.classifier")
MODELS = Path(__file__).resolve().parents[1] / "models"


# --------------------------------------------------------------------------- #
# TF-IDF model
# --------------------------------------------------------------------------- #
class TfidfModel:
    def __init__(self, path: Path) -> None:
        self.pipe = joblib.load(path)
        self.hash = self.pipe.named_steps["hash"]
        self.clf = self.pipe.named_steps["clf"]
        self.analyzer = self.hash.build_analyzer()
        self.n = self.hash.n_features

    def predict(self, texts: list[str]) -> np.ndarray:
        return self.pipe.predict_proba(texts)

    def explain(self, text: str, cls: int, k: int = 6) -> list[dict]:
        """Words/phrases in the text that pushed the prediction towards `cls` (vs the other topics)."""
        from sklearn.utils import murmurhash3_32
        row = self.pipe[:-1].transform([text])               # hashed + tf-idf weighted
        weights = dict(zip(row.indices, row.data))
        coef = self.clf.coef_
        terms = {}
        for term in self.analyzer(text):
            j = abs(murmurhash3_32(term, seed=0)) % self.n
            if j in weights:
                # how much more this term supports `cls` than the average other class
                margin = coef[cls, j] - np.delete(coef[:, j], cls).mean()
                terms[term] = weights[j] * margin
        best = sorted(terms.items(), key=lambda kv: -kv[1])
        return [{"term": t, "weight": round(float(w), 3)} for t, w in best[:k] if w > 0]


# --------------------------------------------------------------------------- #
# BERT model (ONNX) with a dependency-free WordPiece tokenizer
# --------------------------------------------------------------------------- #
def _is_punct(ch: str) -> bool:
    cp = ord(ch)
    if 33 <= cp <= 47 or 58 <= cp <= 64 or 91 <= cp <= 96 or 123 <= cp <= 126:
        return True
    return unicodedata.category(ch).startswith("P")


def _is_cjk(cp: int) -> bool:
    return (0x4E00 <= cp <= 0x9FFF or 0x3400 <= cp <= 0x4DBF or 0x20000 <= cp <= 0x2A6DF or 0x2A700 <= cp <= 0x2B73F
            or 0x2B740 <= cp <= 0x2B81F or 0x2B820 <= cp <= 0x2CEAF or 0xF900 <= cp <= 0xFAFF or 0x2F800 <= cp <= 0x2FA1F)


class WordPieceTokenizer:
    """Same algorithm as Hugging Face's BertTokenizer (uncased): basic tokenization + greedy WordPiece."""

    def __init__(self, vocab_file: Path, lowercase: bool = True, max_len: int = 128) -> None:
        tokens = vocab_file.read_text(encoding="utf-8").split("\n")
        self.vocab = {t: i for i, t in enumerate(tokens) if t}
        self.lowercase, self.max_len = lowercase, max_len
        self.cls, self.sep, self.unk = self.vocab["[CLS]"], self.vocab["[SEP]"], self.vocab["[UNK]"]

    def _basic(self, text: str) -> list[str]:
        out = []
        for ch in text:
            cp = ord(ch)
            if cp == 0 or cp == 0xFFFD or (unicodedata.category(ch).startswith("C") and ch not in "\t\n\r"):
                continue
            if ch in " \t\n\r" or unicodedata.category(ch) == "Zs":
                out.append(" ")
            elif _is_cjk(cp):
                out.append(f" {ch} ")
            else:
                out.append(ch)
        words = []
        for w in "".join(out).split():
            if self.lowercase:
                w = "".join(c for c in unicodedata.normalize("NFD", w.lower()) if unicodedata.category(c) != "Mn")
            cur = ""
            for ch in w:
                if _is_punct(ch):
                    if cur:
                        words.append(cur)
                    words.append(ch)
                    cur = ""
                else:
                    cur += ch
            if cur:
                words.append(cur)
        return words

    def _wordpiece(self, word: str) -> list[int]:
        if len(word) > 100:
            return [self.unk]
        ids, start = [], 0
        while start < len(word):
            end, found = len(word), None
            while start < end:
                piece = ("##" if start > 0 else "") + word[start:end]
                if piece in self.vocab:
                    found = self.vocab[piece]
                    break
                end -= 1
            if found is None:
                return [self.unk]
            ids.append(found)
            start = end
        return ids

    def encode(self, text: str) -> list[int]:
        ids = [i for w in self._basic(text) for i in self._wordpiece(w)]
        return [self.cls] + ids[: self.max_len - 2] + [self.sep]

    def batch(self, texts: list[str]) -> dict[str, np.ndarray]:
        enc = [self.encode(t) for t in texts]
        n = max(len(e) for e in enc)
        ids = np.zeros((len(enc), n), dtype=np.int64)
        mask = np.zeros_like(ids)
        for r, e in enumerate(enc):
            ids[r, : len(e)] = e
            mask[r, : len(e)] = 1
        return {"input_ids": ids, "attention_mask": mask, "token_type_ids": np.zeros_like(ids)}


class OnnxBertModel:
    def __init__(self, model_path: Path, vocab_path: Path, max_len: int = 128) -> None:
        import onnxruntime as ort
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        self.session = ort.InferenceSession(str(model_path), opts, providers=["CPUExecutionProvider"])
        self.inputs = {i.name for i in self.session.get_inputs()}
        self.tokenizer = WordPieceTokenizer(vocab_path, max_len=max_len)
        self.lock = threading.Lock()

    def predict(self, texts: list[str]) -> np.ndarray:
        feed = {k: v for k, v in self.tokenizer.batch(texts).items() if k in self.inputs}
        with self.lock:
            logits = self.session.run(None, feed)[0]
        e = np.exp(logits - logits.max(axis=1, keepdims=True))
        return e / e.sum(axis=1, keepdims=True)


# --------------------------------------------------------------------------- #
class Registry:
    def __init__(self, model_dir: Path = MODELS) -> None:
        self.dir = model_dir
        self.info: dict = {}
        self.models: dict = {}
        self.error: str | None = None

    @property
    def ready(self) -> bool:
        return "tfidf" in self.models

    @property
    def classes(self) -> list[str]:
        return self.info.get("classes", ["World", "Sports", "Business", "Sci/Tech"])

    def load(self) -> None:
        try:
            self.info = json.loads((self.dir / "model_info.json").read_text())
            self.models["tfidf"] = TfidfModel(self.dir / self.info["models"]["tfidf"]["file"])
            log.info("Loaded TF-IDF model")
        except FileNotFoundError:
            self.error = "Model files missing. Run `python -m app.train` in backend/."
            log.warning(self.error)
            return
        except Exception as exc:
            self.error = f"Could not load the model: {exc}"
            log.exception("load failed")
            return
        extra = self.dir / "bert_info.json"          # written by ml/bert_train_and_export.ipynb
        if extra.exists():
            try:
                b = json.loads(extra.read_text())
                self.info["models"]["bert"] = b
                tf_acc = self.info["models"]["tfidf"]["test_headline_only"]["accuracy"]
                if b.get("test_headline_only", {}).get("accuracy", 0) > tf_acc:
                    self.info["default_model"] = "bert"   # use BERT by default only if it is better
            except Exception as exc:
                log.warning("Could not read bert_info.json: %s", exc)
        bert = self.info["models"].get("bert")
        if bert:
            try:
                self.models["bert"] = OnnxBertModel(self.dir / bert["file"], self.dir / bert["vocab"], bert.get("max_length", 128))
                log.info("Loaded BERT (ONNX) model")
            except Exception as exc:  # the site keeps working with TF-IDF only
                log.warning("BERT model not loaded: %s", exc)
        if self.info.get("default_model") not in self.models:
            self.info["default_model"] = "tfidf"

    def classify(self, texts: list[str], key: str | None = None) -> list[dict]:
        key = key or self.info["default_model"]
        if key not in self.models:
            raise KeyError(key)
        names = {k: v["name"] for k, v in self.info["models"].items()}
        probs = {k: m.predict(texts) for k, m in self.models.items()}
        out = []
        for i, text in enumerate(texts):
            p = probs[key][i]
            top = int(p.argmax())
            out.append({
                "text": text,
                "label": self.classes[top],
                "confidence": round(float(p[top]), 4),
                "probabilities": {c: round(float(p[j]), 4) for j, c in enumerate(self.classes)},
                "model": key,
                "model_name": names[key],
                "keywords": self.models["tfidf"].explain(text, top),
                "all_models": {k: {"name": names[k], "label": self.classes[int(v[i].argmax())],
                                   "confidence": round(float(v[i].max()), 4)} for k, v in probs.items()},
            })
        return out
