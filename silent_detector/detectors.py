"""Detectors. Each has fit(texts, y) and score(texts); a higher score means more AI-like."""
from __future__ import annotations

import re

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import Normalizer, StandardScaler

FUNCTION_WORDS = ("the a an of to in and but or so because i you we he she they it this that "
                  "is was were be have had not very can could would will with for as by").split()


def surface_features(text: str) -> list[float]:
    """Formatting only. Nothing here looks at words or style."""
    n = max(len(text.split()), 1)
    return [len(re.findall("[\u2018\u2019\u201c\u201d]", text)) / n,
            len(re.findall("['\"]", text)) / n,
            len(re.findall("[\u2013\u2014]", text)) / n,
            text.count("\n") / n, text.count("\n\n") / n,
            len(re.findall(r"\s[,.;:!?]", text)) / n,
            len(re.findall(r":\s*\n", text)) / n,
            len(re.findall(r"  +", text)) / n]


def style_features(text: str) -> list[float]:
    words = re.findall(r"[a-z']+", text.lower()) or [""]
    n = len(words)
    sents = [len(s.split()) for s in re.split(r"[.!?]+", text) if s.strip()] or [0]
    lens = [len(w) for w in words]
    feats = [np.mean(lens), np.std(lens), np.mean(sents), np.std(sents), len(set(words)) / n,
             sum(x > 7 for x in lens) / n, sum("'" in w for w in words) / n]
    feats += [text.count(c) / n for c in ",;:?!-\"("]
    return feats + [words.count(w) / n for w in FUNCTION_WORDS]


class FeatureDetector:
    def __init__(self, featurise):
        self.featurise = featurise
        self.model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))

    def _x(self, texts):
        return np.array([self.featurise(t) for t in texts])

    def fit(self, texts, y):
        self.model.fit(self._x(texts), y)
        return self

    def score(self, texts):
        return self.model.decision_function(self._x(texts))


class NgramDetector:
    """Character 2-4 gram TF-IDF with logistic regression."""

    def __init__(self, max_features: int = 60_000):
        self.vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), min_df=3,
                                   sublinear_tf=True, max_features=max_features)
        self.clf = LogisticRegression(C=10, max_iter=2000)

    def fit(self, texts, y):
        self.clf.fit(self.vec.fit_transform(texts), y)
        return self

    def score(self, texts):
        return self.clf.decision_function(self.vec.transform(texts))


class FamiliarityGate:
    """Is this text like anything the detector learned from? If not, stay silent.

    Unfamiliarity is the mean distance to the k nearest training texts, human or AI.
    The cut-off is the (1 - budget) quantile on calibration texts, so about `budget`
    of ordinary traffic is refused. It never sees the genre it is tested on.
    """

    def __init__(self, k: int = 10, seed: int = 0):
        self.embed = make_pipeline(
            TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), min_df=3,
                            sublinear_tf=True, max_features=30_000),
            TruncatedSVD(100, random_state=seed), Normalizer())
        self.nn = NearestNeighbors(n_neighbors=k)

    def fit(self, train_texts):
        self.nn.fit(self.embed.fit_transform(train_texts))
        return self

    def unfamiliarity(self, texts):
        return self.nn.kneighbors(self.embed.transform(texts))[0].mean(axis=1)

    @staticmethod
    def cutoff(cal_unfamiliarity, budget: float) -> float:
        return float(np.quantile(cal_unfamiliarity, 1 - budget))
