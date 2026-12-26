from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from silent_detector.calibrate import clopper_pearson, conformal_threshold, threshold_for_recall
from silent_detector.data import first_words, is_sidecar, normalise, split_groups


def test_conformal_keeps_promise_on_exchangeable_data():
    rng = np.random.default_rng(0)
    fpr = [(rng.normal(size=2000) > conformal_threshold(rng.normal(size=500), 0.05)).mean()
           for _ in range(200)]
    assert 0.045 < np.mean(fpr) < 0.053


def test_too_few_calibration_texts_means_never_flag():
    assert conformal_threshold(np.arange(98), 0.01) == float("inf")
    assert conformal_threshold(np.arange(99), 0.01) == 98


def test_threshold_for_recall():
    s = np.arange(100)
    for r in (0.0, 0.25, 0.9, 1.0):
        assert (s > threshold_for_recall(s, r)).mean() == pytest.approx(r)


def test_normalise_removes_formatting_not_words():
    raw = "Introduction:\n\u201cIt\u2019s fine ,\u201d she said .\n\nI 'm here."
    assert normalise(raw) == "\"It's fine,\" she said. I'm here."


def test_first_words():
    assert first_words("a b\nc d", 3) == "a b\nc"
    assert first_words("a b", 5) == "a b"


def test_no_group_crosses_splits():
    df = pd.DataFrame({"genre": ["e"] * 40, "group": [f"e/{i % 20}" for i in range(40)]})
    df["split"] = split_groups(df, 1)
    assert (df.groupby("group").split.nunique() == 1).all()
    assert set(df.split) == {"train", "cal", "test"}


def test_interval_covers_estimate():
    lo, hi = clopper_pearson(5, 100)
    assert lo < 0.05 < hi
    assert clopper_pearson(0, 50)[0] == 0


def test_logprob_dumps_are_not_documents():
    # Regression: these were once loaded as AI essays and tripled that class.
    assert is_sidecar(Path("essay/gpt/logprobs/1-ada.txt"))
    assert is_sidecar(Path("essay/gpt/logprobs_babbage/1.txt"))
    assert is_sidecar(Path("reuter/gpt/KeithWeir/headlines/1.txt"))
    assert not is_sidecar(Path("essay/gpt/1.txt"))
