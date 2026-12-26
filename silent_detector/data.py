"""Load the Ghostbuster corpus, strip formatting shortcuts, and make leak-free splits."""
from __future__ import annotations

import re
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

GENRES = ("essay", "reuter", "wp")
# generator label -> folder. Only `gpt` is ever trained on.
GENERATORS = {
    "human": "human",
    "gpt": "gpt",
    "gpt_new_prompt": "gpt_writing",
    "claude": "claude",
}
# Human-only corpora the detector never sees in training or calibration.
WRITERS = {
    "BAWE (UK university)": "bawe",
    "ETS (English exam)": "ets",
    "Lang-8 (learners)": "lang8",
    "PELIC (learners)": "pelic",
    "TOEFL-91 (learners)": "toefl91",
}

_CHARS = str.maketrans({
    "\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"',
    "\u2013": "-", "\u2014": "-", "\u2026": "...",
})
_HEADER = re.compile(r"^\s*(#+\s.*|[^.!?]{1,60}:|(introduction|conclusion|body)\b[^.!?]{0,30})\s*$", re.I)


def normalise(text: str) -> str:
    """Remove cues about how a file was produced, keeping how it was written."""
    text = unicodedata.normalize("NFKC", text.translate(_CHARS))
    lines = [ln for ln in text.splitlines() if not _HEADER.match(ln)]
    text = re.sub(r"\s+", " ", " ".join(lines))
    text = re.sub(r"\s+([,.;:!?])", r"\1", text)
    text = re.sub(r"\s+'\s*(s|t|m|re|ve|ll|d)\b", r"'\1", text)
    return text.strip()


def first_words(text: str, n: int) -> str:
    """First n words. Whitespace is kept so formatting cues survive in raw text."""
    m = re.match(r"\s*(?:\S+\s+){0,%d}\S+" % (n - 1), text)
    return m.group(0) if m else ""


def is_sidecar(path: Path) -> bool:
    """True for token log-probability dumps and headlines, which are not documents."""
    return any(p.startswith("logprobs") or p == "headlines" for p in path.parts)


def _read(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace").strip()


def load_main(root: str | Path, min_words: int = 75) -> pd.DataFrame:
    root, rows = Path(root), []
    for genre in GENRES:
        for gen, folder in GENERATORS.items():
            for f in sorted((root / genre / folder).rglob("*.txt")):
                if is_sidecar(f.relative_to(root)):
                    continue
                # News is grouped by journalist, everything else by prompt id, so
                # no author or prompt is shared between train, calibration and test.
                unit = f.parent.name if genre == "reuter" else f.stem
                rows.append((genre, gen, f"{genre}/{unit}", _read(f)))
    df = pd.DataFrame(rows, columns=["genre", "generator", "group", "raw"])
    return _finish(df, min_words)


def load_writers(root: str | Path, min_words: int = 75) -> pd.DataFrame:
    rows = [(name, _read(f)) for name, d in WRITERS.items()
            for f in sorted((Path(root) / "other" / d).glob("*.txt"))]
    return _finish(pd.DataFrame(rows, columns=["writer", "raw"]), min_words)


def _finish(df: pd.DataFrame, min_words: int) -> pd.DataFrame:
    df["text"] = df["raw"].map(normalise)
    df = df[df["text"].str.split().str.len() >= min_words]
    return df.drop_duplicates("text").reset_index(drop=True)


def split_groups(df: pd.DataFrame, seed: int, frac=(0.5, 0.25, 0.25)) -> pd.Series:
    """Assign whole groups to train / cal / test, stratified by genre."""
    rng, out = np.random.default_rng(seed), {}
    for _, g in df.groupby("genre"):
        groups = rng.permutation(np.sort(g["group"].unique()))
        a, b = np.cumsum(np.array(frac[:2]) * len(groups)).astype(int)
        for i, name in enumerate(groups):
            out[name] = "train" if i < a else "cal" if i < b else "test"
    return df["group"].map(out)
