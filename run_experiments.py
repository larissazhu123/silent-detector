"""Run every experiment and write results/*.csv.

    python run_experiments.py --data ghostbuster-data
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from silent_detector.calibrate import conformal_threshold, threshold_for_recall
from silent_detector.data import first_words, load_main, load_writers, split_groups
from silent_detector.detectors import (FamiliarityGate, FeatureDetector, NgramDetector,
                                       style_features, surface_features)

ALPHA = 0.01
LENGTHS = (75, 300)
DETECTORS = {"style": lambda: FeatureDetector(style_features), "char n-gram": NgramDetector}


def cut(series, n):
    return [first_words(t, n) for t in series]


def fit(make, train, col="text"):
    """Train on a short and a long crop of each text so short inputs are not a surprise."""
    texts = [t for n in LENGTHS for t in cut(train[col], n)]
    return make().fit(texts, np.tile((train.generator != "human").to_numpy(), len(LENGTHS)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(exist_ok=True)
    df, writers = load_main(a.data), load_writers(a.data)
    df.groupby(["genre", "generator"]).size().unstack().to_csv(out / "dataset.csv")
    writers.groupby("writer").size().to_csv(out / "writers.csv")
    shortcut, generators, promise, gate_rows, repair, outside = [], [], [], [], [], []

    for seed in range(a.seeds):
        df["split"] = split_groups(df, seed)
        tr = df[(df.split == "train") & df.generator.isin(["human", "gpt"])]
        cal, te = df[df.split == "cal"], df[df.split == "test"]
        cal_h, te_h = cal[cal.generator == "human"], te[te.generator == "human"]

        # 1. How much of the benchmark is formatting?
        for name, make, col in [("formatting only", lambda: FeatureDetector(surface_features), "raw"),
                                ("formatting only", lambda: FeatureDetector(surface_features), "text"),
                                ("char n-gram", NgramDetector, "raw"),
                                ("char n-gram", NgramDetector, "text")]:
            d = fit(make, tr, col)
            th = conformal_threshold(d.score(cut(cal_h[col], 300)), ALPHA)
            for genre in ("all", *df.genre.unique()):
                t = te[te.generator.isin(["human", "gpt"])]
                t = t if genre == "all" else t[t.genre == genre]
                s, y = d.score(cut(t[col], 300)), (t.generator != "human").to_numpy()
                shortcut.append(dict(seed=seed, detector=name, input="raw" if col == "raw" else "cleaned",
                                     genre=genre, auroc=roc_auc_score(y, s), recall=(s[y] > th).mean(),
                                     fpr=(s[~y] > th).mean()))

        for name, make in DETECTORS.items():
            d = fit(make, tr)
            for n in LENGTHS:
                th = conformal_threshold(d.score(cut(cal_h.text, n)), ALPHA)
                # 2. Recall on generators and prompts it never trained on.
                for gen in ("gpt", "gpt_new_prompt", "claude"):
                    s = d.score(cut(te[te.generator == gen].text, n))
                    generators.append(dict(seed=seed, detector=name, words=n, generator=gen,
                                           recall=(s > th).mean()))
                # 3. False positives on writers it was never calibrated on.
                pools = {"Same sources": te_h, **dict(tuple(writers.groupby("writer")))}
                for w, g in pools.items():
                    g = g[g.text.str.split().str.len() >= n]
                    if len(g) < 50:
                        continue
                    flag = d.score(cut(g.text, n)) > th
                    promise.append(dict(seed=seed, detector=name, words=n, writer=w, n=len(g),
                                        flagged=int(flag.sum()), fpr=flag.mean()))

        # 4 and 5. Deploy on a genre the detector has never seen.
        for genre in df.genre.unique():
            tr2, cal2 = tr[tr.genre != genre], cal[(cal.genre != genre) & cal.generator.isin(["human", "gpt"])]
            is_h = (cal2.generator == "human").to_numpy()
            new = te[te.genre == genre]
            new_h, new_ai = new[new.generator == "human"], new[new.generator == "gpt"]
            verified = cal_h[cal_h.genre == genre].sample(frac=1, random_state=seed)
            gate = FamiliarityGate(seed=seed).fit([t for m in LENGTHS for t in cut(tr2.text, m)])
            for name, make in DETECTORS.items():
                d = fit(make, tr2)
                for n in LENGTHS:
                    x_cal, x_h, x_ai = (cut(g.text, n) for g in (cal2, new_h, new_ai))
                    s_cal, s_h, s_ai = d.score(x_cal), d.score(x_h), d.score(x_ai)
                    u_cal, u_h, u_ai = (gate.unfamiliarity(x) for x in (x_cal, x_h, x_ai))
                    th = conformal_threshold(s_cal[is_h], ALPHA)
                    base = dict(seed=seed, detector=name, words=n, held_out=genre)
                    # Independent check: other human corpora, scored by the same detector.
                    for w, g in writers.groupby("writer"):
                        g = g[g.text.str.split().str.len() >= n]
                        if len(g) >= 50:
                            outside.append(dict(base, writer=w, n=len(g),
                                                fpr=(d.score(cut(g.text, n)) > th).mean()))
                    for budget in (0.0, 0.01, 0.05, 0.10, 0.20):
                        c = np.inf if budget == 0 else gate.cutoff(u_cal, budget)
                        # Fair rival: no gate, just a stricter threshold that catches as
                        # much familiar AI text as the gated detector does.
                        kept = ((s_cal > th) & (u_cal <= c))[~is_h].mean()
                        strict = max(th, threshold_for_recall(s_cal[~is_h], kept))
                        gate_rows.append(dict(
                            base, budget=budget, familiar_recall=kept,
                            gate_fpr=((s_h > th) & (u_h <= c)).mean(),
                            gate_recall=((s_ai > th) & (u_ai <= c)).mean(),
                            strict_fpr=(s_h > strict).mean(), strict_recall=(s_ai > strict).mean(),
                            silent_human=(u_h > c).mean(), silent_ai=(u_ai > c).mean()))
                    # Repair: reset the threshold from k verified human texts in the new genre.
                    s_v = d.score(cut(verified.text, n))
                    for k in (25, 50, 100, 150, 200):
                        for alpha in (0.01, 0.05):
                            t = conformal_threshold(s_v[:k], alpha)
                            repair.append(dict(base, k=k, alpha=alpha, can_promise=np.isfinite(t),
                                               fpr=(s_h > t).mean(), recall=(s_ai > t).mean()))
        print("seed", seed, "done", flush=True)

    for name, rows in [("1_shortcut", shortcut), ("2_generators", generators), ("3_promise", promise),
                       ("4_new_genre", gate_rows), ("5_repair", repair),
                       ("6_outside_check", outside)]:
        pd.DataFrame(rows).to_csv(out / f"{name}.csv", index=False)


if __name__ == "__main__":
    main()
