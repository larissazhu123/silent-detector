# When should an AI detector stay silent?

AI detectors are sold with a promise: "we wrongly accuse at most 1% of human writers." This project tests when that promise breaks, whether a detector can tell that it is about to break, and what it takes to repair it.

**Main finding.** A detector that kept its promise on familiar text wrongly flagged **86% of human essays** (81 to 91% over 5 seeds) when essays were missing from its training data. It also flagged 51% of essays from BAWE, a separate corpus of human student writing.

![A 1% promise breaks on a new genre](results/broken_promise.png)

## Results

All numbers are means over 5 random splits, for the character n-gram detector on the first 300 words of each text, unless stated. The threshold is set for 1% false positives.

| Question | Answer |
|---|---|
| Does the promise hold on familiar sources? | Yes. 1.0% false positives, 94% of GPT text caught |
| Does it catch a model it never trained on? | Poorly. 35% of Claude text caught, against 94% for GPT |
| Does it hold on a genre it never saw? | Essays: **no, 86% flagged**. News and fiction: at most 0.1% flagged, but only 10% and 17% of GPT text caught |
| Is it biased against English learners? | Not here. Learner corpora were flagged at or below 0.1% by this detector when all genres were in training |
| Can it abstain when text looks unfamiliar? | Not reliably. See below |
| Can a few verified human texts repair it? | False positives yes, detection no. See below |

**The abstention gate was not a reliable fix.** The gate refuses to judge text far from anything in training. I compared it with a detector that has no gate and just a stricter threshold, matched to catch the same share of familiar AI text. With the gate refusing 20% of familiar text:

| Detector (300 words) | Unseen human essays flagged: gate | Stricter threshold | Unseen GPT essays caught: gate | Stricter threshold |
|---|---|---|---|---|
| Character n-gram (stronger) | 52% | **36%** | 61% | **93%** |
| Writing style (weaker) | **30%** | 44% | 57% | **90%** |

It helped the weaker detector's false positives and hurt the stronger one's. In both cases it went silent on AI essays about as often as human ones, so "unfamiliar" mostly meant "essay", not "likely to be a mistake".

![Gate against stricter threshold](results/gate_vs_strict.png)

**One hundred verified human essays restored the promise, at a cost.** Resetting the threshold brought false positives from 86% to 1.0% (0 to 2.4%). Recall on GPT essays fell from near 100% to 15%. A new threshold makes the detector safe in a new genre. It does not make it good there. Below 99 verified texts, a 1% promise is mathematically impossible with this method, so the code returns "never flag".

**Formatting was a smaller shortcut than I expected.** In the raw essays, 86% of human texts contain curly quotes and 4% of GPT texts do. A detector that sees only formatting reaches 0.76 AUROC on raw text and 0.67 after cleaning. The n-gram detector barely changes (0.997 to 0.995), so its accuracy does not depend on these cues. Every other experiment uses cleaned text.

## What I expected, and what changed

I started out expecting non-native English writers to be the ones falsely accused, as Liang et al. (2023) reported for other detectors. A one-seed pilot showed almost no false positives for learners and very large ones for the held-out essay genre. I then redesigned experiments 4 and 5 around genre, so they are exploratory rather than pre-planned. The pilot also exposed a loading bug: token log-probability files were being read as GPT essays. It is fixed and has a regression test.

## Method

- **Data.** [Ghostbuster](https://github.com/vivek3141/ghostbuster-data): human, GPT and Claude text in student essays, Reuters news and creative writing, about 1,000 texts per cell. Five extra human-only corpora are used for testing only.
- **Splits.** 50% train, 25% calibration, 25% test. News is split by journalist and other genres by prompt number, so no group crosses splits.
- **Detectors.** Logistic regression on writing-style features, and on character 2 to 4 grams.
- **Threshold.** Split conformal: the rank ceil((n + 1)(1 - 0.01)) human calibration score. It guarantees at most 1% false positives on average, but only if new text comes from the same distribution. The experiments test what happens when it does not.

## Run it

```bash
pip install -r requirements.txt
git clone --depth 1 https://github.com/vivek3141/ghostbuster-data   # about 2 GB
python -m pytest
python run_experiments.py --data ghostbuster-data                   # about 10 minutes, CPU only
python make_figures.py
```

`train_transformer.py` repeats the headline test with a fine-tuned transformer (DeBERTa-v3 by default) and needs a GPU. **It has only been smoke-tested with a tiny model, and no transformer results are reported here.**

## Limits

- These are classical detectors. Commercial and transformer detectors may behave differently.
- GPT and Claude texts date from 2023.
- Only three genres, so "essays break, news and fiction do not" is one observation, not a rule. I did not test why essays look AI-like to the detector.
- In the dataset, Claude essays do not share topics with the human essays of the same number, so Claude results on essays mix a new model with new topics.
- Extra corpora differ in topic and era as well as in who wrote them. Learner texts under the length limit were dropped.
- Even with essays in training, essay false positives were 2.3%, because the 1% promise is an average over genres.

## Related work

- Verma et al. (2023), *Ghostbuster*, arXiv:2305.15047. Source of the data.
- Liang et al. (2023), *GPT detectors are biased against non-native English writers*, arXiv:2304.02819.
- Zhu et al. (ACL 2025), *Reliably Bounding False Positives*, arXiv:2505.05084. Conformal thresholds for AI text detection.
- *How Short Is Too Short? Length-Conditional Calibration and Abstention for Detecting AI-Generated Text*, arXiv:2611.10901.

Conformal thresholds and abstention for detectors are not new. This project's focus is what happens when the genre changes, and whether abstention beats a stricter threshold matched on recall.
