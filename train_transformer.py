"""Repeat the headline test with a fine-tuned transformer. Needs a GPU.

    pip install torch transformers accelerate sentencepiece protobuf
    python train_transformer.py --data ghostbuster-data --model microsoft/deberta-v3-base

Trains twice per seed: once on all genres, once with --hold-out removed. Thresholds are
set exactly as in run_experiments.py, so results line up with results/4_new_genre.csv.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

from silent_detector.calibrate import conformal_threshold
from silent_detector.data import first_words, load_main, load_writers, split_groups


def batches(tok, texts, size, labels=None, shuffle=False):
    def collate(idx):
        b = tok([texts[i] for i in idx], truncation=True, max_length=512, padding=True, return_tensors="pt")
        if labels is not None:
            b["labels"] = torch.tensor([labels[i] for i in idx])
        return b
    return DataLoader(range(len(texts)), batch_size=size, shuffle=shuffle, collate_fn=collate)


@torch.no_grad()
def score(model, tok, texts, device, size=32):
    model.eval()
    out = []
    for b in batches(tok, list(texts), size):
        z = model(**b.to(device)).logits.float()
        out.append((z[:, 1] - z[:, 0]).cpu().numpy())
    return np.concatenate(out)


def train(a, texts, labels, val_texts, val_labels, device):
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForSequenceClassification.from_pretrained(a.model, num_labels=2).float().to(device)
    dl = batches(tok, texts, a.batch, labels, shuffle=True)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    total = len(dl) * a.epochs
    sched = get_linear_schedule_with_warmup(opt, int(0.1 * total), total)
    amp = device == "cuda" and torch.cuda.is_bf16_supported()
    for ep in range(a.epochs):
        model.train()
        running = []
        for i, b in enumerate(dl):
            with torch.autocast(device, dtype=torch.bfloat16, enabled=amp):
                loss = model(**b.to(device)).loss
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); opt.zero_grad()
            running.append(loss.item())
            if i % 50 == 0:
                print(f"  epoch {ep} step {i}/{len(dl)} loss {np.mean(running[-50:]):.4f} grad {norm:.2f}", flush=True)
        # Training loss falling while this stalls points at the data, not the optimiser.
        acc = ((score(model, tok, val_texts, device) > 0) == np.array(val_labels, bool)).mean()
        print(f"  epoch {ep} calibration-split accuracy {acc:.3f}", flush=True)
    return model, tok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--model", default="microsoft/deberta-v3-base")
    ap.add_argument("--hold-out", default="essay")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--limit", type=int, default=0, help="use only this many texts per split (smoke test)")
    ap.add_argument("--out", default="results/transformer.csv")
    a = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    df, writers = load_main(a.data), load_writers(a.data)
    bawe = writers[writers.writer.str.startswith("BAWE")]
    rows = []
    for seed in range(a.seeds):
        torch.manual_seed(seed)
        df["split"] = split_groups(df, seed)
        for hold in (None, a.hold_out):
            print(f"seed {seed}, held out: {hold}", flush=True)
            pick = lambda s: (lambda g: g.sample(min(a.limit, len(g)), random_state=seed) if a.limit else g)(
                df[(df.split == s) & df.generator.isin(["human", "gpt"])])
            tr, cal, te = pick("train"), pick("cal"), pick("test")
            fam_tr, fam_cal = tr[tr.genre != hold], cal[cal.genre != hold]
            # One short and one long crop of each text, as in run_experiments.py.
            x = [first_words(t, n) for n in (75, 300) for t in fam_tr.text]
            y = list((fam_tr.generator != "human").astype(int)) * 2
            model, tok = train(a, x, y, [first_words(t, 300) for t in fam_cal.text],
                               list(fam_cal.generator != "human"), device)
            for n in (75, 300):
                s = lambda g: score(model, tok, [first_words(t, n) for t in g.text], device)
                th = conformal_threshold(s(fam_cal[fam_cal.generator == "human"]), 0.01)
                tgt = te[te.genre == a.hold_out]
                rows.append(dict(model=a.model, seed=seed, words=n, held_out=hold or "none", tested_on=a.hold_out,
                                 fpr=(s(tgt[tgt.generator == "human"]) > th).mean(),
                                 recall=(s(tgt[tgt.generator == "gpt"]) > th).mean(),
                                 bawe_fpr=(s(bawe.head(a.limit or None)) > th).mean()))
                print(rows[-1], flush=True)
            Path(a.out).parent.mkdir(exist_ok=True)
            pd.DataFrame(rows).to_csv(a.out, index=False)
            del model


if __name__ == "__main__":
    main()
