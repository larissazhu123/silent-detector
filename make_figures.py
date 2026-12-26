"""Draw both README figures from results/*.csv."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

RED, BLUE, GREY, INK = "#c2410c", "#2563a8", "#8a8f98", "#22262b"
plt.rcParams.update({"font.size": 11, "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK,
                     "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False})
KEY = "detector == 'char n-gram' and words == 300"


def stat(d, col):
    return d[col].mean() * 100, d[col].min() * 100, d[col].max() * 100


def broken_promise():
    s = pd.read_csv("results/1_shortcut.csv").query(
        "detector == 'char n-gram' and input == 'cleaned' and genre == 'essay'")
    g = pd.read_csv("results/4_new_genre.csv").query(KEY + " and held_out == 'essay' and budget == 0")
    o = pd.read_csv("results/6_outside_check.csv").query(KEY + " and held_out == 'essay'")
    r = pd.read_csv("results/5_repair.csv").query(KEY + " and held_out == 'essay' and k == 100 and alpha == 0.01")
    bars = [("Essays in training data", stat(s, "fpr"), BLUE),
            ("Essays never seen", stat(g, "gate_fpr"), RED),
            ("BAWE essays, never seen\n(separate human corpus)",
             stat(o[o.writer.str.startswith("BAWE")], "fpr"), RED),
            ("Essays never seen, threshold reset\nwith 100 verified human essays", stat(r, "fpr"), BLUE)]
    fig, ax = plt.subplots(figsize=(9, 3.9))
    for i, (_, (m, lo, hi), c) in enumerate(bars):
        ax.barh(i, m, color=c, height=0.58)
        ax.plot([lo, hi], [i, i], color=INK, lw=1.3)
        ax.text(hi + 1.5, i, f"{m:.0f}%", va="center", weight="bold")
    ax.axvline(1, color=INK, ls=":", lw=1.2)
    ax.text(2, -0.62, "promised: 1%", fontsize=9.5)
    ax.set_yticks(range(len(bars)), [b[0] for b in bars])
    ax.set_ylim(len(bars) - 0.5, -0.85)
    ax.set_xlim(0, 100)
    ax.set_xlabel("Human essays wrongly flagged as AI (%), mean and range over 5 seeds")
    ax.set_title("A 1% false positive promise breaks on a new genre", loc="left", weight="bold", pad=12)
    fig.tight_layout()
    fig.savefig("results/broken_promise.png", dpi=170)


def gate_vs_strict():
    d = pd.read_csv("results/4_new_genre.csv").query(KEY + " and held_out == 'essay'")
    d = d.groupby("budget").mean(numeric_only=True) * 100
    fig, ax = plt.subplots(figsize=(7.4, 4.3))
    for col, c, lab in [("gate_fpr", RED, "Familiarity gate"), ("strict_fpr", BLUE, "Stricter threshold")]:
        ax.plot(d.familiar_recall, d[col], "o-", color=c, lw=2)
        ax.text(d.familiar_recall.iloc[-1] - 0.8, d[col].iloc[-1], lab, color=c, ha="right", va="center", weight="bold")
    ax.set_xlim(72, 98)
    ax.set_ylim(0, 100)
    ax.set_xlabel("AI text still caught in familiar genres (%)")
    ax.set_ylabel("Unseen human essays wrongly flagged (%)")
    ax.set_title("For the stronger detector, abstaining loses to a stricter threshold", loc="left", weight="bold", pad=12, fontsize=11.5)
    fig.tight_layout()
    fig.savefig("results/gate_vs_strict.png", dpi=170)


if __name__ == "__main__":
    broken_promise()
    gate_vs_strict()
