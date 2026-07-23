"""Paper figures from full-study + pilot data.

Outputs PDF (for LaTeX) and PNG (for preview) into
results/token_compression/paper/figures/.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import RESULTS_DIR

FULL_DIR = RESULTS_DIR.parent / "full"
PAPER_DIR = RESULTS_DIR.parent / "paper"
FIG_DIR = PAPER_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

LANGS = ["EN", "PL", "LV", "FI", "ET", "LT", "UK", "ZH", "AR", "HI"]
CORE6 = ["EN", "PL", "LV", "FI", "ET", "LT"]
LANG_COLORS = {"EN": "#111111", "LT": "#c0392b", "LV": "#d35400", "ET": "#8e44ad",
               "PL": "#2980b9", "FI": "#16a085", "UK": "#f39c12", "ZH": "#e74c3c",
               "AR": "#27ae60", "HI": "#7f8c8d"}
MODELS = {"gpt-5-4-mini": "GPT-5.4-mini", "claude-haiku-4-5": "Claude Haiku 4.5"}
# Final roster (2026-07-22): Qwen3.5 397B dropped — older generation, CN
# open-weights already covered by DeepSeek/Kimi/MiniMax, and slowest to eval.
ALL_MODELS = {
    "gpt-5-4-mini": "GPT-5.4-mini", "claude-haiku-4-5": "Claude Haiku 4.5",
    "gpt-5-6-luna": "GPT-5.6-luna", "gemini-3-5-flash": "Gemini 3.5 Flash",
    "nexos-llama-4-maverick": "Llama 4 Maverick",
    "nexos-mistral-medium-3-5": "Mistral Medium 3.5",
    "nexos-deepseek-v4-flash": "DeepSeek V4 Flash", "nexos-kimi-k2-6": "Kimi K2.6",
    "nexos-minimax-m3": "MiniMax M3", "nexos-nova-2-lite": "Nova 2 Lite",
    "nexos-qwen3-7-plus": "Qwen 3.7 Plus",
}

plt.rcParams.update({
    "font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
    "figure.dpi": 150, "savefig.bbox": "tight",
})


def save(fig, name: str) -> None:
    fig.savefig(FIG_DIR / f"{name}.pdf")
    fig.savefig(FIG_DIR / f"{name}.png")
    plt.close(fig)
    print(f"  {name}")


def fig_rate_curves() -> None:
    """Normalized score vs keep-rate for LLMLingua-2, per language, both models."""
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.8), sharey=True)
    for ax, (slug, label) in zip(axes, MODELS.items()):
        sc = pd.read_csv(FULL_DIR / f"scores_{slug}.csv")
        ll2 = sc[sc["method"] == "llmlingua2"]
        for lang in LANGS:
            sub = ll2[ll2["lang"] == lang].sort_values("rate")
            ax.plot(sub["rate"], sub["norm_score"], marker="o", ms=3.5,
                    lw=2.2 if lang == "EN" else 1.3,
                    color=LANG_COLORS[lang], label=lang)
        ax.axhline(0.8, color="gray", lw=0.7, ls="--")
        ax.set_xlabel("Keep-rate (fraction of tokens retained)")
        ax.set_title(label, fontsize=9)
        ax.set_xticks([0.33, 0.5, 0.75])
        ax.invert_xaxis()  # deeper compression to the right
    axes[0].set_ylabel("Normalized context utilization")
    axes[0].text(0.44, 0.815, "0.8 threshold", fontsize=7, color="gray")
    axes[1].legend(frameon=False, fontsize=7.5, ncol=2, loc="lower left")
    save(fig, "fig_rate_curves")


def fig_method_gap() -> None:
    """Mean transfer gap vs EN @0.33 per method (GPT), per-language points."""
    gaps = pd.read_csv(FULL_DIR / "transfer_gaps_gpt-5-4-mini.csv")
    methods = ["llmlingua2", "tfidf", "truncation", "random", "lemma_stop"]
    labels = ["LLMLingua-2\n(learned)", "TF-IDF\n(extractive)", "Truncation",
              "Random\npruning", "Lemma+stop\n(deterministic)"]
    sel = gaps[((gaps["rate"] == 0.33) | (gaps["method"] == "lemma_stop"))]

    fig, ax = plt.subplots(figsize=(4.6, 2.8))
    for i, m in enumerate(methods):
        sub = sel[sel["method"] == m]
        mean = sub["gap"].mean()
        ax.bar(i, mean, width=0.55, color="#c0392b" if m == "llmlingua2" else "#95a5a6",
               alpha=0.85, zorder=2)
        for _, r in sub.iterrows():
            ax.plot(i + np.random.default_rng(hash(r["lang"]) % 2**32).uniform(-0.15, 0.15),
                    r["gap"], "o", ms=3.5, color=LANG_COLORS[r["lang"]], zorder=3)
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xticks(range(len(methods)), labels, fontsize=7.5)
    ax.set_ylabel("Transfer gap vs EN\n(normalized score)")
    handles = [plt.Line2D([], [], marker="o", ls="", color=LANG_COLORS[l], label=l, ms=4)
               for l in LANGS if l != "EN"]
    ax.legend(handles=handles, frameon=False, fontsize=7, ncol=5,
              loc="upper right", columnspacing=0.8, handletextpad=0.1)
    save(fig, "fig_method_gap")


def fig_longctx() -> None:
    """Long-context (8 passages) normalized utilization per language and method."""
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.8), sharey=True)
    for ax, (slug, label) in zip(axes, MODELS.items()):
        df = pd.read_json(RESULTS_DIR / f"longctx_{slug}.jsonl", lines=True)
        df["correct"] = df["correct"].astype(float)

        def norm(sub, cond):
            f = sub.loc[sub["condition"] == "full", "correct"].mean()
            nc = sub.loc[sub["condition"] == "no_context", "correct"].mean()
            c = sub.loc[sub["condition"] == cond, "correct"].mean()
            return (c - nc) / (f - nc) if f > nc else np.nan

        conds = [("llmlingua2", "LLMLingua-2 @0.33", "#c0392b"),
                 ("lemma_stop", "Lemma+stop @achieved", "#2980b9"),
                 ("truncation", "Truncation @0.33", "#95a5a6")]
        x = np.arange(len(CORE6))
        w = 0.26
        for k, (cond, clabel, color) in enumerate(conds):
            vals = [norm(df[df["lang"] == l], cond) for l in CORE6]
            ax.bar(x + (k - 1) * w, vals, width=w, color=color, label=clabel, alpha=0.9)
        ax.axhline(0, color="black", lw=0.8)
        ax.set_xticks(x, CORE6)
        ax.set_title(label, fontsize=9)
    axes[0].set_ylabel("Normalized context utilization")
    handles, labels_ = axes[0].get_legend_handles_labels()
    # Figure-level legend above the panels; an in-axes legend overlaps the bars.
    fig.legend(handles, labels_, frameon=False, fontsize=8, ncol=3,
               loc="lower center", bbox_to_anchor=(0.5, 0.96))
    save(fig, "fig_longctx")


def fig_model_heatmap() -> None:
    """LLMLingua-2 transfer gap vs EN @0.5 across all target models (heatmap)."""
    rows = []
    for slug, label in ALL_MODELS.items():
        p = FULL_DIR / f"transfer_gaps_{slug}.csv"
        if not p.exists():
            continue
        g = pd.read_csv(p)
        g = g[(g["method"] == "llmlingua2") & (g["rate"] == 0.5)]
        for _, r in g.iterrows():
            rows.append({"model": label, "lang": r["lang"], "gap": r["gap"], "sig": r["sig"]})
    df = pd.DataFrame(rows)
    langs = [l for l in LANGS if l != "EN" and l in set(df["lang"])]
    models = [m for m in ALL_MODELS.values() if m in set(df["model"])]
    mat = np.full((len(models), len(langs)), np.nan)
    sig = np.zeros_like(mat, dtype=bool)
    for _, r in df.iterrows():
        if r["lang"] in langs:
            i, j = models.index(r["model"]), langs.index(r["lang"])
            mat[i, j] = r["gap"]
            sig[i, j] = r["sig"]

    fig, ax = plt.subplots(figsize=(6.2, 0.55 * len(models) + 1.0))
    im = ax.imshow(mat, cmap="Reds", vmin=0, vmax=0.7, aspect="auto")
    ax.set_xticks(range(len(langs)), langs)
    ax.set_yticks(range(len(models)), models, fontsize=8)
    for i in range(len(models)):
        for j in range(len(langs)):
            if not np.isnan(mat[i, j]):
                mark = "*" if sig[i, j] else ""
                color = "white" if mat[i, j] > 0.4 else "black"
                ax.text(j, i, f"{mat[i, j]:+.2f}{mark}", ha="center", va="center",
                        fontsize=6.8, color=color)
    ax.set_title("LLMLingua-2 transfer gap vs EN at keep-rate 0.5 (* = 95% CI excludes 0)",
                 fontsize=8.5)
    fig.colorbar(im, ax=ax, shrink=0.8, label="gap")
    save(fig, "fig_model_heatmap")


def fig_learned_compressors() -> None:
    """Transfer gap @0.5 for all four learned compressors (GPT-5.4-mini).

    Kompress ZH is excluded from the bar mean: Kompress is a no-op on Han
    script (achieved rate ~0.96), so its 'compressed' ZH is nearly full
    context and the negative gap is an artifact; shown as an open marker.
    """
    gaps = pd.read_csv(FULL_DIR / "transfer_gaps_gpt-5-4-mini.csv")
    methods = [("llmlingua2", 0.5, "LLMLingua-2\n(XLM-R, EN-trained)"),
               ("ll2_mbert", 0.5, "LLMLingua-2\n(mBERT, EN-trained)"),
               ("kompress", 0.5, "Kompress-v2\n(ModernBERT, EN-trained)"),
               ("xprovence", 0.5, "XProvence v1\n(BGE-M3, multilingual)")]

    fig, ax = plt.subplots(figsize=(6.6, 2.9))
    for i, (m, rate, _) in enumerate(methods):
        sub = gaps[(gaps["method"] == m) & (gaps["rate"] == rate)]
        bar_langs = sub[~((sub["lang"] == "ZH") & (m == "kompress"))]
        mean = bar_langs["gap"].mean()
        ax.bar(i, mean, width=0.55,
               color="#2980b9" if m == "xprovence" else "#c0392b", alpha=0.85, zorder=2)
        for _, r in sub.iterrows():
            artifact = r["lang"] == "ZH" and m == "kompress"
            jitter = np.random.default_rng(hash(r["lang"]) % 2**32).uniform(-0.15, 0.15)
            ax.plot(i + jitter, r["gap"], "o", ms=4,
                    mfc="none" if artifact else LANG_COLORS[r["lang"]],
                    color=LANG_COLORS[r["lang"]], zorder=3)
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xticks(range(len(methods)), [m[2] for m in methods], fontsize=7)
    ax.set_ylabel("Transfer gap vs EN\n(normalized score)")
    handles = [plt.Line2D([], [], marker="o", ls="", color=LANG_COLORS[l], label=l, ms=4)
               for l in LANGS if l != "EN"]
    ax.legend(handles=handles, frameon=False, fontsize=6.5, ncol=3,
              loc="upper right", columnspacing=0.7, handletextpad=0.1)
    save(fig, "fig_learned_compressors")


def fig_premium() -> None:
    """Token premium vs EN per language and tokenizer (Belebele corpus totals)."""
    prem = pd.read_csv(RESULTS_DIR / "premium.csv")
    toks = [("o200k", "o200k (GPT family)"), ("qwen25", "Qwen2.5"), ("xlmr", "XLM-R")]
    langs = [l for l in LANGS if l != "EN"]

    fig, ax = plt.subplots(figsize=(6.4, 2.6))
    x = np.arange(len(langs))
    w = 0.26
    colors = ["#34495e", "#2980b9", "#95a5a6"]
    for k, ((tok, tlabel), c) in enumerate(zip(toks, colors)):
        vals = [prem[(prem["lang"] == l) & (prem["tokenizer"] == tok)]["premium_corpus"].iloc[0]
                for l in langs]
        ax.bar(x + (k - 1) * w, vals, width=w, color=c, label=tlabel, alpha=0.9)
    ax.axhline(1.0, color="black", lw=0.8)
    ax.set_xticks(x, langs)
    ax.set_ylabel("Token premium vs EN")
    ax.legend(frameon=False, fontsize=7)
    save(fig, "fig_premium")


if __name__ == "__main__":
    print("Generuojamos figuros:")
    fig_rate_curves()
    fig_method_gap()
    fig_longctx()
    fig_premium()
    fig_model_heatmap()
    fig_learned_compressors()
    print(f"-> {FIG_DIR}")
