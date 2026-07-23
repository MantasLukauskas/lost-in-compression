"""Generate LaTeX table fragments for the paper appendix from result files.

Outputs .tex fragments to results/token_compression/paper/tables/.
"""

import pandas as pd

from config import RESULTS_DIR

FULL_DIR = RESULTS_DIR.parent / "full"
TAB_DIR = RESULTS_DIR.parent / "paper" / "tables"
TAB_DIR.mkdir(parents=True, exist_ok=True)

LANGS = ["EN", "PL", "LV", "FI", "ET", "LT", "UK", "ZH", "AR", "HI"]
MODELS = {"gpt-5-4-mini": "GPT-5.4-mini", "claude-haiku-4-5": "Claude Haiku 4.5"}
# All target models in reporting order (primary first, then replication).
ALL_MODELS = {
    "gpt-5-4-mini": "GPT-5.4-mini", "claude-haiku-4-5": "Claude Haiku 4.5",
    "gpt-5-6-luna": "GPT-5.6-luna", "gemini-3-5-flash": "Gemini 3.5 Flash",
    "nexos-llama-4-maverick": "Llama 4 Maverick",
    "nexos-mistral-medium-3-5": "Mistral Medium 3.5",
    "nexos-deepseek-v4-flash": "DeepSeek V4 Flash", "nexos-kimi-k2-6": "Kimi K2.6",
    "nexos-minimax-m3": "MiniMax M3", "nexos-nova-2-lite": "Nova 2 Lite",
    "nexos-qwen3-7-plus": "Qwen 3.7 Plus",
}
COND_LABELS = {
    "full": r"Full context", "no_context": r"No context",
    "llmlingua2": r"LLMLingua-2 (XLM-R)", "ll2_mbert": r"LLMLingua-2 (mBERT)",
    "tfidf": r"TF-IDF", "truncation": r"Truncation", "random": r"Random pruning",
    "lemma_stop": r"Lemma+stopword",
    "kompress": r"Kompress-v2", "xprovence": r"XProvence v1 (thr.)",
    "xprovence_v2": r"XProvence v2 (thr.)",
}
# (condition, rates) beyond the shared 0.75/0.5/0.33 grid; xprovence "rates"
# are pruning thresholds, kompress uses its word-ratio knob at 0.5/0.33.
EXTRA_CONDS = [("kompress", [0.5, 0.33]), ("xprovence", [0.1, 0.5]),
               ("xprovence_v2", [0.1, 0.5])]


def load_merged(slug: str) -> pd.DataFrame:
    files = sorted(FULL_DIR.glob(f"full_belebele_{slug}*.jsonl"))
    files = [f for f in files if "_newmodel" not in f.name]
    df = pd.concat([pd.read_json(f, lines=True) for f in files], ignore_index=True)
    df = df.drop_duplicates(["item_id", "lang", "condition", "rate"], keep="last")
    df["correct"] = df["correct"].astype(float)
    return df


def acc_table(slug: str) -> str:
    df = load_merged(slug)
    lines = [
        r"\begin{tabular}{ll" + "c" * len(LANGS) + "}", r"\toprule",
        r"Condition & Rate & " + " & ".join(LANGS) + r" \\", r"\midrule",
    ]

    def row(cond, rate, label, rate_label):
        sub = df[df["condition"] == cond]
        sub = sub[sub["rate"].isna()] if rate is None else sub[sub["rate"] == rate]
        accs = []
        for l in LANGS:
            v = sub[sub["lang"] == l]["correct"].mean() * 100
            accs.append("--" if pd.isna(v) else f"{v:.1f}")
        return f"{label} & {rate_label} & " + " & ".join(accs) + r" \\"

    lines.append(row("full", None, COND_LABELS["full"], "--"))
    lines.append(row("no_context", None, COND_LABELS["no_context"], "--"))
    lines.append(row("lemma_stop", None, COND_LABELS["lemma_stop"], "$\\sim$0.72"))
    lines.append(r"\midrule")
    for cond in ["llmlingua2", "ll2_mbert", "tfidf", "truncation", "random"]:
        for rate in [0.75, 0.5, 0.33]:
            label = COND_LABELS[cond] if rate == 0.75 else ""
            lines.append(row(cond, rate, label, f"{rate:.2f}"))
        lines.append(r"\midrule")
    for cond, rates in EXTRA_CONDS:
        if not (df["condition"] == cond).any():
            continue
        for k, rate in enumerate(rates):
            label = COND_LABELS[cond] if k == 0 else ""
            lines.append(row(cond, rate, label, f"{rate:.2f}"))
        lines.append(r"\midrule")
    lines[-1] = r"\bottomrule"
    lines.append(r"\end{tabular}")
    return "\n".join(lines)


def gaps_table() -> str:
    frames = []
    for slug, label in MODELS.items():
        g = pd.read_csv(FULL_DIR / f"transfer_gaps_{slug}.csv")
        g = g[(g["method"] == "llmlingua2") & g["lang"].isin(LANGS)].copy()
        g["model"] = label
        frames.append(g)
    g = pd.concat(frames)

    lines = [
        r"\begin{tabular}{llccc}", r"\toprule",
        r"Model & Language & $\keeprate=0.75$ & $\keeprate=0.5$ & $\keeprate=0.33$ \\",
        r"\midrule",
    ]
    for label in MODELS.values():
        for i, lang in enumerate([l for l in LANGS if l != "EN"]):
            cells = []
            for rate in [0.75, 0.5, 0.33]:
                r_ = g[(g["model"] == label) & (g["lang"] == lang) & (g["rate"] == rate)].iloc[0]
                cell = f"{r_['gap']:+.2f} [{r_['ci_lo']:+.2f}, {r_['ci_hi']:+.2f}]"
                if r_["sig"]:
                    cell = r"\textbf{" + cell + "}"
                cells.append(cell)
            mod = label if i == 0 else ""
            lines.append(f"{mod} & {lang} & " + " & ".join(cells) + r" \\")
        lines.append(r"\midrule")
    lines[-1] = r"\bottomrule"
    lines.append(r"\end{tabular}")
    return "\n".join(lines)


def allmodels_gap_table() -> str:
    """Per-model LLMLingua-2 transfer gap: mean over non-EN langs, ZH, #sig.

    Compact cross-model summary (exact numbers behind the heatmap) at both
    reported rates. Reduced-grid models have no 0.75 point, shown as '--'.
    """
    non_en = [l for l in LANGS if l != "EN"]
    lines = [
        r"\begin{tabular}{lcccc}", r"\toprule",
        r"\multirow{2}{*}{Model} & \multicolumn{2}{c}{$\keeprate=0.5$} & "
        r"\multicolumn{2}{c}{$\keeprate=0.33$} \\",
        r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}",
        r" & mean gap (ZH) & \#sig & mean gap (ZH) & \#sig \\", r"\midrule",
    ]
    for slug, label in ALL_MODELS.items():
        p = FULL_DIR / f"transfer_gaps_{slug}.csv"
        if not p.exists():
            continue
        g = pd.read_csv(p)
        g = g[g["method"] == "llmlingua2"]
        cells = []
        for rate in [0.5, 0.33]:
            s = g[g["rate"] == rate]
            s = s[s["lang"].isin(non_en)]
            if s.empty:
                cells += ["--", "--"]
                continue
            mean = s["gap"].mean()
            zh = s[s["lang"] == "ZH"]["gap"]
            zh_s = f"{zh.iloc[0]:+.2f}" if len(zh) else "--"
            cells.append(f"${mean:+.2f}$ (${zh_s}$)")
            cells.append(f"{int(s['sig'].sum())}/{len(s)}")
        lines.append(f"{label} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines)


def arbitrage_table() -> str:
    df = pd.read_csv(RESULTS_DIR / "arbitrage_comparison.csv", index_col=0)
    lines = [
        r"\begin{tabular}{lcccccc}", r"\toprule",
        r"Language & Native full & NLLB full & Native LL2@0.33 & NLLB+LL2 & "
        r"Cost NLLB & Cost NLLB+LL2 \\", r"\midrule",
    ]
    for lang in [l for l in LANGS if l != "EN" and l in df.index]:
        r_ = df.loc[lang]
        lines.append(
            f"{lang} & {r_['native_full']:.1f} & {r_['nllb_full']:.1f} & "
            f"{r_['native_ll2']:.1f} & {r_['nllb_ll2']:.1f} & "
            f"{r_['cost_nllb_full']:.2f} & {r_['cost_nllb_ll2']:.2f} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines)


def eurlex_table() -> str:
    """Consolidated micro-F1 from the three rate runs + title-only control.

    Numbers transcribed from run logs (per-rate summary CSVs were overwritten
    by successive runs); title-only from eurlex_titleonly.csv.
    """
    data = {
        "full": {"EN": 0.458, "ET": 0.477, "FI": 0.449, "LT": 0.461, "LV": 0.460, "PL": 0.452},
        "ll2_033": {"EN": 0.429, "ET": 0.442, "FI": 0.453, "LT": 0.428, "LV": 0.438, "PL": 0.455},
        "ll2_015": {"EN": 0.444, "ET": 0.462, "FI": 0.473, "LT": 0.459, "LV": 0.422, "PL": 0.446},
        "ll2_005": {"EN": 0.463, "ET": 0.351, "FI": 0.430, "LT": 0.385, "LV": 0.442, "PL": 0.440},
        "trunc_005": {"EN": 0.429, "ET": 0.450, "FI": 0.468, "LT": 0.444, "LV": 0.452, "PL": 0.435},
        "no_context": {"EN": 0.086, "ET": 0.087, "FI": 0.088, "LT": 0.088, "LV": 0.089, "PL": 0.090},
    }
    title = pd.read_csv(RESULTS_DIR / "eurlex_titleonly.csv", index_col=0)
    langs6 = ["EN", "PL", "LV", "FI", "ET", "LT"]  # EURLEX arm ran on the core set
    labels = [
        ("full", "Full document"), ("ll2_033", r"LLMLingua-2 @0.33"),
        ("ll2_015", r"LLMLingua-2 @0.15"), ("ll2_005", r"LLMLingua-2 @0.05"),
        ("trunc_005", r"Truncation @0.05"), ("title", r"Title only ($\sim$0.05)"),
        ("no_context", "No document"),
    ]
    lines = [
        r"\begin{tabular}{lcccccc}", r"\toprule",
        r"Condition & " + " & ".join(langs6) + r" \\", r"\midrule",
    ]
    for key, label in labels:
        if key == "title":
            vals = [f"{title.loc[l, 'micro_f1_title_only']:.2f}" for l in langs6]
        else:
            vals = [f"{data[key][l]:.2f}" for l in langs6]
        lines.append(f"{label} & " + " & ".join(vals) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines)


if __name__ == "__main__":
    for slug in MODELS:
        (TAB_DIR / f"tab_acc_{slug}.tex").write_text(acc_table(slug))
        print(f"tab_acc_{slug}.tex")
    (TAB_DIR / "tab_gaps.tex").write_text(gaps_table())
    (TAB_DIR / "tab_allmodels.tex").write_text(allmodels_gap_table())
    (TAB_DIR / "tab_arbitrage.tex").write_text(arbitrage_table())
    (TAB_DIR / "tab_eurlex.tex").write_text(eurlex_table())
    print("tab_gaps.tex, tab_allmodels.tex, tab_arbitrage.tex, tab_eurlex.tex")
    print(f"-> {TAB_DIR}")
