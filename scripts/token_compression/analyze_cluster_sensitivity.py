"""Sensitivity analysis: passage-cluster bootstrap vs. item-level bootstrap.

Belebele items cluster within passages (~166 passages for 300 items); the
main analysis resamples items, which treats items within a passage as
independent. Here we recompute transfer-gap CIs with a passage-level cluster
bootstrap (resample passages with replacement, keep all their items) and
compare significance calls.

Both bootstraps are implemented as multinomial weight matrices, so the code
path is identical and nan-safe (weighted mean over non-missing items).

Output: results/token_compression/full/cluster_sensitivity_<slug>.csv
        + console summary of any significance flips.
"""

import argparse

import numpy as np
import pandas as pd

from config import RESULTS_DIR

FULL_DIR = RESULTS_DIR.parent / "full"
N_BOOT = 2000
RATE_NONE = -1.0


def weighted_boot_means(arr: np.ndarray, W: np.ndarray) -> np.ndarray:
    """(N_BOOT, n_cols) weighted nan-safe means for every column."""
    mask = np.isfinite(arr)
    filled = np.where(mask, arr, 0.0)
    num = W @ filled            # (N_BOOT, n_cols)
    den = W @ mask.astype(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        return num / den


def gap_table(arr, col_ix, langs, combos, W) -> pd.DataFrame:
    bm = weighted_boot_means(arr, W)
    pt = np.nanmean(arr, axis=0)

    def norm(col, lang, use_boot):
        f, n = col_ix[(lang, "full", RATE_NONE)], col_ix[(lang, "no_context", RATE_NONE)]
        if use_boot:
            den = bm[:, f] - bm[:, n]
            with np.errstate(invalid="ignore", divide="ignore"):
                return np.where(den > 0, (bm[:, col] - bm[:, n]) / den, np.nan)
        den = pt[f] - pt[n]
        return (pt[col] - pt[n]) / den if den > 0 else np.nan

    rows = []
    for method, rate in combos:
        for lang in langs:
            if lang == "EN":
                continue
            key, key_en = (lang, method, rate), ("EN", method, rate)
            if key not in col_ix or key_en not in col_ix:
                continue
            g_bt = norm(col_ix[key_en], "EN", True) - norm(col_ix[key], lang, True)
            g_bt = g_bt[np.isfinite(g_bt)]
            if len(g_bt) == 0:
                continue
            lo, hi = np.percentile(g_bt, [2.5, 97.5])
            rows.append({"lang": lang, "method": method,
                         "rate": None if rate == RATE_NONE else rate,
                         "gap": round(norm(col_ix[key_en], "EN", False)
                                      - norm(col_ix[key], lang, False), 3),
                         "ci_lo": round(lo, 3), "ci_hi": round(hi, 3), "sig": lo > 0})
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--slugs", default="gpt-5-4-mini,claude-haiku-4-5")
    args = parser.parse_args()

    for slug in args.slugs.split(","):
        files = sorted(FULL_DIR.glob(f"full_belebele_{slug}*.jsonl"))
        df = pd.concat([pd.read_json(f, lines=True) for f in files], ignore_index=True)
        df = df.drop_duplicates(["item_id", "lang", "condition", "rate"], keep="last")
        df["correct"] = df["correct"].astype(float)
        df["rate_k"] = df["rate"].fillna(RATE_NONE)

        wide = df.pivot_table(index="item_id", columns=["lang", "condition", "rate_k"],
                              values="correct", aggfunc="first")
        arr = wide.to_numpy(dtype=float)
        col_ix = {c: i for i, c in enumerate(wide.columns)}
        langs = sorted(df["lang"].unique())
        combos = sorted({(c[1], c[2]) for c in wide.columns
                         if c[1] not in ("full", "no_context")})
        n_items = arr.shape[0]

        passages = pd.Index(wide.index).str.split("#").str[0]
        pass_codes, pass_uniques = pd.factorize(passages)
        n_pass = len(pass_uniques)
        # item -> passage incidence matrix (n_pass x n_items)
        P = np.zeros((n_pass, n_items))
        P[pass_codes, np.arange(n_items)] = 1.0

        rng = np.random.default_rng(20260718)
        W_item = rng.multinomial(n_items, np.full(n_items, 1 / n_items),
                                 size=N_BOOT).astype(float)
        W_clust = rng.multinomial(n_pass, np.full(n_pass, 1 / n_pass),
                                  size=N_BOOT).astype(float) @ P

        g_item = gap_table(arr, col_ix, langs, combos, W_item)
        g_clust = gap_table(arr, col_ix, langs, combos, W_clust)
        merged = g_item.merge(g_clust, on=["lang", "method", "rate", "gap"],
                              suffixes=("_item", "_cluster"))
        merged.to_csv(FULL_DIR / f"cluster_sensitivity_{slug}.csv", index=False)

        n = len(merged)
        flips = merged[merged["sig_item"] != merged["sig_cluster"]]
        widen = (merged["ci_hi_cluster"] - merged["ci_lo_cluster"]) / \
                (merged["ci_hi_item"] - merged["ci_lo_item"])
        print(f"\n=== {slug}: {n_items} items in {n_pass} passages ===")
        print(f"comparisons: {n}; sig (item): {int(merged['sig_item'].sum())}; "
              f"sig (cluster): {int(merged['sig_cluster'].sum())}; "
              f"flips: {len(flips)}; median CI widening: {widen.median():.3f}x")
        if len(flips):
            print(flips[["lang", "method", "rate", "gap",
                         "ci_lo_item", "ci_lo_cluster"]].to_string(index=False))
        # Headline check: LLMLingua-2 gaps specifically
        for rate in [0.5, 0.33]:
            s = merged[(merged["method"] == "llmlingua2") & (merged["rate"] == rate)]
            print(f"llmlingua2 @{rate}: item {int(s['sig_item'].sum())}/{len(s)} sig -> "
                  f"cluster {int(s['sig_cluster'].sum())}/{len(s)} sig")


if __name__ == "__main__":
    main()
