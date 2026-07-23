"""Full-study analysis: transfer gaps with bootstrap CIs + headroom summary.

Reads all full_belebele_<slug>*.jsonl shards (base, _ext, _mbert6, _newmodel)
and merges them. Vectorized item-level paired bootstrap.

Outputs (results/token_compression/full/):
  scores_<slug>.csv         - per lang x method x rate: acc, normalized score
  transfer_gaps_<slug>.csv  - gap vs EN with 95% bootstrap CI
  headroom_<slug>.csv       - deepest rate with normalized score >= 0.8
"""

import argparse

import numpy as np
import pandas as pd

from config import RESULTS_DIR

FULL_DIR = RESULTS_DIR.parent / "full"
N_BOOT = 2000
METHODS = ["llmlingua2", "ll2_mbert", "tfidf", "truncation", "random"]
RATE_NONE = -1.0


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--slug", default="gpt-5-4-mini")
    args = parser.parse_args()

    files = sorted(FULL_DIR.glob(f"full_belebele_{args.slug}*.jsonl"))
    print("Failai:", [f.name for f in files])
    df = pd.concat([pd.read_json(f, lines=True) for f in files], ignore_index=True)
    df = df.drop_duplicates(["item_id", "lang", "condition", "rate"], keep="last")
    df["correct"] = df["correct"].astype(float)
    df["rate_k"] = df["rate"].fillna(RATE_NONE)

    wide = df.pivot_table(index="item_id", columns=["lang", "condition", "rate_k"],
                          values="correct", aggfunc="first")
    arr = wide.to_numpy(dtype=float)
    col_ix = {c: i for i, c in enumerate(wide.columns)}
    langs = sorted(df["lang"].unique())
    n_items = arr.shape[0]

    rng = np.random.default_rng(20260718)
    boot_idx = rng.integers(0, n_items, size=(N_BOOT, n_items))

    def boot_mean(col):  # (N_BOOT,) nan-safe resampled means
        return np.nanmean(arr[:, col][boot_idx], axis=1)

    def pt_mean(col):
        return np.nanmean(arr[:, col])

    base = {}
    for lang in langs:
        f_col, n_col = col_ix[(lang, "full", RATE_NONE)], col_ix[(lang, "no_context", RATE_NONE)]
        base[lang] = {
            "full_pt": pt_mean(f_col), "nc_pt": pt_mean(n_col),
            "full_bt": boot_mean(f_col), "nc_bt": boot_mean(n_col),
        }

    # Derive (method, rate) combos from the data so extra compressor shards
    # (kompress, xprovence with threshold-as-rate) are analyzed automatically.
    combos = sorted({(c[1], c[2]) for c in wide.columns
                     if c[1] not in ("full", "no_context")})

    rows, gap_rows = [], []
    for method, rate in combos:
            norm_pt, norm_bt = {}, {}
            for lang in langs:
                key = (lang, method, rate)
                if key not in col_ix:
                    continue
                c = col_ix[key]
                b = base[lang]
                denom_pt = b["full_pt"] - b["nc_pt"]
                norm_pt[lang] = (pt_mean(c) - b["nc_pt"]) / denom_pt if denom_pt > 0 else np.nan
                denom_bt = b["full_bt"] - b["nc_bt"]
                with np.errstate(divide="ignore", invalid="ignore"):
                    norm_bt[lang] = np.where(denom_bt > 0,
                                             (boot_mean(c) - b["nc_bt"]) / denom_bt, np.nan)
                rows.append({"lang": lang, "method": method,
                             "rate": None if rate == RATE_NONE else rate,
                             "acc": round(pt_mean(c) * 100, 1),
                             "norm_score": round(norm_pt[lang], 3)})
            if "EN" not in norm_pt:
                continue
            for lang in norm_pt:
                if lang == "EN":
                    continue
                gaps_bt = norm_bt["EN"] - norm_bt[lang]
                gaps_bt = gaps_bt[~np.isnan(gaps_bt)]
                if len(gaps_bt) == 0:
                    continue
                lo, hi = np.percentile(gaps_bt, [2.5, 97.5])
                gap_rows.append({"lang": lang, "method": method,
                                 "rate": None if rate == RATE_NONE else rate,
                                 "gap": round(norm_pt["EN"] - norm_pt[lang], 3),
                                 "ci_lo": round(lo, 3), "ci_hi": round(hi, 3),
                                 "sig": lo > 0})
            print(f"{method} rate={rate}: done")

    sc = pd.DataFrame(rows)
    sc.to_csv(FULL_DIR / f"scores_{args.slug}.csv", index=False)
    gaps = pd.DataFrame(gap_rows)
    gaps.to_csv(FULL_DIR / f"transfer_gaps_{args.slug}.csv", index=False)

    hr_rows = []
    for (lang, method), g in sc[sc["method"].isin(METHODS)].groupby(["lang", "method"]):
        ok = g[g["norm_score"] >= 0.8]["rate"]
        hr_rows.append({"lang": lang, "method": method,
                        "deepest_ok_rate": ok.min() if len(ok) else np.nan})
    hr = pd.DataFrame(hr_rows).pivot(index="lang", columns="method", values="deepest_ok_rate")
    hr.to_csv(FULL_DIR / f"headroom_{args.slug}.csv")

    for m in ["llmlingua2", "ll2_mbert"]:
        if (sc["method"] == m).any():
            print(f"\nNorm scores ({m}):")
            print(sc[sc["method"] == m].pivot(index="lang", columns="rate",
                                              values="norm_score").to_string())
    print("\nTransfer gaps vs EN (llmlingua2):")
    print(gaps[gaps["method"] == "llmlingua2"].to_string(index=False))
    if (gaps["method"] == "ll2_mbert").any():
        print("\nTransfer gaps vs EN (ll2_mbert):")
        print(gaps[gaps["method"] == "ll2_mbert"].to_string(index=False))
    print("\nHeadroom (giliausias rate su norm_score >= 0.8):")
    print(hr.to_string())


if __name__ == "__main__":
    main()
