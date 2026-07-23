"""Precompute all compressions for the full study into a single cache.

Methods: llmlingua2 (per rate), ll2_mbert (per rate), tfidf (per rate),
lemma_stop (rate-free, only where simplemma supports the language).
Truncation/random controls are derived at eval time from the llmlingua2
achieved budget, so they are not cached here.

Incremental: existing (passage_id, lang, method, rate) rows are kept, only
missing combinations are computed. LLMLingua-1 was piloted and dropped:
~77 s/passage on MPS and no compression at all on LT (achieved rate 0.99).

Output: results/token_compression/full/compression_cache.parquet
Usage: python build_compression_cache.py --n-items 300
"""

import argparse
import time

import pandas as pd

from config import RESULTS_DIR
from compressors import TfidfCompressor, compress_ll2_mbert, compress_llmlingua2
from data import load_belebele_aligned, aligned_passages
from lemma_baseline import lemma_stop_compress, supports as lemma_supports
from tokenizers_util import count_tokens

FULL_DIR = RESULTS_DIR.parent / "full"
FULL_DIR.mkdir(parents=True, exist_ok=True)

RATES = [0.75, 0.5, 0.33]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-items", type=int, default=300)
    args = parser.parse_args()

    out = FULL_DIR / "compression_cache.parquet"
    existing = pd.read_parquet(out) if out.exists() else pd.DataFrame(
        columns=["passage_id", "lang", "method", "rate", "compressed",
                 "orig_o200k", "achieved_o200k"])
    have = set(zip(existing["passage_id"], existing["lang"], existing["method"],
                   [None if pd.isna(r) else r for r in existing["rate"]]))
    print(f"Cache turi {len(existing)} eiluciu")

    long_df = load_belebele_aligned()
    item_ids = sorted(long_df["item_id"].unique())[: args.n_items]
    items = long_df[long_df["item_id"].isin(item_ids)]
    passages = aligned_passages(items)
    all_passages = aligned_passages(long_df)  # full pool for IDF estimation

    tfidf = TfidfCompressor(
        {lang: all_passages[all_passages["lang"] == lang]["passage"].tolist()
         for lang in sorted(all_passages["lang"].unique())}
    )

    rows = []
    t_start = time.time()
    for lang in sorted(passages["lang"].unique()):
        sub = passages[passages["lang"] == lang]
        n_new = 0
        for _, row in sub.iterrows():
            text, pid = row["passage"], row["passage_id"]
            orig = count_tokens(text, "o200k")

            def add(method, rate, fn):
                nonlocal n_new
                if (pid, lang, method, rate) in have:
                    return
                compressed = fn()
                rows.append({
                    "passage_id": pid, "lang": lang, "method": method, "rate": rate,
                    "compressed": compressed, "orig_o200k": orig,
                    "achieved_o200k": count_tokens(compressed, "o200k") / orig,
                })
                n_new += 1

            for rate in RATES:
                add("llmlingua2", rate, lambda r=rate: compress_llmlingua2(text, lang, r))
                add("ll2_mbert", rate, lambda r=rate: compress_ll2_mbert(text, lang, r))
                add("tfidf", rate, lambda r=rate: tfidf(text, lang, r))
            if lemma_supports(lang):
                add("lemma_stop", None, lambda: lemma_stop_compress(text, lang))
        print(f"{lang}: +{n_new} nauju, elapsed {time.time() - t_start:.0f}s")

    df = pd.concat([existing, pd.DataFrame(rows)], ignore_index=True)
    df.to_parquet(out)
    print(f"\n{len(df)} kompresiju ({len(rows)} nauju) -> {out}")
    print(df.groupby(["method", "rate"], dropna=False)["achieved_o200k"].mean().round(3).to_string())


if __name__ == "__main__":
    main()
