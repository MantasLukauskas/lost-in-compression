"""E0b: LLMLingua-2 rate-adherence gate check (technical gate #2).

For each language and requested keep-rate, compresses aligned Belebele passages
and measures the ACHIEVED keep-rate in target-model tokenizers. The gate:
achieved rate must track the requested rate consistently in all 6 languages.

Output: results/token_compression/pilot/adherence.csv (+ per-sample jsonl)
"""

import json
import time

import pandas as pd

from config import KEEP_RATES, LLMLINGUA2_MODEL, RESULTS_DIR, SEED
from data import load_belebele_aligned, aligned_passages
from tokenizers_util import count_tokens

N_PASSAGES_PER_LANG = 30


def main() -> None:
    from llmlingua import PromptCompressor

    compressor = PromptCompressor(
        model_name=LLMLINGUA2_MODEL,
        use_llmlingua2=True,
        device_map="mps",
    )

    long_df = load_belebele_aligned()
    passages = aligned_passages(long_df)

    # Same passage_ids across all languages for a paired comparison.
    ids = sorted(passages["passage_id"].unique())[:N_PASSAGES_PER_LANG]
    sample = passages[passages["passage_id"].isin(ids)]

    records = []
    samples_path = RESULTS_DIR / "adherence_samples.jsonl"
    with open(samples_path, "w") as fh:
        for lang in sorted(sample["lang"].unique()):
            sub = sample[sample["lang"] == lang]
            for rate in KEEP_RATES:
                for _, row in sub.iterrows():
                    t0 = time.time()
                    res = compressor.compress_prompt(row["passage"], rate=rate, force_tokens=["\n", "?"])
                    dt = time.time() - t0
                    rec = {
                        "lang": lang,
                        "passage_id": row["passage_id"],
                        "requested_rate": rate,
                        "latency_s": round(dt, 3),
                    }
                    for tok in ["o200k", "qwen25"]:
                        orig = count_tokens(row["passage"], tok)
                        comp = count_tokens(res["compressed_prompt"], tok)
                        rec[f"achieved_{tok}"] = comp / orig if orig else None
                    records.append(rec)
                    fh.write(
                        json.dumps(
                            {**rec, "compressed": res["compressed_prompt"], "original": row["passage"]},
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
            print(f"{lang}: done")

    df = pd.DataFrame(records)
    summary = (
        df.groupby(["lang", "requested_rate"])
        .agg(
            achieved_o200k_mean=("achieved_o200k", "mean"),
            achieved_o200k_std=("achieved_o200k", "std"),
            achieved_qwen25_mean=("achieved_qwen25", "mean"),
            latency_mean_s=("latency_s", "mean"),
            n=("passage_id", "count"),
        )
        .round(3)
        .reset_index()
    )
    out_path = RESULTS_DIR / "adherence.csv"
    summary.to_csv(out_path, index=False)
    print(summary.to_string(index=False))
    print(f"\nSaved: {out_path} and {samples_path}")


if __name__ == "__main__":
    main()
