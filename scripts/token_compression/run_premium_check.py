"""E0a: token premium sanity check on aligned Belebele passages.

Computes corpus-total and geometric-mean token premiums vs EN per language
and tokenizer (token premium arm). Output: results/token_compression/pilot/premium.csv
"""

import numpy as np
import pandas as pd

from config import RESULTS_DIR
from data import load_belebele_aligned, aligned_passages
from tokenizers_util import count_tokens


def main() -> None:
    long_df = load_belebele_aligned()
    passages = aligned_passages(long_df)
    print(f"Aligned passages: {passages['passage_id'].nunique()} x {passages['lang'].nunique()} langs")

    for tok in ["o200k", "qwen25", "xlmr"]:
        passages[f"tokens_{tok}"] = passages["passage"].map(lambda t: count_tokens(t, tok))

    rows = []
    en = passages[passages["lang"] == "EN"].set_index("passage_id")
    for lang in sorted(passages["lang"].unique()):
        sub = passages[passages["lang"] == lang].set_index("passage_id")
        common = sub.index.intersection(en.index)
        for tok in ["o200k", "qwen25", "xlmr"]:
            ratios = sub.loc[common, f"tokens_{tok}"] / en.loc[common, f"tokens_{tok}"]
            rows.append(
                {
                    "lang": lang,
                    "tokenizer": tok,
                    "premium_corpus": sub.loc[common, f"tokens_{tok}"].sum()
                    / en.loc[common, f"tokens_{tok}"].sum(),
                    "premium_geo": float(np.exp(np.log(ratios).mean())),
                    "premium_p90": float(ratios.quantile(0.9)),
                    "n_passages": len(common),
                }
            )

    out = pd.DataFrame(rows)
    out_path = RESULTS_DIR / "premium.csv"
    out.to_csv(out_path, index=False)
    print(out.pivot(index="lang", columns="tokenizer", values="premium_corpus").round(3))
    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main()
