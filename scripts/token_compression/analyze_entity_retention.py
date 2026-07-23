"""$0 analysis: number/entity retention in LLMLingua-2 compressions.

Uses existing adherence_samples.jsonl. Proxies:
  numbers  – tokens containing digits (dates, quantities)
  capwords – capitalized words excluding sentence-initial position (NE proxy)

Retention = fraction of original proxy tokens still present in the compressed text.
Output: results/token_compression/pilot/entity_retention.csv
"""

import json
import re

import pandas as pd

from config import RESULTS_DIR

NUM_RE = re.compile(r"\S*\d\S*")


def cap_words(text: str) -> list[str]:
    out = []
    for sent in re.split(r"(?<=[.!?])\s+", text):
        words = sent.split()
        out.extend(w.strip(".,;:!?()\"'") for w in words[1:] if w[:1].isupper())
    return [w for w in out if len(w) > 1]


def retention(orig_items: list[str], compressed: str) -> float | None:
    if not orig_items:
        return None
    return sum(1 for it in orig_items if it in compressed) / len(orig_items)


def main() -> None:
    rows = []
    with open(RESULTS_DIR / "adherence_samples.jsonl") as fh:
        for line in fh:
            r = json.loads(line)
            orig, comp = r["original"], r["compressed"]
            rows.append(
                {
                    "lang": r["lang"],
                    "rate": r["requested_rate"],
                    "num_ret": retention(NUM_RE.findall(orig), comp),
                    "cap_ret": retention(cap_words(orig), comp),
                }
            )
    df = pd.DataFrame(rows)
    summary = (
        df.groupby(["lang", "rate"])
        .agg(num_retention=("num_ret", "mean"), capword_retention=("cap_ret", "mean"),
             n_with_numbers=("num_ret", "count"))
        .round(3)
        .reset_index()
    )
    summary.to_csv(RESULTS_DIR / "entity_retention.csv", index=False)
    print(summary.pivot(index="lang", columns="rate",
                        values=["num_retention", "capword_retention"]).round(2).to_string())


if __name__ == "__main__":
    main()
