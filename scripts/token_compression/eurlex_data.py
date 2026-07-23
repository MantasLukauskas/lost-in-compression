"""MultiEURLEX loading via HF parquet conversion (script-dataset workaround).

Test split (2016+ documents) is parallel across all 23 languages; celex_id
aligns translations. Label ints 0-20 follow the ClassLabel order in the
dataset script's level_1 list.
"""

import pandas as pd

from config import RESULTS_DIR, SEED
from tokenizers_util import count_tokens

EURLEX_LANGS = {"en": "EN", "lt": "LT", "lv": "LV", "et": "ET", "pl": "PL", "fi": "FI"}

# Index = label int in parquet; order matches the script's level_1 ClassLabel list.
CLASSES = [
    "social questions", "industry", "finance", "trade", "business and competition",
    "international relations", "agriculture, forestry and fisheries",
    "production, technology and research", "transport",
    "employment and working conditions", "politics", "law",
    "education and communications", "international organisations", "energy",
    "European Union", "science", "agri-foodstuffs", "geography", "economics",
    "environment",
]

PARQUET = "hf://datasets/coastalcph/multi_eurlex@refs%2Fconvert%2Fparquet/{cfg}/test/0000.parquet"

CACHE = RESULTS_DIR / "eurlex_cache.parquet"


def load_eurlex_aligned(n_docs: int = 24, min_tokens: int = 800, max_tokens: int = 2500) -> pd.DataFrame:
    """Long df: one row per (celex_id, lang) for n_docs sampled parallel docs.

    Sampling is seeded and restricted to docs whose EN version falls in the
    [min_tokens, max_tokens] o200k window (long enough to matter, short enough
    for a laptop-scale pilot).
    """
    if CACHE.exists():
        return pd.read_parquet(CACHE)

    en = pd.read_parquet(PARQUET.format(cfg="en"))
    en["n_tok"] = en["text"].map(lambda t: count_tokens(t, "o200k"))
    pool = en[(en["n_tok"] >= min_tokens) & (en["n_tok"] <= max_tokens)]
    chosen = pool.sample(n=n_docs, random_state=SEED)[["celex_id", "labels"]]
    ids = set(chosen["celex_id"])

    frames = []
    for cfg, short in EURLEX_LANGS.items():
        df = pd.read_parquet(PARQUET.format(cfg=cfg))
        df = df[df["celex_id"].isin(ids)][["celex_id", "text", "labels"]].copy()
        df["lang"] = short
        frames.append(df)
    out = pd.concat(frames, ignore_index=True)

    counts = out.groupby("celex_id")["lang"].nunique()
    complete = counts[counts == len(EURLEX_LANGS)].index
    out = out[out["celex_id"].isin(complete)].reset_index(drop=True)
    out["labels"] = out["labels"].map(list)
    out.to_parquet(CACHE)
    return out
