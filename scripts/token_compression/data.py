"""Belebele loading with cross-lingual alignment.

Belebele rows are parallel across languages; (link, question_number) identifies
the same semantic item in every language config.
"""

import pandas as pd
from datasets import load_dataset

from config import BELEBELE_DATASET, LANGS


def load_belebele_aligned() -> pd.DataFrame:
    """Return a long dataframe with one row per (item, language).

    Columns: item_id, lang, passage, question, answers (list[str]),
    correct_idx (0-based). Only items present in all configured languages
    are kept.
    """
    frames = []
    for hf_code, short in LANGS.items():
        ds = load_dataset(BELEBELE_DATASET, hf_code, split="test")
        df = ds.to_pandas()
        df["item_id"] = df["link"].astype(str) + "#" + df["question_number"].astype(str)
        df["lang"] = short
        df["answers"] = df.apply(
            lambda r: [r["mc_answer1"], r["mc_answer2"], r["mc_answer3"], r["mc_answer4"]], axis=1
        )
        df["correct_idx"] = df["correct_answer_num"].astype(int) - 1
        frames.append(df[["item_id", "lang", "flores_passage", "question", "answers", "correct_idx"]])

    long_df = pd.concat(frames, ignore_index=True).rename(columns={"flores_passage": "passage"})
    counts = long_df.groupby("item_id")["lang"].nunique()
    complete = counts[counts == len(LANGS)].index
    return long_df[long_df["item_id"].isin(complete)].reset_index(drop=True)


def aligned_passages(long_df: pd.DataFrame) -> pd.DataFrame:
    """Unique parallel passages: one row per (passage_id, lang)."""
    df = long_df.copy()
    df["passage_id"] = df["item_id"].str.split("#").str[0]
    return df.drop_duplicates(["passage_id", "lang"])[["passage_id", "lang", "passage"]].reset_index(
        drop=True
    )
