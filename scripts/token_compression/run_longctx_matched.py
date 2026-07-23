"""Supplement: LLMLingua-2 at the SAME budget lemma_stop achieved per language.

Makes the LL2 vs lemma_stop comparison budget-fair: if LL2 at ~0.75 keep-rate
still loses to lemma_stop in non-EN languages, the deterministic baseline
dominates at that budget point.
"""

import asyncio
import os

import pandas as pd
from dotenv import load_dotenv

from config import LLMLINGUA2_MODEL, RESULTS_DIR, SEED
from data import load_belebele_aligned
from tokenizers_util import count_tokens
from run_pilot_eval import PROMPT_WITH_PASSAGE, parse_answer, ask, make_client
from run_longctx_eval import build_context

MODEL = "gpt-5.4-mini"
# lemma_stop achieved o200k keep-rates from longctx run (per language).
LEMMA_RATES = {"EN": 0.41, "ET": 0.78, "FI": 0.68, "LT": 0.84, "LV": 0.81, "PL": 0.74}
N_ITEMS = 60


async def main() -> None:
    load_dotenv(dotenv_path=os.path.join(os.path.dirname(__file__), "..", "..", ".env"))
    from llmlingua import PromptCompressor

    client = make_client(MODEL)
    compressor = PromptCompressor(model_name=LLMLINGUA2_MODEL, use_llmlingua2=True, device_map="mps")

    long_df = load_belebele_aligned()
    item_ids = sorted(long_df["item_id"].unique())[:N_ITEMS]
    items = long_df[long_df["item_id"].isin(item_ids)]

    tasks_meta, prompts = [], []
    for lang in sorted(items["lang"].unique()):
        sub = items[items["lang"] == lang].sort_values("item_id").reset_index(drop=True)
        for i, row in sub.iterrows():
            ctx = build_context(sub, i, seed=SEED + i)
            res = compressor.compress_prompt(ctx, rate=LEMMA_RATES[lang], force_tokens=["\n", "?"])
            compressed = res["compressed_prompt"]
            achieved = count_tokens(compressed, "o200k") / count_tokens(ctx, "o200k")
            prompts.append(PROMPT_WITH_PASSAGE.format(
                passage=compressed, question=row["question"], a=row["answers"][0],
                b=row["answers"][1], c=row["answers"][2], d=row["answers"][3]))
            tasks_meta.append({"item_id": row["item_id"], "lang": lang,
                               "condition": "llmlingua2_matched", "achieved_rate": achieved,
                               "correct_idx": int(row["correct_idx"])})
        print(f"{lang}: built")

    sem = asyncio.Semaphore(24)
    responses = await asyncio.gather(*[ask(client, MODEL, p, sem) for p in prompts])
    records = [{**m, "pred_idx": parse_answer(r), "correct": parse_answer(r) == m["correct_idx"]}
               for m, r in zip(tasks_meta, responses)]
    df = pd.DataFrame(records)
    df.to_json(RESULTS_DIR / "longctx_ll2matched_gpt-5-4-mini.jsonl",
               orient="records", lines=True, force_ascii=False)
    print("\nAccuracy % (LL2 @ lemma-matched budget):")
    print((df.groupby("lang")["correct"].mean() * 100).round(1).to_string())
    print("\nAchieved keep-rates:")
    print(df.groupby("lang")["achieved_rate"].mean().round(3).to_string())


if __name__ == "__main__":
    asyncio.run(main())
