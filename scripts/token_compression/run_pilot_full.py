"""Full pilot Belebele arm: 60 aligned items x 6 languages x conditions x 3 rates.

Controls (full, no_context, shuffled) run once per item; method conditions
(llmlingua2, truncation, random) run at each requested keep-rate with budgets
matched to LLMLingua-2's achieved o200k budget per item.

Output: results/token_compression/pilot/pilot_belebele.jsonl + summary CSVs.
"""

import argparse
import asyncio
import os
import re

import pandas as pd
from dotenv import load_dotenv

from config import KEEP_RATES, LLMLINGUA2_MODEL, RESULTS_DIR, SEED
from conditions import random_prune_to_budget, truncate_to_budget
from data import load_belebele_aligned
from tokenizers_util import count_tokens
from run_pilot_eval import PROMPT_WITH_PASSAGE, PROMPT_NO_PASSAGE, parse_answer, ask, make_client


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-items", type=int, default=60)
    parser.add_argument("--model", default="gpt-5.4-mini")
    parser.add_argument("--concurrency", type=int, default=16)
    args = parser.parse_args()

    load_dotenv(dotenv_path=os.path.join(os.path.dirname(__file__), "..", "..", ".env"))
    from llmlingua import PromptCompressor

    client = make_client(args.model)
    compressor = PromptCompressor(model_name=LLMLINGUA2_MODEL, use_llmlingua2=True, device_map="mps")

    long_df = load_belebele_aligned()
    item_ids = sorted(long_df["item_id"].unique())[: args.n_items]
    items = long_df[long_df["item_id"].isin(item_ids)]

    tasks_meta, prompts = [], []

    def add(row, cond, rate, passage):
        if passage is None:
            prompt = PROMPT_NO_PASSAGE.format(
                question=row["question"], a=row["answers"][0], b=row["answers"][1],
                c=row["answers"][2], d=row["answers"][3])
        else:
            prompt = PROMPT_WITH_PASSAGE.format(
                passage=passage, question=row["question"], a=row["answers"][0],
                b=row["answers"][1], c=row["answers"][2], d=row["answers"][3])
        tasks_meta.append({"item_id": row["item_id"], "lang": row["lang"], "condition": cond,
                           "rate": rate, "correct_idx": int(row["correct_idx"])})
        prompts.append(prompt)

    for lang in sorted(items["lang"].unique()):
        sub = items[items["lang"] == lang].sort_values("item_id").reset_index(drop=True)
        passages = sub["passage"].tolist()
        for i, row in sub.iterrows():
            add(row, "full", None, row["passage"])
            add(row, "no_context", None, None)
            add(row, "shuffled", None, passages[(i + 7) % len(passages)])
            for rate in KEEP_RATES:
                res = compressor.compress_prompt(row["passage"], rate=rate, force_tokens=["\n", "?"])
                compressed = res["compressed_prompt"]
                budget = count_tokens(compressed, "o200k")
                add(row, "llmlingua2", rate, compressed)
                add(row, "truncation", rate, truncate_to_budget(row["passage"], budget))
                add(row, "random", rate, random_prune_to_budget(row["passage"], budget, SEED + i))
        print(f"{lang}: built ({len(prompts)} total)")

    print(f"Total calls: {len(prompts)} (model={args.model})")
    sem = asyncio.Semaphore(args.concurrency)
    responses = await asyncio.gather(*[ask(client, args.model, p, sem) for p in prompts])

    records = []
    for meta, resp in zip(tasks_meta, responses):
        pred = parse_answer(resp)
        records.append({**meta, "pred_idx": pred, "correct": pred == meta["correct_idx"]})
    df = pd.DataFrame(records)
    slug = args.model.replace("/", "_").replace(".", "-")
    df.to_json(RESULTS_DIR / f"pilot_belebele_{slug}.jsonl", orient="records", lines=True,
               force_ascii=False)

    # Accuracy tables.
    ctrl = df[df["rate"].isna()].pivot_table(index="lang", columns="condition",
                                             values="correct", aggfunc="mean") * 100
    meth = df[df["rate"].notna()].pivot_table(index="lang", columns=["condition", "rate"],
                                              values="correct", aggfunc="mean") * 100
    ctrl.round(1).to_csv(RESULTS_DIR / f"pilot_controls_{slug}.csv")
    meth.round(1).to_csv(RESULTS_DIR / f"pilot_methods_{slug}.csv")

    # Transfer gap tau vs EN for llmlingua2 (paired on items).
    full_acc = df[df["condition"] == "full"].groupby("lang")["correct"].mean()
    print("\nControls (%):\n", ctrl.round(1).to_string())
    print("\nMethods (%):\n", meth.round(1).to_string())
    print("\nTransfer gap tau (llmlingua2, pp vs EN, negative = worse than EN):")
    for rate in KEEP_RATES:
        ll = df[(df["condition"] == "llmlingua2") & (df["rate"] == rate)].groupby("lang")["correct"].mean()
        delta = (ll - full_acc) * 100
        tau = delta - delta["EN"]
        print(f"  rate={rate}: " + "  ".join(f"{l}={tau[l]:+.1f}" for l in tau.index if l != "EN"))
    print(f"\nParse failures: {df['pred_idx'].isna().sum()}/{len(df)}")


if __name__ == "__main__":
    asyncio.run(main())
