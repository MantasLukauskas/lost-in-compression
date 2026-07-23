"""Long-context pilot arm: target passage embedded among 7 distractors.

Context = 8 same-language Belebele passages (~2-3k o200k tokens), order seeded
per item; the question targets exactly one passage. Question-agnostic
compression must keep the relevant material among distractors — a harder and
more realistic setting than single-passage compression.

Conditions: full, no_context, llmlingua2@rate, truncation@matched,
random@matched, lemma_stop (achieved rate measured, not controlled).

Usage: python run_longctx_eval.py --n-items 60 --rate 0.33 --model gpt-5.4-mini
"""

import argparse
import asyncio
import os
import random as _random

import pandas as pd
from dotenv import load_dotenv

from config import LLMLINGUA2_MODEL, RESULTS_DIR, SEED
from conditions import random_prune_to_budget, truncate_to_budget
from data import load_belebele_aligned
from lemma_baseline import lemma_stop_compress
from tokenizers_util import count_tokens
from run_pilot_eval import PROMPT_WITH_PASSAGE, PROMPT_NO_PASSAGE, parse_answer, ask, make_client

N_DISTRACTORS = 7


def build_context(sub: pd.DataFrame, i: int, seed: int) -> str:
    """Target passage + 7 distractors, deterministically shuffled."""
    rng = _random.Random(seed)
    passages = sub["passage"].tolist()
    n = len(passages)
    distractor_idx = [(i + k * 11 + 3) % n for k in range(1, N_DISTRACTORS + 1)]
    distractor_idx = [j for j in dict.fromkeys(distractor_idx) if j != i][:N_DISTRACTORS]
    ctx = [passages[i]] + [passages[j] for j in distractor_idx]
    rng.shuffle(ctx)
    return "\n\n".join(ctx)


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-items", type=int, default=60)
    parser.add_argument("--rate", type=float, default=0.33)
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

    def add(row, cond, passage, achieved_rate=None):
        if passage is None:
            prompt = PROMPT_NO_PASSAGE.format(
                question=row["question"], a=row["answers"][0], b=row["answers"][1],
                c=row["answers"][2], d=row["answers"][3])
        else:
            prompt = PROMPT_WITH_PASSAGE.format(
                passage=passage, question=row["question"], a=row["answers"][0],
                b=row["answers"][1], c=row["answers"][2], d=row["answers"][3])
        tasks_meta.append({"item_id": row["item_id"], "lang": row["lang"], "condition": cond,
                           "achieved_rate": achieved_rate, "correct_idx": int(row["correct_idx"])})
        prompts.append(prompt)

    for lang in sorted(items["lang"].unique()):
        sub = items[items["lang"] == lang].sort_values("item_id").reset_index(drop=True)
        for i, row in sub.iterrows():
            ctx = build_context(sub, i, seed=SEED + i)
            orig_tokens = count_tokens(ctx, "o200k")

            res = compressor.compress_prompt(ctx, rate=args.rate, force_tokens=["\n", "?"])
            compressed = res["compressed_prompt"]
            budget = count_tokens(compressed, "o200k")

            lemma = lemma_stop_compress(ctx, lang)

            add(row, "full", ctx)
            add(row, "no_context", None)
            add(row, "llmlingua2", compressed, budget / orig_tokens)
            add(row, "truncation", truncate_to_budget(ctx, budget), budget / orig_tokens)
            add(row, "random", random_prune_to_budget(ctx, budget, SEED + i), budget / orig_tokens)
            add(row, "lemma_stop", lemma, count_tokens(lemma, "o200k") / orig_tokens)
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
    df.to_json(RESULTS_DIR / f"longctx_{slug}.jsonl", orient="records", lines=True, force_ascii=False)

    acc = df.pivot_table(index="lang", columns="condition", values="correct", aggfunc="mean") * 100
    order = [c for c in ["full", "llmlingua2", "lemma_stop", "truncation", "random", "no_context"]
             if c in acc]
    rates = df[df["achieved_rate"].notna()].groupby(["lang", "condition"])["achieved_rate"].mean()
    acc[order].round(1).to_csv(RESULTS_DIR / f"longctx_summary_{slug}.csv")
    print("\nAccuracy % (long context, 8 passages):")
    print(acc[order].round(1).to_string())
    print("\nAchieved keep-rates (o200k):")
    print(rates.unstack(1).round(3).to_string())
    print(f"\nParse failures: {df['pred_idx'].isna().sum()}/{len(df)}")


if __name__ == "__main__":
    asyncio.run(main())
