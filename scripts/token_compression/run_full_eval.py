"""Full-study Belebele eval from the precomputed compression cache.

Conditions per item:
  full, no_context, lemma_stop, and per rate in {0.75, 0.5, 0.33}:
  llmlingua2, tfidf, truncation@ll2-budget, random@ll2-budget.

Per model: n_items x 6 langs x (3 + 3x4) = n_items x 90 calls.
Failed calls are retried once; remaining failures recorded with pred None.

Usage: python run_full_eval.py --model gpt-5.4-mini [--n-items 300]
"""

import argparse
import asyncio
import os

import pandas as pd
from dotenv import load_dotenv

from config import RESULTS_DIR, SEED
from conditions import random_prune_to_budget, truncate_to_budget
from data import load_belebele_aligned
from tokenizers_util import count_tokens
from run_pilot_eval import PROMPT_WITH_PASSAGE, PROMPT_NO_PASSAGE, parse_answer, ask, make_client

FULL_DIR = RESULTS_DIR.parent / "full"
RATES = [0.75, 0.5, 0.33]


_progress = {"done": 0, "total": 0}


async def ask_retry(client, model, prompt, sem, timeout=240):
    # Hold the concurrency slot here; the inner no-op semaphore lets the
    # per-call timeout cover only the API call, not the queue wait (a hung
    # streaming response otherwise stalls the whole gather forever).
    async with sem:
        inner = asyncio.Semaphore(1)
        result = None
        for attempt in range(3):
            try:
                result = await asyncio.wait_for(ask(client, model, prompt, inner), timeout)
                break
            except Exception as e:
                if attempt == 2:
                    result = f"__ERROR__ {type(e).__name__}: {e}"
                else:
                    await asyncio.sleep(5)
        _progress["done"] += 1
        if _progress["done"] % 500 == 0:
            print(f"  progress: {_progress['done']}/{_progress['total']}", flush=True)
        return result


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="gpt-5.4-mini")
    parser.add_argument("--n-items", type=int, default=300)
    parser.add_argument("--concurrency", type=int, default=24)
    parser.add_argument("--langs", default=None, help="comma list, e.g. UK,ZH,AR,HI")
    parser.add_argument("--conditions", default=None,
                        help="comma list; supported: full,no_context,lemma_stop,"
                             "llmlingua2,ll2_mbert,tfidf,truncation,random")
    parser.add_argument("--rates", default=None, help="comma list, e.g. 0.5,0.33")
    parser.add_argument("--out-suffix", default="")
    args = parser.parse_args()

    want_langs = set(args.langs.split(",")) if args.langs else None
    want_conds = set(args.conditions.split(",")) if args.conditions else None
    rates = [float(r) for r in args.rates.split(",")] if args.rates else RATES

    def wanted(cond):
        return want_conds is None or cond in want_conds

    load_dotenv(dotenv_path=os.path.join(os.path.dirname(__file__), "..", "..", ".env"))
    client = make_client(args.model)

    cache = pd.read_parquet(FULL_DIR / "compression_cache.parquet")
    comp = {(r.passage_id, r.lang, r.method, None if pd.isna(r.rate) else r.rate):
            (r.compressed, r.achieved_o200k) for r in cache.itertuples()}

    long_df = load_belebele_aligned()
    item_ids = sorted(long_df["item_id"].unique())[: args.n_items]
    items = long_df[long_df["item_id"].isin(item_ids)].copy()
    items["passage_id"] = items["item_id"].str.split("#").str[0]
    # Cache may hold fewer passages than requested items reference.
    items = items[items["passage_id"].isin(cache["passage_id"].unique())]
    if want_langs:
        items = items[items["lang"].isin(want_langs)]
    print(f"Items: {items['item_id'].nunique()} x {items['lang'].nunique()} langs")

    tasks_meta, prompts = [], []

    def add(row, cond, rate, passage, achieved=None):
        if passage is None:
            prompt = PROMPT_NO_PASSAGE.format(
                question=row["question"], a=row["answers"][0], b=row["answers"][1],
                c=row["answers"][2], d=row["answers"][3])
        else:
            prompt = PROMPT_WITH_PASSAGE.format(
                passage=passage, question=row["question"], a=row["answers"][0],
                b=row["answers"][1], c=row["answers"][2], d=row["answers"][3])
        tasks_meta.append({"item_id": row["item_id"], "lang": row["lang"], "condition": cond,
                           "rate": rate, "achieved_rate": achieved,
                           "correct_idx": int(row["correct_idx"])})
        prompts.append(prompt)

    for i, (_, row) in enumerate(items.iterrows()):
        pid, lang, text = row["passage_id"], row["lang"], row["passage"]
        if wanted("full"):
            add(row, "full", None, text)
        if wanted("no_context"):
            add(row, "no_context", None, None)
        if wanted("lemma_stop") and (pid, lang, "lemma_stop", None) in comp:
            ls_text, ls_ach = comp[(pid, lang, "lemma_stop", None)]
            add(row, "lemma_stop", None, ls_text, ls_ach)
        for rate in rates:
            ll2_text, ll2_ach = comp[(pid, lang, "llmlingua2", rate)]
            budget = max(1, round(ll2_ach * count_tokens(text, "o200k")))
            if wanted("llmlingua2"):
                add(row, "llmlingua2", rate, ll2_text, ll2_ach)
            if wanted("ll2_mbert") and (pid, lang, "ll2_mbert", rate) in comp:
                mb_text, mb_ach = comp[(pid, lang, "ll2_mbert", rate)]
                add(row, "ll2_mbert", rate, mb_text, mb_ach)
            if wanted("tfidf"):
                tf_text, tf_ach = comp[(pid, lang, "tfidf", rate)]
                add(row, "tfidf", rate, tf_text, tf_ach)
            if wanted("truncation"):
                add(row, "truncation", rate, truncate_to_budget(text, budget), ll2_ach)
            if wanted("random"):
                add(row, "random", rate, random_prune_to_budget(text, budget, SEED + i), ll2_ach)

    print(f"Total calls: {len(prompts)} (model={args.model})", flush=True)
    _progress["total"] = len(prompts)
    sem = asyncio.Semaphore(args.concurrency)
    responses = await asyncio.gather(*[ask_retry(client, args.model, p, sem) for p in prompts])

    records = []
    for meta, resp in zip(tasks_meta, responses):
        pred = parse_answer(resp) if not (resp or "").startswith("__ERROR__") else None
        records.append({**meta, "pred_idx": pred, "correct": pred == meta["correct_idx"],
                        "api_error": (resp or "").startswith("__ERROR__")})
    df = pd.DataFrame(records)
    slug = args.model.replace("/", "_").replace(".", "-") + args.out_suffix
    df.to_json(FULL_DIR / f"full_belebele_{slug}.jsonl", orient="records", lines=True, force_ascii=False)

    print(f"API errors: {df['api_error'].sum()}, parse failures: {df['pred_idx'].isna().sum()}/{len(df)}")
    acc = (df.pivot_table(index="lang", columns=["condition", "rate"], values="correct",
                          aggfunc="mean", dropna=False) * 100).round(1)
    print(acc.to_string())


if __name__ == "__main__":
    asyncio.run(main())
