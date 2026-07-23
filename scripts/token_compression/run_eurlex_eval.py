"""MultiEURLEX long-document pilot arm: level-1 EUROVOC classification.

Real long documents (800-2500 o200k tokens in EN), parallel across languages
via celex_id. Task: multi-label classification into 21 level-1 categories;
metric: micro-F1. Instructions and category names held in English across all
document languages (same design as Belebele arm).

Conditions: full, no_context (label-prior control), llmlingua2@rate,
truncation@matched, random@matched.

Usage: python run_eurlex_eval.py --n-docs 24 --rate 0.33 --model gpt-5.4-mini
"""

import argparse
import asyncio
import json
import os
import re

import pandas as pd

from dotenv import load_dotenv

from config import LLMLINGUA2_MODEL, RESULTS_DIR, SEED
from conditions import random_prune_to_budget, truncate_to_budget
from eurlex_data import CLASSES, load_eurlex_aligned
from tokenizers_util import count_tokens
from run_pilot_eval import ask, make_client

CATEGORY_BLOCK = "\n".join(f"{i + 1}. {name}" for i, name in enumerate(CLASSES))

PROMPT_WITH_DOC = """You are classifying an EU legal document into EUROVOC top-level categories.

Document:
{doc}

Categories:
{cats}

List the numbers of ALL categories that apply to this document.
Respond with only comma-separated numbers (e.g. "3, 7, 15")."""

PROMPT_NO_DOC = """You are classifying an EU legal document into EUROVOC top-level categories,
but the document text is unavailable. Guess the most likely categories.

Categories:
{cats}

Respond with only comma-separated numbers (e.g. "3, 7, 15")."""


def parse_labels(text: str) -> set[int]:
    nums = re.findall(r"\b([1-9]|1[0-9]|2[01])\b", text or "")
    return {int(n) - 1 for n in nums}


def micro_f1(rows: list[dict]) -> float:
    tp = sum(len(set(r["gold"]) & r["pred"]) for r in rows)
    fp = sum(len(r["pred"] - set(r["gold"])) for r in rows)
    fn = sum(len(set(r["gold"]) - r["pred"]) for r in rows)
    return 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-docs", type=int, default=24)
    parser.add_argument("--rate", type=float, default=0.33)
    parser.add_argument("--model", default="gpt-5.4-mini")
    parser.add_argument("--concurrency", type=int, default=16)
    args = parser.parse_args()

    load_dotenv(dotenv_path=os.path.join(os.path.dirname(__file__), "..", "..", ".env"))
    from llmlingua import PromptCompressor

    client = make_client(args.model)
    compressor = PromptCompressor(model_name=LLMLINGUA2_MODEL, use_llmlingua2=True, device_map="mps")

    docs = load_eurlex_aligned(n_docs=args.n_docs)
    print(f"Docs: {docs['celex_id'].nunique()} x {docs['lang'].nunique()} langs")

    tasks_meta, prompts = [], []
    comp_cache_path = RESULTS_DIR / "eurlex_compressions.jsonl"
    with open(comp_cache_path, "w") as fh:
        for lang in sorted(docs["lang"].unique()):
            sub = docs[docs["lang"] == lang].sort_values("celex_id").reset_index(drop=True)
            for i, row in sub.iterrows():
                text = row["text"]
                orig_tokens = count_tokens(text, "o200k")
                res = compressor.compress_prompt(text, rate=args.rate, force_tokens=["\n", "?"])
                compressed = res["compressed_prompt"]
                budget = count_tokens(compressed, "o200k")
                fh.write(json.dumps(
                    {"celex_id": row["celex_id"], "lang": lang, "original": text,
                     "compressed": compressed, "achieved": budget / orig_tokens},
                    ensure_ascii=False) + "\n")

                conds = {
                    "full": text,
                    "no_context": None,
                    "llmlingua2": compressed,
                    "truncation": truncate_to_budget(text, budget),
                    "random": random_prune_to_budget(text, budget, SEED + i),
                }
                for cond, doc in conds.items():
                    prompt = (PROMPT_NO_DOC.format(cats=CATEGORY_BLOCK) if doc is None
                              else PROMPT_WITH_DOC.format(doc=doc, cats=CATEGORY_BLOCK))
                    tasks_meta.append({
                        "celex_id": row["celex_id"], "lang": lang, "condition": cond,
                        "gold": list(map(int, row["labels"])),
                        "achieved_rate": budget / orig_tokens if doc is not None and cond != "full" else None,
                        "orig_tokens": orig_tokens,
                    })
                    prompts.append(prompt)
            print(f"{lang}: built ({len(prompts)} total)")

    print(f"Total calls: {len(prompts)} (model={args.model})")
    sem = asyncio.Semaphore(args.concurrency)
    responses = await asyncio.gather(*[ask(client, args.model, p, sem) for p in prompts])

    records = []
    for meta, resp in zip(tasks_meta, responses):
        records.append({**meta, "pred": parse_labels(resp), "raw": (resp or "")[:120]})

    df = pd.DataFrame(records)
    slug = args.model.replace("/", "_").replace(".", "-")
    dump = df.copy()
    dump["pred"] = dump["pred"].map(sorted)
    dump.to_json(RESULTS_DIR / f"eurlex_{slug}.jsonl", orient="records", lines=True, force_ascii=False)

    rows = []
    for (lang, cond), grp in df.groupby(["lang", "condition"]):
        rows.append({"lang": lang, "condition": cond,
                     "micro_f1": round(micro_f1(grp.to_dict("records")), 3),
                     "n": len(grp)})
    summary = pd.DataFrame(rows).pivot(index="lang", columns="condition", values="micro_f1")
    order = [c for c in ["full", "llmlingua2", "truncation", "random", "no_context"] if c in summary]
    summary = summary[order]
    summary.to_csv(RESULTS_DIR / f"eurlex_summary_{slug}.csv")
    print("\nMicro-F1 (level-1 EUROVOC):")
    print(summary.to_string())
    empty = (df["pred"].map(len) == 0).sum()
    print(f"\nEmpty predictions: {empty}/{len(df)}")


if __name__ == "__main__":
    asyncio.run(main())
