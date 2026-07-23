"""Pilot smoke eval: MCQ accuracy per condition x language on aligned Belebele items.

Usage: python run_pilot_eval.py [--n-items 20] [--rate 0.33] [--model gpt-5.4-mini]

Instruction language is held constant (English) across all item languages to
avoid an instruction-language confound; passage/question/options stay in the
item language. Answers parsed as a single letter A-D.
"""

import argparse
import asyncio
import json
import os
import re

import pandas as pd
from dotenv import load_dotenv

from config import LLMLINGUA2_MODEL, RESULTS_DIR, SEED
from conditions import build_conditions
from data import load_belebele_aligned

PROMPT_WITH_PASSAGE = """Read the passage and answer the question.

Passage:
{passage}

Question: {question}

A. {a}
B. {b}
C. {c}
D. {d}

Answer with only one letter: A, B, C, or D."""

PROMPT_NO_PASSAGE = """Answer the question.

Question: {question}

A. {a}
B. {b}
C. {c}
D. {d}

Answer with only one letter: A, B, C, or D."""


def parse_answer(text: str) -> int | None:
    """Extract the chosen letter.

    Handles: bare letters; letters adjacent to non-Latin scripts (\\b fails
    after CJK/Arabic/Devanagari, e.g. '答案是B'); and verbose CoT models where
    the final answer comes last ('... the answer is C'). Strategy: prefer an
    explicit 'answer ... X' pattern, else take the LAST standalone letter.
    """
    t = (text or "").strip().upper()
    m = re.search(r"ANSWER[^A-Z]{0,12}([ABCD])(?![A-Z])", t)
    if m:
        return "ABCD".index(m.group(1))
    hits = re.findall(r"(?<![A-Z])([ABCD])(?![A-Z])", t)
    return "ABCD".index(hits[-1]) if hits else None


# Nexos gateway routing: alias -> catalog display name or deployment UUID
# (values from configs/psychometry/models.yaml and the /v1/models listing).
NEXOS_MODELS = {
    "nexos-llama-4-maverick": "a9e65d7b-4221-4ae8-84dd-fdfb612a6817",
    "nexos-qwen3-5-397b": "Qwen3.5 397B A17B",
    "nexos-glm-5-1": "GLM 5.1",
    "nexos-deepseek-v4-flash": "DeepSeek V4 Flash",
    "nexos-kimi-k2-6": "Kimi K2.6",
    "nexos-mistral-medium-3-5": "Mistral Medium 3.5",
    "nexos-minimax-m3": "MiniMax M3",
    "nexos-nova-2-lite": "Nova 2 Lite",
    "nexos-qwen3-7-plus": "Qwen 3.7 Plus",
}


def resolve_model(model: str) -> str:
    return NEXOS_MODELS.get(model, model)


async def ask(client, model: str, prompt: str, sem: asyncio.Semaphore) -> str:
    async with sem:
        if model.startswith("claude"):
            resp = await client.messages.create(
                model=model, max_tokens=8, temperature=0,
                messages=[{"role": "user", "content": prompt}],
            )
            return resp.content[0].text if resp.content else ""
        kwargs = dict(model=resolve_model(model),
                      messages=[{"role": "user", "content": prompt}])
        try:
            resp = await client.chat.completions.create(**kwargs, temperature=0)
        except Exception as e:
            if "temperature" in str(e).lower():
                resp = await client.chat.completions.create(**kwargs)
            else:
                raise
        return resp.choices[0].message.content or ""


def make_client(model: str):
    if model.startswith("claude"):
        from anthropic import AsyncAnthropic

        return AsyncAnthropic()
    from openai import AsyncOpenAI

    if model.startswith("gemini"):
        return AsyncOpenAI(
            api_key=os.environ["GOOGLE_API_KEY"],
            base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
        )
    if model.startswith("nexos-"):
        return AsyncOpenAI(
            api_key=os.environ["NEXOS_API_KEY"],
            base_url=os.environ.get("NEXOS_BASE_URL", "https://api.nexos.ai/v1"),
        )
    return AsyncOpenAI()


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-items", type=int, default=20)
    parser.add_argument("--rate", type=float, default=0.33)
    parser.add_argument("--model", default="gpt-5.4-mini")
    args = parser.parse_args()

    load_dotenv(dotenv_path=os.path.join(os.path.dirname(__file__), "..", "..", ".env"))
    from openai import AsyncOpenAI
    from llmlingua import PromptCompressor

    client = AsyncOpenAI()
    compressor = PromptCompressor(model_name=LLMLINGUA2_MODEL, use_llmlingua2=True, device_map="mps")

    long_df = load_belebele_aligned()
    item_ids = sorted(long_df["item_id"].unique())[: args.n_items]
    items = long_df[long_df["item_id"].isin(item_ids)]

    # Deterministic shuffled-passage mapping: passage of the next selected item.
    tasks_meta, prompts = [], []
    for lang in sorted(items["lang"].unique()):
        sub = items[items["lang"] == lang].sort_values("item_id").reset_index(drop=True)
        passages = sub["passage"].tolist()
        for i, row in sub.iterrows():
            shuffled = passages[(i + 7) % len(passages)]
            conds = build_conditions(row.to_dict(), compressor, args.rate, shuffled, seed=SEED + i)
            for cond, passage in conds.items():
                if passage is None:
                    prompt = PROMPT_NO_PASSAGE.format(
                        question=row["question"],
                        a=row["answers"][0], b=row["answers"][1],
                        c=row["answers"][2], d=row["answers"][3],
                    )
                else:
                    prompt = PROMPT_WITH_PASSAGE.format(
                        passage=passage, question=row["question"],
                        a=row["answers"][0], b=row["answers"][1],
                        c=row["answers"][2], d=row["answers"][3],
                    )
                tasks_meta.append(
                    {"item_id": row["item_id"], "lang": lang, "condition": cond,
                     "correct_idx": int(row["correct_idx"])}
                )
                prompts.append(prompt)
        print(f"{lang}: conditions built")

    print(f"Total calls: {len(prompts)} (model={args.model})")
    sem = asyncio.Semaphore(16)
    responses = await asyncio.gather(*[ask(client, args.model, p, sem) for p in prompts])

    records = []
    for meta, resp in zip(tasks_meta, responses):
        pred = parse_answer(resp)
        records.append({**meta, "pred_idx": pred, "raw": resp[:100],
                        "correct": pred == meta["correct_idx"]})

    df = pd.DataFrame(records)
    out_jsonl = RESULTS_DIR / "smoke_eval.jsonl"
    df.to_json(out_jsonl, orient="records", lines=True, force_ascii=False)

    acc = df.pivot_table(index="lang", columns="condition", values="correct", aggfunc="mean")
    order = [c for c in ["full", "llmlingua2", "truncation", "random", "shuffled", "no_context"] if c in acc]
    acc = (acc[order] * 100).round(1)
    acc.to_csv(RESULTS_DIR / "smoke_eval_summary.csv")
    print("\nAccuracy % by condition:")
    print(acc.to_string())
    print(f"\nParse failures: {df['pred_idx'].isna().sum()}/{len(df)}")
    print(f"Saved: {out_jsonl}")


if __name__ == "__main__":
    asyncio.run(main())
