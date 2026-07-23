"""PRELIMINARY case-marking probe run on unvalidated draft items.

Purpose: check whether the probe has any signal before native-speaker
validation. Results are marked preliminary and must be re-run after item
review. Conditions: full, llmlingua2@0.5, llmlingua2@0.33, in LT and EN.

Key metric beyond accuracy: role-reversal rate — how often the model picks
the OTHER actor (option B) rather than 'both'/'not stated', i.e., actively
misassigns who did what to whom.
"""

import asyncio
import os
import re

import pandas as pd
from dotenv import load_dotenv

from config import LLMLINGUA2_MODEL, RESULTS_DIR
from run_pilot_eval import ask, make_client

MODEL = "gpt-5.4-mini"

PROMPT = """Read the passage and answer the question.

Passage:
{passage}

Question: {question}

A. {a}
B. {b}
C. {c}
D. {d}

Answer with only one letter: A, B, C, or D."""


def parse(text: str) -> int | None:
    m = re.search(r"\b([ABCD])\b", (text or "").strip().upper())
    return "ABCD".index(m.group(1)) if m else None


async def main() -> None:
    load_dotenv(dotenv_path=os.path.join(os.path.dirname(__file__), "..", "..", ".env"))
    from llmlingua import PromptCompressor

    compressor = PromptCompressor(model_name=LLMLINGUA2_MODEL, use_llmlingua2=True, device_map="mps")
    client = make_client(MODEL)

    items = pd.read_csv(RESULTS_DIR / "probe_items_draft.csv")
    tasks_meta, prompts = [], []
    for _, row in items.iterrows():
        for lang, p_col, q_col, o_col in [("LT", "passage_lt", "question_lt", "options_lt"),
                                          ("EN", "passage_en", "question_en", "options_en")]:
            passage = row[p_col]
            opts = row[o_col].split(" | ")
            variants = {"full": passage}
            for rate in (0.5, 0.33):
                variants[f"ll2_{rate}"] = compressor.compress_prompt(
                    passage, rate=rate, force_tokens=["\n", "?"])["compressed_prompt"]
            for cond, text in variants.items():
                crit_col = "critical_lt" if lang == "LT" else "critical_en"
                # crude check: does any word of the critical sentence survive?
                crit_words = set(re.findall(r"\w+", row[crit_col].lower()))
                surv = len(crit_words & set(re.findall(r"\w+", text.lower()))) / len(crit_words)
                tasks_meta.append({"probe_id": row["probe_id"], "lang": lang, "condition": cond,
                                   "critical_survival": round(surv, 2)})
                prompts.append(PROMPT.format(passage=text, question=row[q_col],
                                             a=opts[0], b=opts[1], c=opts[2], d=opts[3]))

    print(f"Total calls: {len(prompts)}")
    sem = asyncio.Semaphore(24)
    responses = await asyncio.gather(*[ask(client, MODEL, p, sem) for p in prompts])

    recs = []
    for meta, resp in zip(tasks_meta, responses):
        pred = parse(resp)
        recs.append({**meta, "pred": pred, "correct": pred == 0, "role_reversal": pred == 1})
    df = pd.DataFrame(recs)
    df.to_json(RESULTS_DIR / "probe_prelim.jsonl", orient="records", lines=True, force_ascii=False)

    summary = df.groupby(["lang", "condition"]).agg(
        acc=("correct", "mean"), reversal=("role_reversal", "mean"),
        crit_survival=("critical_survival", "mean"), n=("probe_id", "count")).round(3)
    summary.to_csv(RESULTS_DIR / "probe_prelim_summary.csv")
    print(summary.to_string())


if __name__ == "__main__":
    asyncio.run(main())
