"""Translation-arbitrage pilot arm (appendix): NLLB context translation paths.

Scenario: user content is in a non-EN language; the bulky CONTEXT is machine-
translated to EN (cheaper tokens, better-compressible), while the question and
options stay in the original language.

Paths per item (5 non-EN languages):
  nllb_full – passage translated to EN, uncompressed
  nllb_ll2  – passage translated to EN, then LLMLingua-2 @ rate

Comparison against native-language full / llmlingua2 comes from the existing
pilot_belebele results. Token accounting in o200k for all paths.

Usage: python run_nllb_arm.py --n-items 60 --rate 0.33 --model gpt-5.4-mini
"""

import argparse
import asyncio
import json
import os
import re

import pandas as pd
from dotenv import load_dotenv

from config import LLMLINGUA2_MODEL, RESULTS_DIR, SEED
from data import load_belebele_aligned
from tokenizers_util import count_tokens
from run_pilot_eval import PROMPT_WITH_PASSAGE, parse_answer, ask, make_client

NLLB_MODEL = "facebook/nllb-200-distilled-600M"
NLLB_CODES = {"LT": "lit_Latn", "LV": "lvs_Latn", "ET": "est_Latn", "PL": "pol_Latn", "FI": "fin_Latn"}
SENT_RE = re.compile(r"(?<=[.!?])\s+")

TRANS_CACHE = RESULTS_DIR / "nllb_translations.jsonl"


def load_translator():
    import torch
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(NLLB_MODEL)
    model = AutoModelForSeq2SeqLM.from_pretrained(NLLB_MODEL, torch_dtype=torch.float32).to("mps")
    model.eval()
    return tok, model


def translate_batch(tok, model, sentences: list[str], src_code: str) -> list[str]:
    import torch

    tok.src_lang = src_code
    out = []
    B = 16
    for i in range(0, len(sentences), B):
        batch = sentences[i : i + B]
        enc = tok(batch, return_tensors="pt", padding=True, truncation=True, max_length=384).to("mps")
        with torch.no_grad():
            gen = model.generate(
                **enc,
                forced_bos_token_id=tok.convert_tokens_to_ids("eng_Latn"),
                max_new_tokens=384,
                num_beams=1,
            )
        out.extend(tok.batch_decode(gen, skip_special_tokens=True))
    return out


def translate_passages(items: pd.DataFrame) -> dict[tuple[str, str], str]:
    """{(item_id, lang): en_translation}; cached on disk."""
    cache: dict[tuple[str, str], str] = {}
    if TRANS_CACHE.exists():
        with open(TRANS_CACHE) as fh:
            for line in fh:
                r = json.loads(line)
                cache[(r["item_id"], r["lang"])] = r["translation"]

    todo = [(row["item_id"], row["lang"], row["passage"])
            for _, row in items.iterrows()
            if row["lang"] in NLLB_CODES and (row["item_id"], row["lang"]) not in cache]
    if not todo:
        return cache

    tok, model = load_translator()
    with open(TRANS_CACHE, "a") as fh:
        for lang in sorted({t[1] for t in todo}):
            group = [t for t in todo if t[1] == lang]
            # Sentence-level translation: NLLB is trained on sentences.
            sent_lists = [SENT_RE.split(p) for _, _, p in group]
            flat = [s for sl in sent_lists for s in sl if s.strip()]
            translated = translate_batch(tok, model, flat, NLLB_CODES[lang])
            pos = 0
            for (item_id, lg, _), sl in zip(group, sent_lists):
                k = len([s for s in sl if s.strip()])
                trans = " ".join(translated[pos : pos + k])
                pos += k
                cache[(item_id, lg)] = trans
                fh.write(json.dumps({"item_id": item_id, "lang": lg, "translation": trans},
                                    ensure_ascii=False) + "\n")
            print(f"NLLB {lang}: {len(group)} pasazu isversta")
    return cache


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-items", type=int, default=60)
    parser.add_argument("--rate", type=float, default=0.33)
    parser.add_argument("--model", default="gpt-5.4-mini")
    parser.add_argument("--concurrency", type=int, default=16)
    args = parser.parse_args()

    load_dotenv(dotenv_path=os.path.join(os.path.dirname(__file__), "..", "..", ".env"))

    long_df = load_belebele_aligned()
    item_ids = sorted(long_df["item_id"].unique())[: args.n_items]
    items = long_df[long_df["item_id"].isin(item_ids) & long_df["lang"].isin(NLLB_CODES)]

    translations = translate_passages(items)

    from llmlingua import PromptCompressor

    compressor = PromptCompressor(model_name=LLMLINGUA2_MODEL, use_llmlingua2=True, device_map="mps")
    client = make_client(args.model)

    tasks_meta, prompts = [], []
    for _, row in items.iterrows():
        en_passage = translations[(row["item_id"], row["lang"])]
        compressed = compressor.compress_prompt(en_passage, rate=args.rate,
                                                force_tokens=["\n", "?"])["compressed_prompt"]
        native_tokens = count_tokens(row["passage"], "o200k")
        for cond, passage in [("nllb_full", en_passage), ("nllb_ll2", compressed)]:
            prompts.append(PROMPT_WITH_PASSAGE.format(
                passage=passage, question=row["question"], a=row["answers"][0],
                b=row["answers"][1], c=row["answers"][2], d=row["answers"][3]))
            tasks_meta.append({
                "item_id": row["item_id"], "lang": row["lang"], "condition": cond,
                "correct_idx": int(row["correct_idx"]),
                "passage_tokens": count_tokens(passage, "o200k"),
                "native_tokens": native_tokens,
            })

    print(f"Total calls: {len(prompts)} (model={args.model})")
    sem = asyncio.Semaphore(args.concurrency)
    responses = await asyncio.gather(*[ask(client, args.model, p, sem) for p in prompts])

    records = [{**m, "pred_idx": parse_answer(r), "correct": parse_answer(r) == m["correct_idx"]}
               for m, r in zip(tasks_meta, responses)]
    df = pd.DataFrame(records)
    slug = args.model.replace("/", "_").replace(".", "-")
    df.to_json(RESULTS_DIR / f"nllb_arm_{slug}.jsonl", orient="records", lines=True, force_ascii=False)

    acc = (df.pivot_table(index="lang", columns="condition", values="correct", aggfunc="mean") * 100).round(1)
    cost = df.groupby(["lang", "condition"]).apply(
        lambda g: (g["passage_tokens"] / g["native_tokens"]).mean(), include_groups=False
    ).unstack(1).round(3)
    acc.to_csv(RESULTS_DIR / f"nllb_summary_{slug}.csv")
    print("\nAccuracy % (vertimo keliai):")
    print(acc.to_string())
    print("\nPasazo tokenai / native tokenai (o200k):")
    print(cost.to_string())
    print(f"\nParse failures: {df['pred_idx'].isna().sum()}/{len(df)}")


if __name__ == "__main__":
    asyncio.run(main())
