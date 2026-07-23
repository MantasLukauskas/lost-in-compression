"""Extra learned compressors arm: Headroom Kompress-v2 + XProvence v1/v2.

Kompress-v2 (chopratejas/kompress-v2-base, ModernBERT, English-dominant
17-domain supervision) is passage-level with a word-based target_ratio; ZH
is a structural no-op because content.split() cannot segment Han script.
XProvence (naver/xprovence-reranker-bgem3-v{1,2}, BGE-M3 reranker, trained
multilingually) is QUERY-AWARE, so compression is per item (question), not
per passage; its knob is a score threshold, stored in the `rate` column
(0.1 conservative, 0.5 aggressive). v2 (translated-MS-MARCO training) is a
separate method name `xprovence_v2` in the cache.

Phase 1 caches compressions incrementally to extra_compression_cache.parquet
(flushed as it goes, so interrupted runs resume). Phase 2 evals via the
target model and writes full_belebele_<slug><out_suffix>.jsonl, which
analyze_full.py merges with the base shard (full/no_context anchors come
from there).

Usage:
  python run_extra_compressors.py --model gpt-5.4-mini            # v1 arm
  python run_extra_compressors.py --methods xprovence_v2 \
      --out-suffix _extracomp2 --model gpt-5.4-mini               # v2 arm
"""

import argparse
import asyncio
import os
import time

import pandas as pd
from dotenv import load_dotenv

from config import RESULTS_DIR
from data import load_belebele_aligned
from tokenizers_util import count_tokens
from run_pilot_eval import PROMPT_WITH_PASSAGE, parse_answer, ask, make_client

FULL_DIR = RESULTS_DIR.parent / "full"
CACHE_PATH = FULL_DIR / "extra_compression_cache.parquet"

KOMPRESS_RATES = [0.5, 0.33]
XPROVENCE_THRESHOLDS = [0.1, 0.5]
# method name (cache key) -> HF repo
XPROVENCE_REPOS = {
    "xprovence": "naver/xprovence-reranker-bgem3-v1",
    "xprovence_v2": "naver/xprovence-reranker-bgem3-v2",
}


def load_xprovence(repo: str):
    import torch
    from transformers import XLMRobertaConfig
    from transformers.dynamic_module_utils import get_class_from_dynamic_module

    # The v1 repo's custom XProvenceConfig predates current transformers and
    # lacks standard attrs (is_decoder, ...); the checkpoint is a plain XLM-R
    # reranker, so loading with XLMRobertaConfig is weight-exact. Fall back to
    # trust_remote_code for repos whose dynamic module layout differs (v2).
    try:
        cls = get_class_from_dynamic_module("modeling_xprovence_hf.XProvence", repo)
        cfg = XLMRobertaConfig.from_pretrained(repo)
        model = cls.from_pretrained(repo, config=cfg)
    except Exception as e:
        print(f"  dynamic-module load failed ({type(e).__name__}: {e}); "
              f"falling back to AutoModel trust_remote_code", flush=True)
        from transformers import AutoModel

        model = AutoModel.from_pretrained(repo, trust_remote_code=True)
    model.eval()
    if torch.backends.mps.is_available():
        model = model.to("mps")
    return model


def compress_phase(items: pd.DataFrame, methods: list[str]) -> pd.DataFrame:
    existing = pd.read_parquet(CACHE_PATH) if CACHE_PATH.exists() else pd.DataFrame(
        columns=["key", "lang", "method", "rate", "compressed", "orig_o200k", "achieved_o200k"])
    have = set(zip(existing["key"], existing["lang"], existing["method"], existing["rate"]))
    print(f"Extra cache turi {len(existing)} eiluciu")
    rows = []

    def flush():
        # Incremental save so an interrupted run resumes from the cache.
        nonlocal existing, rows
        if rows:
            existing = pd.concat([existing, pd.DataFrame(rows)], ignore_index=True)
            existing.to_parquet(CACHE_PATH)
            rows = []

    # --- Kompress: passage-level ---
    if "kompress" in methods:
        from headroom.transforms.kompress_compressor import KompressCompressor

        komp = KompressCompressor()
        komp.preload()
        passages = items.drop_duplicates(["passage_id", "lang"])[["passage_id", "lang", "passage"]]
        t0 = time.time()
        n_new = 0
        for _, row in passages.iterrows():
            orig = count_tokens(row["passage"], "o200k")
            for rate in KOMPRESS_RATES:
                if (row["passage_id"], row["lang"], "kompress", rate) in have:
                    continue
                out = komp.compress(row["passage"], target_ratio=rate).compressed
                rows.append({"key": row["passage_id"], "lang": row["lang"], "method": "kompress",
                             "rate": rate, "compressed": out, "orig_o200k": orig,
                             "achieved_o200k": count_tokens(out, "o200k") / orig})
                n_new += 1
        print(f"Kompress: +{n_new} ({time.time() - t0:.0f}s)")
        flush()

    # --- XProvence v1/v2: item-level (query-aware) ---
    for method in [m for m in methods if m in XPROVENCE_REPOS]:
        todo = [r for _, r in items.iterrows()
                if any((r["item_id"], r["lang"], method, th) not in have
                       for th in XPROVENCE_THRESHOLDS)]
        if not todo:
            continue
        xp = load_xprovence(XPROVENCE_REPOS[method])
        t0 = time.time()
        batch = 16
        for th in XPROVENCE_THRESHOLDS:
            sub = [r for r in todo if (r["item_id"], r["lang"], method, th) not in have]
            for i in range(0, len(sub), batch):
                chunk = sub[i:i + batch]
                out = xp.process([r["question"] for r in chunk],
                                 [[r["passage"]] for r in chunk],
                                 threshold=th, enable_warnings=False)
                for r, pruned in zip(chunk, out["pruned_context"]):
                    orig = count_tokens(r["passage"], "o200k")
                    text = pruned[0] if isinstance(pruned, list) else pruned
                    rows.append({"key": r["item_id"], "lang": r["lang"], "method": method,
                                 "rate": th, "compressed": text, "orig_o200k": orig,
                                 "achieved_o200k": count_tokens(text, "o200k") / orig})
                if i % (batch * 20) == 0:
                    print(f"  {method} th={th}: {i}/{len(sub)} ({time.time() - t0:.0f}s)",
                          flush=True)
                    flush()
            flush()
        del xp

    flush()
    print(f"Extra cache: {len(existing)} eiluciu")
    print(existing.groupby(["method", "rate", "lang"])["achieved_o200k"].mean().round(2).to_string())
    return existing


_progress = {"done": 0, "total": 0}


async def ask_retry(client, model, prompt, sem, timeout=240):
    # Timeout covers only the API call (inner no-op semaphore), not the
    # queue wait; without it one hung response stalls the whole gather.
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


async def eval_phase(items: pd.DataFrame, cache: pd.DataFrame, model: str,
                     concurrency: int, methods: list[str], out_suffix: str) -> None:
    comp = {(r.key, r.lang, r.method, r.rate): (r.compressed, r.achieved_o200k)
            for r in cache.itertuples()}
    client = make_client(model)
    tasks_meta, prompts = [], []

    def add(row, cond, rate, passage, achieved):
        prompts.append(PROMPT_WITH_PASSAGE.format(
            passage=passage, question=row["question"], a=row["answers"][0],
            b=row["answers"][1], c=row["answers"][2], d=row["answers"][3]))
        tasks_meta.append({"item_id": row["item_id"], "lang": row["lang"], "condition": cond,
                           "rate": rate, "achieved_rate": achieved,
                           "correct_idx": int(row["correct_idx"])})

    for _, row in items.iterrows():
        if "kompress" in methods:
            for rate in KOMPRESS_RATES:
                key = (row["passage_id"], row["lang"], "kompress", rate)
                if key in comp:
                    add(row, "kompress", rate, *comp[key])
        for method in [m for m in methods if m in XPROVENCE_REPOS]:
            for th in XPROVENCE_THRESHOLDS:
                key = (row["item_id"], row["lang"], method, th)
                if key in comp:
                    text, ach = comp[key]
                    if not text.strip():  # everything pruned -> keep as empty-context marker
                        text = "(empty)"
                    add(row, method, th, text, ach)

    print(f"Total calls: {len(prompts)} (model={model})", flush=True)
    _progress["total"] = len(prompts)
    sem = asyncio.Semaphore(concurrency)
    responses = await asyncio.gather(*[ask_retry(client, model, p, sem) for p in prompts])

    records = []
    for meta, resp in zip(tasks_meta, responses):
        pred = parse_answer(resp) if not (resp or "").startswith("__ERROR__") else None
        records.append({**meta, "pred_idx": pred, "correct": pred == meta["correct_idx"],
                        "api_error": (resp or "").startswith("__ERROR__")})
    df = pd.DataFrame(records)
    slug = model.replace("/", "_").replace(".", "-")
    out = FULL_DIR / f"full_belebele_{slug}{out_suffix}.jsonl"
    df.to_json(out, orient="records", lines=True, force_ascii=False)
    print(f"API errors: {df['api_error'].sum()}, parse fail: {df['pred_idx'].isna().sum()}/{len(df)}")
    acc = (df.pivot_table(index="lang", columns=["condition", "rate"], values="correct",
                          aggfunc="mean") * 100).round(1)
    print(acc.to_string())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="gpt-5.4-mini")
    parser.add_argument("--n-items", type=int, default=300)
    parser.add_argument("--concurrency", type=int, default=24)
    parser.add_argument("--compress-only", action="store_true")
    parser.add_argument("--eval-only", action="store_true")
    parser.add_argument("--methods", default="kompress,xprovence",
                        help="comma list: kompress,xprovence,xprovence_v2")
    parser.add_argument("--out-suffix", default="_extracomp")
    parser.add_argument("--langs", default=None, help="comma list, e.g. UK,ZH")
    args = parser.parse_args()
    methods = args.methods.split(",")

    load_dotenv(dotenv_path=os.path.join(os.path.dirname(__file__), "..", "..", ".env"))

    long_df = load_belebele_aligned()
    item_ids = sorted(long_df["item_id"].unique())[: args.n_items]
    items = long_df[long_df["item_id"].isin(item_ids)].copy()
    if args.langs:
        items = items[items["lang"].isin(args.langs.split(","))]
    items["passage_id"] = items["item_id"].str.split("#").str[0]

    if args.eval_only:
        cache = pd.read_parquet(CACHE_PATH)
    else:
        cache = compress_phase(items, methods)
    if not args.compress_only:
        asyncio.run(eval_phase(items, cache, args.model, args.concurrency,
                               methods, args.out_suffix))


if __name__ == "__main__":
    main()
