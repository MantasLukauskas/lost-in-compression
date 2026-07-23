"""Builds evaluation conditions per item with matched achieved token budgets.

Conditions (pilot):
  full          – original passage
  no_context    – no passage at all (contamination control)
  shuffled      – passage from a different item, same language (relevance control)
  llmlingua2    – LLMLingua-2 compressed at requested keep-rate
  truncation    – original prefix-truncated to the SAME achieved o200k budget
  random        – random word deletion to the SAME achieved o200k budget (seeded)

Matching to the compressor's achieved budget (not the requested rate) follows
the pre-registered protocol (conditions section).
"""

import random as _random

from tokenizers_util import _get, count_tokens


def truncate_to_budget(text: str, budget_tokens: int) -> str:
    kind, tok = _get("o200k")
    ids = tok.encode(text)
    return tok.decode(ids[:budget_tokens])


def random_prune_to_budget(text: str, budget_tokens: int, seed: int) -> str:
    """Delete random words until the o200k token count is within budget."""
    rng = _random.Random(seed)
    words = text.split()
    while len(words) > 1 and count_tokens(" ".join(words), "o200k") > budget_tokens:
        # Remove words in batches proportional to the overshoot for speed.
        current = count_tokens(" ".join(words), "o200k")
        overshoot = max(1, int(len(words) * (current - budget_tokens) / current * 0.8))
        for _ in range(min(overshoot, len(words) - 1)):
            words.pop(rng.randrange(len(words)))
    return " ".join(words)


def build_conditions(item: dict, compressor, rate: float, shuffled_passage: str, seed: int) -> dict:
    """Return {condition_name: passage_text_or_None}."""
    passage = item["passage"]
    res = compressor.compress_prompt(passage, rate=rate, force_tokens=["\n", "?"])
    compressed = res["compressed_prompt"]
    budget = count_tokens(compressed, "o200k")
    return {
        "full": passage,
        "no_context": None,
        "shuffled": shuffled_passage,
        "llmlingua2": compressed,
        "truncation": truncate_to_budget(passage, budget),
        "random": random_prune_to_budget(passage, budget, seed),
    }
