"""Compressor family for the full study.

Unified interface: fn(text, lang, rate) -> compressed str.
  llmlingua2 – learned token classifier (XLM-R), the primary audit target
  llmlingua1 – perplexity-based iterative pruning (Qwen2.5-0.5B on MPS)
  tfidf      – deterministic sentence-extractive baseline, no GPU

Budget-matched controls (truncation, random) live in conditions.py and are
matched to the llmlingua2 achieved budget, as in the pilot.
"""

import math
import re
from collections import Counter
from functools import lru_cache

from config import LLMLINGUA2_MODEL
from tokenizers_util import count_tokens

LLMLINGUA1_MODEL = "Qwen/Qwen2.5-0.5B"
LLMLINGUA2_MBERT_MODEL = "microsoft/llmlingua-2-bert-base-multilingual-cased-meetingbank"
# Sentence terminators incl. CJK (。！？), Arabic (؟), Devanagari danda (।).
SENT_RE = re.compile(r"(?<=[.!?。！？؟।])\s*")
WORD_RE = re.compile(r"\w+", re.UNICODE)


@lru_cache(maxsize=1)
def _ll2():
    from llmlingua import PromptCompressor

    return PromptCompressor(model_name=LLMLINGUA2_MODEL, use_llmlingua2=True, device_map="mps")


@lru_cache(maxsize=1)
def _ll2_mbert():
    from llmlingua import PromptCompressor

    return PromptCompressor(model_name=LLMLINGUA2_MBERT_MODEL, use_llmlingua2=True, device_map="mps")


@lru_cache(maxsize=1)
def _ll1():
    from llmlingua import PromptCompressor

    return PromptCompressor(model_name=LLMLINGUA1_MODEL, device_map="mps")


def compress_llmlingua2(text: str, lang: str, rate: float) -> str:
    return _ll2().compress_prompt(text, rate=rate, force_tokens=["\n", "?"])["compressed_prompt"]


def compress_ll2_mbert(text: str, lang: str, rate: float) -> str:
    return _ll2_mbert().compress_prompt(text, rate=rate, force_tokens=["\n", "?"])["compressed_prompt"]


def compress_llmlingua1(text: str, lang: str, rate: float) -> str:
    res = _ll1().compress_prompt(
        context=[text], rate=rate, use_context_level_filter=False, use_token_level_filter=True
    )
    return res["compressed_prompt"]


class TfidfCompressor:
    """Sentence extraction by mean TF-IDF, order-preserving, to an o200k budget.

    IDF is estimated per language from the passage pool passed at build time.
    """

    @staticmethod
    def _words(text: str, lang: str) -> list[str]:
        # Chinese has no whitespace segmentation; use characters as units.
        if lang == "ZH":
            return [ch for ch in text if "\u4e00" <= ch <= "\u9fff"]
        return [w.lower() for w in WORD_RE.findall(text)]

    def __init__(self, corpus_by_lang: dict[str, list[str]]):
        self._idf: dict[str, dict[str, float]] = {}
        for lang, passages in corpus_by_lang.items():
            df: Counter = Counter()
            for p in passages:
                df.update(set(self._words(p, lang)))
            n = len(passages)
            self._idf[lang] = {w: math.log(n / (1 + c)) + 1 for w, c in df.items()}

    def __call__(self, text: str, lang: str, rate: float) -> str:
        idf = self._idf[lang]
        sentences = [s for s in SENT_RE.split(text) if s.strip()]
        budget = max(1, int(count_tokens(text, "o200k") * rate))

        scored = []
        for i, sent in enumerate(sentences):
            words = self._words(sent, lang)
            if not words:
                continue
            tf = Counter(words)
            score = sum((cnt / len(words)) * idf.get(w, 1.0) for w, cnt in tf.items())
            scored.append((score, i, sent))
        scored.sort(reverse=True)

        kept_idx, used = [], 0
        for _, i, sent in scored:
            cost = count_tokens(sent, "o200k")
            if used + cost > budget and kept_idx:
                continue
            kept_idx.append(i)
            used += cost
            if used >= budget:
                break
        return " ".join(sentences[i] for i in sorted(kept_idx))
