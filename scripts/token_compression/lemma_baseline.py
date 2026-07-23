"""Deterministic $0 compressor baseline: stopword removal + lemmatization.

For inflected languages lemmas are shorter and less subword-fragmented, so this
is a 'free' compression candidate. Achieved rate is not budget-controllable;
it is measured and reported.
"""

import re

import simplemma
import stopwordsiso

# simplemma has no ZH/AR/HI support; lemma_stop is only defined where it does.
SIMPLEMMA_LANG = {"EN": "en", "LT": "lt", "LV": "lv", "ET": "et", "PL": "pl", "FI": "fi",
                  "UK": "uk"}
_STOPWORDS = {short: stopwordsiso.stopwords(code) for short, code in SIMPLEMMA_LANG.items()}


def supports(lang: str) -> bool:
    return lang in SIMPLEMMA_LANG

TOKEN_RE = re.compile(r"\w+|[^\w\s]", re.UNICODE)


def lemma_stop_compress(text: str, lang: str) -> str:
    code = SIMPLEMMA_LANG[lang]
    stops = _STOPWORDS[lang]
    kept = []
    for tok in TOKEN_RE.findall(text):
        if not tok[0].isalnum():
            continue  # drop punctuation
        if tok.lower() in stops:
            continue
        lemma = simplemma.lemmatize(tok, lang=code)
        kept.append(lemma)
    return " ".join(kept)
