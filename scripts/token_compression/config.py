"""Study configuration: languages, datasets, tokenizers, budgets.

Frozen with the pre-registered pilot protocol (2026-07-18); the language set
was extended once for script diversity (2026-07-21) before any extended-set
data were analyzed.
"""

from pathlib import Path

# Pre-registered core set + script-diversity extension:
# UK (Cyrillic), ZH (Han), AR (Arabic), HI (Devanagari).
LANGS = {
    "eng_Latn": "EN",
    "lit_Latn": "LT",
    "lvs_Latn": "LV",  # Belebele uses lvs_Latn (Standard Latvian)
    "est_Latn": "ET",
    "pol_Latn": "PL",
    "fin_Latn": "FI",
    "ukr_Cyrl": "UK",
    "zho_Hans": "ZH",
    "arb_Arab": "AR",
    "hin_Deva": "HI",
}

CORE_LANGS = ["EN", "LT", "LV", "ET", "PL", "FI"]
EXT_LANGS = ["UK", "ZH", "AR", "HI"]

BELEBELE_DATASET = "facebook/belebele"

# Target-model tokenizers used for *achieved* budget accounting.
# Claude's tokenizer is not public; API usage fields will be used instead.
TARGET_TOKENIZERS = {
    "o200k": ("tiktoken", "o200k_base"),  # GPT-4o/4.1/5 family
    "qwen25": ("hf", "Qwen/Qwen2.5-7B-Instruct"),
    "xlmr": ("hf", "FacebookAI/xlm-roberta-large"),  # compressor-internal, for diagnostics
}

LLMLINGUA2_MODEL = "microsoft/llmlingua-2-xlm-roberta-large-meetingbank"

# Requested keep-rates (~2x, 3x, 4x compression).
KEEP_RATES = [0.5, 0.33, 0.25]

RESULTS_DIR = Path(__file__).resolve().parents[2] / "results" / "token_compression" / "pilot"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

SEED = 20260718
