# Data & artifact card — *Lost in Compression*

This card documents the released artifacts for the paper *Lost in Compression:
A Controlled Cross-Lingual Audit of Extractive Prompt Compressors*. Code is
Apache-2.0 (repository `LICENSE`). Model outputs and derived tables are
released under CC-BY-4.0. Redistributed evaluation text inherits the source
dataset licenses below.

## Source data (not re-hosted; auto-downloaded from the HF hub)

| Dataset | Role | License | Access |
|---|---|---|---|
| Belebele (FLORES-200 passages) | Primary reading-comprehension MCQ, 10 languages × 300 parallel items | CC-BY-SA-4.0 | `facebook/belebele` via `data.py` |
| MultiEURLEX | Long-document EUROVOC topic classification, 6 core langs × 24 docs | CC-BY-SA-4.0 (EU legal texts) | `multi_eurlex` via `eurlex_data.py` |

We do not redistribute the source corpora; `data.py`/`eurlex_data.py` download
and align them by parallel item/document IDs at run time.

## Models

**Compressors** (public checkpoints, downloaded at run time):
- `microsoft/llmlingua-2-xlm-roberta-large-meetingbank` (MIT)
- `microsoft/llmlingua-2-bert-base-multilingual-cased-meetingbank` (MIT)
- `chopratejas/kompress-v2-base` via `headroom-ai[ml]` (Apache-2.0)
- `naver/xprovence-reranker-bgem3-v1` and `...-v2` (XProvence; CC BY-NC-ND 4.0 — research use)
- `facebook/nllb-200-distilled-600M` (CC-BY-NC-4.0 — arbitrage arm only)

**Target models** (11, evaluated via vendor APIs; outputs released, weights
not): GPT-5.4-mini, GPT-5.6-luna, Claude Haiku 4.5, Gemini 3.5 Flash, and
seven open-weights/hosted models via the Nexos gateway (Llama 4 Maverick,
Mistral Medium 3.5, DeepSeek V4 Flash, Kimi K2.6, MiniMax M3, Nova 2 Lite,
Qwen 3.7 Plus).

## Released artifacts (`results/token_compression/`)

| Path | Contents |
|---|---|
| `full/compression_cache.parquet` | All LLMLingua-2 (XLM-R/mBERT), TF-IDF, lemma+stopword compressions × 3 rates × 10 langs |
| `full/extra_compression_cache.parquet` | Kompress-v2 + XProvence compressions |
| `full/full_belebele_<slug>*.jsonl` | Per-item model predictions (item_id, lang, condition, rate, pred/correct) |
| `full/scores_<slug>.csv` | Per lang × method × rate accuracy + normalized utilization |
| `full/transfer_gaps_<slug>.csv` | Transfer gap vs EN with 95% bootstrap CI, significance flag |
| `full/headroom_<slug>.csv` | Deepest keep-rate with normalized score ≥ 0.8 |
| `pilot/longctx_*.jsonl`, `pilot/eurlex_*`, `pilot/arbitrage_comparison.csv` | Auxiliary arms |
| `pilot/probe_items_draft.csv`, `pilot/probe_prelim*.{jsonl,csv}` | Case-marking probe items (template-generated, native-speaker reviewed) and preliminary run |
| `paper/figures/`, `paper/tables/` | Generated figures and LaTeX table fragments |

`_ext` = 4 script-diversity languages (UK/ZH/AR/HI); `_mbert6` = mBERT
compressor on the 6 core languages; `_extracomp` = Kompress-v2 + XProvence
v1; `_extracomp2` = XProvence v2; `_newmodel` / `_newmodel_<LANG>` =
reduced-grid replication models (per-language shards are resumable runs).
`analyze_full.py` and
`make_tables.py` merge all shards per slug and de-duplicate.

## Regeneration

See `scripts/token_compression/README.md` and `reproduce.sh`. Everything is
idempotent/incremental; `FAST=1 ./reproduce.sh` runs a small smoke pass.
Statistical outputs are seeded (global seed 20260718; bootstrap 2,000
resamples), so tables reproduce exactly from the released prediction shards
via `analyze_full.py` + `make_tables.py` without any API calls.

## Scope, ethics, and known limitations

- **No personal data.** Belebele/MultiEURLEX are public benchmark texts;
  released JSONL contains only item IDs, conditions, and A/B/C/D predictions.
- **Non-commercial checkpoints.** XProvence and NLLB are CC-BY-NC; use them
  under research terms only.
- **API drift.** Hosted target models can change behind their endpoints;
  released prediction shards are the frozen record behind every reported
  number. Re-running the API steps may not reproduce them bit-for-bit.
- **Language scope.** Ten languages / five scripts; Russian was intentionally
  excluded and Ukrainian included for Cyrillic coverage.
- **Case-marking probe.** The Lithuanian probe items are constructed from a
  closed template inventory and were reviewed by a native speaker; probe
  results in the paper remain marked *preliminary* pending the design
  extensions listed in the paper's Appendix D.
