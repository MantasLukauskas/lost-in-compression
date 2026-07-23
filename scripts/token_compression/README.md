# Lost in Compression: a multilingual audit of extractive prompt compressors

Code for the paper. We audit learned extractive compressors (LLMLingua-2
XLM-R/mBERT, Kompress-v2, XProvence) against deterministic baselines
(TF-IDF, truncation, random pruning, lemma+stopword) on fully parallel data
in ten languages / five scripts, measuring normalized context utilization
and the transfer gap vs. English on multiple target models.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m spacy download xx_sent_ud_sm
```

API keys go in `.env` (`OPENAI_API_KEY`, `ANTHROPIC_API_KEY`,
`GOOGLE_API_KEY`, `NEXOS_API_KEY`/`NEXOS_BASE_URL` for the open-weights
gateway). Local compression runs on Apple MPS by default (`compressors.py`).

## Quick start

Reproduce the whole study with one command (idempotent; resumes if
interrupted):

```bash
./reproduce.sh            # primary + replication models, full grid
FAST=1 ./reproduce.sh     # small smoke pass (n=20, one model)
```

All reported tables/figures regenerate from the released prediction shards
without any API calls via `analyze_full.py` + `make_tables.py` +
`make_figures.py` (seeds are fixed). Released artifacts, dataset licenses, and
regeneration notes are documented in
[`../../results/token_compression/DATA_CARD.md`](../../results/token_compression/DATA_CARD.md).

## Pipeline

`reproduce.sh` runs the steps below in order; you can also run them
individually.

Order matters only where noted; every step is idempotent/incremental.

| Step | Script | Output |
|---|---|---|
| 1. Token premium (E1) | `run_premium_check.py` | `results/.../premium.csv` |
| 2. Compression cache | `build_compression_cache.py --n-items 300` | `full/compression_cache.parquet` |
| 3. Main eval per model | `run_full_eval.py --model gpt-5.4-mini` | `full/full_belebele_<slug>.jsonl` |
| 4. Extra compressors | `run_extra_compressors.py --model gpt-5.4-mini` | `full/extra_compression_cache.parquet`, `..._extracomp.jsonl` |
| 5. Long-context arm | `run_longctx_eval.py`, `run_longctx_matched.py` | `pilot/longctx_<slug>.jsonl` |
| 6. MultiEURLEX arm | `run_eurlex_eval.py` | `pilot/eurlex_*.csv` |
| 7. Translation arbitrage | `run_nllb_arm.py` | `pilot/arbitrage_comparison.csv` |
| 8. Analysis | `analyze_full.py --slug <slug>` | `full/scores_*.csv`, `transfer_gaps_*.csv`, `headroom_*.csv` |
| 8b. Cluster-bootstrap sensitivity | `analyze_cluster_sensitivity.py` | `full/cluster_sensitivity_*.csv` |
| 9. Figures / tables | `make_figures.py`, `make_tables.py` | `paper/figures/`, `paper/tables/` |
| 10. Case-marking probe (optional) | `gen_probe_items.py`, `make_probe_review.py`, `run_probe_prelim.py` | `pilot/probe_items_draft.csv`, `pilot/probe_prelim*.{jsonl,csv}` |

The probe items must pass native-speaker review (`make_probe_review.py`
builds the review UI) before `run_probe_prelim.py` is meaningful.

Replication targets use a reduced grid, e.g.:

```bash
python run_full_eval.py --model nexos-kimi-k2-6 --n-items 150 \
  --conditions full,no_context,llmlingua2,truncation,tfidf \
  --rates 0.5,0.33 --out-suffix _newmodel
```

## Key implementation notes

- **Budget matching**: truncation/random controls are matched per item to
  LLMLingua-2's *achieved* o200k budget, not the requested rate.
- **Normalized utilization**: `U = (acc_cond - acc_no_context) /
  (acc_full - acc_no_context)`; transfer gap `tau = U_EN - U_lang`;
  uncertainty via vectorized item-level paired bootstrap (2,000 resamples,
  fixed seed) in `analyze_full.py`.
- **Answer parsing** (`run_pilot_eval.parse_answer`): script-agnostic,
  because word-boundary regexes fail adjacent to CJK/Arabic/Devanagari
  characters, and verbose CoT models emit reasoning before the letter.
- **Kompress-v2** must be audited through `KompressCompressor` directly;
  the higher-level `UniversalCompressor` routes plain text to a no-op.
- **XProvence** ships a custom config incompatible with current
  transformers; `run_extra_compressors.load_xprovence` loads the checkpoint
  with `XLMRobertaConfig` (weight-exact) via the repo's dynamic class.

## Data

Belebele (FLORES-200 passages, CC-BY-SA) via `data.py`; MultiEURLEX via
`eurlex_data.py`. Both are auto-downloaded from the HF hub and aligned by
parallel item/document IDs.
