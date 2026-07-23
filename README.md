# Lost in Compression

Code and released artifacts for the paper **"Lost in Compression: A Controlled
Cross-Lingual Audit of Extractive Prompt Compressors"** (Lukauskas, 2026).

We audit learned extractive prompt compressors (LLMLingua-2 XLM-R/mBERT,
Kompress-v2, XProvence v1/v2) against deterministic baselines (TF-IDF,
truncation, random pruning, lemma+stopword) on fully parallel data in ten
languages and five scripts, measuring normalized context utilization and the
transfer gap vs. English on eleven target models from ten vendors
(~258,000 evaluation calls).

## Layout

| Path | Contents |
|---|---|
| `scripts/token_compression/` | All experiment code, `reproduce.sh`, `requirements.txt`, pipeline README |
| `results/token_compression/full/` | Main-arm compressions and per-item model predictions, scores, transfer gaps |
| `results/token_compression/pilot/` | Auxiliary arms: token premium, long-context, MultiEURLEX, translation arbitrage, case-marking probe |
| `results/token_compression/paper/` | Generated figures and LaTeX table fragments |
| `results/token_compression/DATA_CARD.md` | Data & artifact card: sources, licenses, regeneration notes |

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r scripts/token_compression/requirements.txt
python -m spacy download xx_sent_ud_sm
cp .env.example .env   # fill in API keys
cd scripts/token_compression && ./reproduce.sh
```

All reported tables and figures regenerate from the released prediction
shards without any API calls (`analyze_full.py`, `make_tables.py`,
`make_figures.py`; seeds fixed). See
[`scripts/token_compression/README.md`](scripts/token_compression/README.md)
for the step-by-step pipeline.

## Licenses

Code: Apache-2.0 (see `LICENSE`). Model outputs and derived tables:
CC-BY-4.0. Redistributed evaluation text inherits the source dataset
licenses (Belebele and MultiEURLEX are CC-BY-SA); the XProvence checkpoints
(CC BY-NC-ND 4.0) and NLLB (CC-BY-NC-4.0) are non-commercial and are
downloaded from their original repositories at run time. Details in
[`results/token_compression/DATA_CARD.md`](results/token_compression/DATA_CARD.md).

## Citation

```bibtex
@misc{lukauskas2026lostincompression,
  title  = {Lost in Compression: A Controlled Cross-Lingual Audit of
            Extractive Prompt Compressors},
  author = {Lukauskas, Mantas},
  year   = {2026},
  note   = {arXiv preprint}
}
```
