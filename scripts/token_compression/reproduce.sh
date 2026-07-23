#!/usr/bin/env bash
# One-command reproduction of "Lost in Compression" (see README.md).
#
# Runs the full pipeline end-to-end: token premium -> compression cache ->
# main eval (primary + replication models) -> extra compressors -> auxiliary
# arms (long-context, MultiEURLEX, translation arbitrage) -> analysis ->
# figures + tables. Every step is idempotent/incremental, so re-running after
# an interruption resumes rather than recomputes.
#
# Usage:
#   ./reproduce.sh                 # primary two models, full grid (n=300)
#   FAST=1 ./reproduce.sh          # smoke run (n=20, primary models only)
#   MODELS="gpt-5.4-mini" ./reproduce.sh
#
# Requires API keys in ../../.env (see README). Local compression uses Apple
# MPS if available, else CPU.

set -euo pipefail
cd "$(dirname "$0")"

PY="../../.venv/bin/python"
[ -x "$PY" ] || PY="python"
export MPLBACKEND=Agg

N_ITEMS="${N_ITEMS:-300}"
# Primary models get the full condition/rate grid.
MODELS="${MODELS:-gpt-5.4-mini claude-haiku-4-5}"
# Replication models get the reduced grid (n=150, core conditions, 0.5/0.33).
REPL_MODELS="${REPL_MODELS:-gpt-5.6-luna gemini-3.5-flash nexos-llama-4-maverick \
nexos-mistral-medium-3.5 nexos-deepseek-v4-flash nexos-kimi-k2-6 \
nexos-minimax-m3 nexos-nova-2-lite nexos-qwen3-7-plus}"

if [ "${FAST:-0}" = "1" ]; then
  N_ITEMS=20; MODELS="gpt-5.4-mini"; REPL_MODELS=""
  echo "[reproduce] FAST smoke mode: n=$N_ITEMS, models=$MODELS"
fi

slug() { echo "$1" | sed 's/\./-/g'; }

echo "== 1/9 Token premium (E1) =="
$PY run_premium_check.py

echo "== 2/9 Compression cache (n=$N_ITEMS) =="
$PY build_compression_cache.py --n-items "$N_ITEMS"

echo "== 3/9 Main eval: primary models (full grid) =="
for m in $MODELS; do
  echo "  -> $m"
  $PY run_full_eval.py --model "$m" --n-items "$N_ITEMS"
done

echo "== 4/9 Extra compressors (Kompress-v2 + XProvence v1/v2) =="
$PY run_extra_compressors.py --model gpt-5.4-mini --n-items "$N_ITEMS"
$PY run_extra_compressors.py --model claude-haiku-4-5 --n-items "$N_ITEMS" --eval-only
$PY run_extra_compressors.py --model gpt-5.4-mini --n-items "$N_ITEMS" \
  --methods xprovence_v2 --out-suffix _extracomp2
$PY run_extra_compressors.py --model claude-haiku-4-5 --n-items "$N_ITEMS" \
  --methods xprovence_v2 --out-suffix _extracomp2 --eval-only

echo "== 5/9 Auxiliary arms (long-context, MultiEURLEX, arbitrage) =="
$PY run_longctx_eval.py
$PY run_longctx_matched.py
$PY run_eurlex_eval.py
$PY run_nllb_arm.py

echo "== 6/9 Replication models (reduced grid, n=150) =="
for m in $REPL_MODELS; do
  echo "  -> $m"
  $PY run_full_eval.py --model "$m" --n-items 150 \
    --conditions full,no_context,llmlingua2,truncation,tfidf \
    --rates 0.5,0.33 --out-suffix _newmodel
done

echo "== 7/9 Analysis (transfer gaps + headroom + cluster sensitivity) =="
for m in $MODELS $REPL_MODELS; do
  $PY analyze_full.py --slug "$(slug "$m")"
done
$PY analyze_cluster_sensitivity.py

echo "== 8/9 Figures =="
$PY make_figures.py

echo "== 9/9 Tables =="
$PY make_tables.py

echo "[reproduce] Done. Figures -> results/token_compression/paper/figures/,"
echo "            tables -> results/token_compression/paper/tables/."
