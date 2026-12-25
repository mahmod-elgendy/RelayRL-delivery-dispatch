#!/bin/sh
# Default command: re-evaluate the saved model on the test seeds (printed to the logs) and serve the dashboard.
OUT=/out
[ -w "$OUT" ] || { OUT=/tmp/out; mkdir -p "$OUT"; }
export RELAYRL_OUT="$OUT"
echo "RelayRL: running the test-set evaluation in the background; results print below and go to $OUT"
(cd /app && python -m evaluation.evaluate --quick --out "$OUT" 2>&1 | tee "$OUT/evaluation.log") &
cd /app && exec streamlit run app.py
