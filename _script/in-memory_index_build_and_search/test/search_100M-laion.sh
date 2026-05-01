#!/bin/bash
set -e
SCRIPT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
FIBI_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
RESULT_DIR="$FIBI_DIR/_result_search/100M-laion"
mkdir -p "$RESULT_DIR"

DATASET="100M-laion"
NUM_LABELS=300989
LT=16

for SCENARIO in containment overlap; do
    echo "=== Searching $DATASET $SCENARIO ==="
    bash "$SCRIPT_DIR/search.sh" \
        -d "$DATASET" -l "$NUM_LABELS" -lt "$LT" \
        -t 32 -s "$SCENARIO" -use_ung 0 -cache 1 \
        -L "50,100,200,400,800"
    # Copy result to _result_search
    SRC="$FIBI_DIR/_result/$DATASET/search_${SCENARIO}_use_ung0_cache1.csv"
    if [ -f "$SRC" ]; then
        cp "$SRC" "$RESULT_DIR/search_${SCENARIO}_use_ung0_cache1.csv"
    fi
done

echo ""
echo "Done. Results in $RESULT_DIR/"
ls "$RESULT_DIR/"*.csv 2>/dev/null
