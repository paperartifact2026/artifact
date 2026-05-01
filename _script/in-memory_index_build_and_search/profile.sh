#!/bin/bash
# FIBI Apriori profile — mines ALL frequent label sets ≥ lst (no lt filter).
set -e

DATASET=""
NUM_LABELS=""
LST=""
MD=3
THREADS=$(( $(nproc) - 4 ))
(( THREADS < 1 )) && THREADS=1

while [[ $# -gt 0 ]]; do
    case $1 in
        -d) DATASET="$2"; shift 2;;
        -l) NUM_LABELS="$2"; shift 2;;
        -lst) LST="$2"; shift 2;;
        -md) MD="$2"; shift 2;;
        -t) THREADS="$2"; shift 2;;
        *) echo "Usage: $0 -d <dataset> -l <num_labels> -lst <lst> [-md 3] [-t threads]"; exit 1;;
    esac
done

if [[ -z "$DATASET" || -z "$NUM_LABELS" ]]; then
    echo "Usage: $0 -d <dataset> -l <num_labels> -lst <lst> [-md 3] [-t threads]"
    exit 1
fi

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
FIBI_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
BUILD_DIR="$FIBI_DIR/build"
RESULT_DIR="$FIBI_DIR/_result/$DATASET"
mkdir -p "$RESULT_DIR"

# If lst is not provided, try to read it from ssd_profile output
if [[ -z "$LST" ]]; then
    if [[ -f "$RESULT_DIR/lst.txt" ]]; then
        LST=$(cat "$RESULT_DIR/lst.txt")
        echo "Using lst=$LST from $RESULT_DIR/lst.txt"
    else
        echo "Error: -lst not specified and $RESULT_DIR/lst.txt not found. Run ssd_profile.sh first."
        exit 1
    fi
fi

LABEL_FILE="/datasets/anns/_filter/$DATASET/zipf_${NUM_LABELS}_base.txt"

export OMP_NUM_THREADS=$THREADS

echo "=== FIBI Apriori Profile ==="
echo "  dataset:   $DATASET"
echo "  num_labels: $NUM_LABELS"
echo "  lst:       $LST"
echo "  max_depth: $MD"
echo "  threads:   $THREADS"

"$BUILD_DIR/fibi_profile" \
    --label_file "$LABEL_FILE" \
    --num_labels "$NUM_LABELS" \
    --lst "$LST" \
    --max_depth "$MD" \
    --output_dir "$RESULT_DIR" \
    --num_threads "$THREADS"

echo ""
echo "Done. frequent_sets.csv at $RESULT_DIR/frequent_sets.csv"
