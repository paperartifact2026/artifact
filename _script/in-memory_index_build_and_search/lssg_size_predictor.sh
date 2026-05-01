#!/bin/bash
# Predict exact LSSG SSD size for varying lst thresholds.
# Reads base label file + frequent_sets.csv, simulates the label expansion
# for each candidate lst, and reports exact slices.bin and subset_ids_RAM sizes.
set -e

DATASET=""
NUM_LABELS=""
LST=""
MD=3
THREADS=64

while [[ $# -gt 0 ]]; do
    case $1 in
        -d) DATASET="$2"; shift 2;;
        -l) NUM_LABELS="$2"; shift 2;;
        -lst) LST="$2"; shift 2;;
        -md) MD="$2"; shift 2;;
        -t) THREADS="$2"; shift 2;;
        *) echo "Usage: $0 -d <dataset> -l <num_labels> [-lst 500,1000,5000] [-md 3] [-t threads]"; exit 1;;
    esac
done

if [[ -z "$DATASET" || -z "$NUM_LABELS" ]]; then
    echo "Usage: $0 -d <dataset> -l <num_labels> [-lst 500,1000,5000] [-md 3] [-t threads]"
    exit 1
fi

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
FIBI_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
BUILD_DIR="$FIBI_DIR/build"
RESULT_DIR="$FIBI_DIR/_result/$DATASET"

BASE_LABELS="/datasets/anns/_filter/$DATASET/zipf_${NUM_LABELS}_base.txt"
FREQUENT_SETS="$RESULT_DIR/frequent_sets.csv"

if [ ! -f "$BASE_LABELS" ]; then
    echo "Error: $BASE_LABELS not found"
    exit 1
fi
if [ ! -f "$FREQUENT_SETS" ]; then
    echo "Error: $FREQUENT_SETS not found — run profile.sh first"
    exit 1
fi

LST_ARG=""
if [[ -n "$LST" ]]; then
    LST_ARG="--lst $LST"
fi

"$BUILD_DIR/lssg_size_predictor" \
    --base_labels "$BASE_LABELS" \
    --frequent_sets "$FREQUENT_SETS" \
    --max_depth "$MD" \
    -T "$THREADS" \
    $LST_ARG \
    | tee "$RESULT_DIR/lssg_size_prediction.txt"

echo ""
echo "Saved to $RESULT_DIR/lssg_size_prediction.txt"
