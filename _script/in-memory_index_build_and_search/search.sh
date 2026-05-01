#!/bin/bash
# FIBI Unified Search — dispatches each query to UNG / LSSG / IL based on Group A/B/C.
set -e

export LD_LIBRARY_PATH=/usr/lib/x86_64-linux-gnu:$LD_LIBRARY_PATH

DATASET=""
NUM_LABELS=""
LT=""
MD=3
THREADS=32
K=10
LSEARCH="50,100,200,400,800"
USE_UNG=1
SCENARIO="containment"
CACHE=1

while [[ $# -gt 0 ]]; do
    case $1 in
        -d) DATASET="$2"; shift 2;;
        -l) NUM_LABELS="$2"; shift 2;;
        -lt) LT="$2"; shift 2;;
        -md) MD="$2"; shift 2;;
        -t) THREADS="$2"; shift 2;;
        -K) K="$2"; shift 2;;
        -L) LSEARCH="$2"; shift 2;;
        -use_ung) USE_UNG="$2"; shift 2;;
        -s) SCENARIO="$2"; shift 2;;
        -cache) CACHE="$2"; shift 2;;
        *) echo "Usage: $0 -d <dataset> -l <num_labels> -lt <lt> [-s containment|overlap] [-cache 0|1] [-md 3] [-t threads] [-K 10] [-L \"50,100,200\"] [-use_ung 0|1]"; exit 1;;
    esac
done

if [[ -z "$DATASET" || -z "$NUM_LABELS" || -z "$LT" ]]; then
    echo "Missing required args"; exit 1
fi
if [[ "$SCENARIO" != "containment" && "$SCENARIO" != "overlap" ]]; then
    echo "Error: -s must be 'containment' or 'overlap', got '$SCENARIO'"
    exit 1
fi
if [[ "$CACHE" != "0" && "$CACHE" != "1" ]]; then
    echo "Error: -cache must be '0' or '1', got '$CACHE'"
    exit 1
fi

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
FIBI_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
BUILD_DIR="$FIBI_DIR/build"
RESULT_DIR="$FIBI_DIR/_result/$DATASET"

DATASET_DIR="/datasets/anns/$DATASET"
BASE_BIN="$DATASET_DIR/base.fbin"
QUERY_BIN="$DATASET_DIR/query.fbin"
BASE_LABEL="/datasets/anns/_filter/$DATASET/zipf_${NUM_LABELS}_base.txt"
QUERY_LABEL="/datasets/anns/_filter/$DATASET/zipf_${NUM_LABELS}_${SCENARIO}_query.txt"
GT_FILE="/datasets/anns/_filter/$DATASET/zipf_${NUM_LABELS}_${SCENARIO}_gt.bin"

if [[ ! -f "$QUERY_LABEL" || ! -f "$GT_FILE" ]]; then
    echo "Error: missing scenario files for '$SCENARIO':"
    [[ ! -f "$QUERY_LABEL" ]] && echo "  $QUERY_LABEL"
    [[ ! -f "$GT_FILE"    ]] && echo "  $GT_FILE"
    echo "Generate them once with UNG's compute_groundtruth tool, e.g.:"
    echo "  $FIBI_DIR/../UNG/build/tools/compute_groundtruth ... --scenario $SCENARIO"
    exit 1
fi

LSSG_INDEX="$RESULT_DIR/lssg/index"
RESULT_CSV="$RESULT_DIR/search_${SCENARIO}_use_ung${USE_UNG}_cache${CACHE}.csv"

export OMP_NUM_THREADS=$THREADS

echo "=== FIBI Unified Search (scenario=$SCENARIO use_ung=$USE_UNG cache=$CACHE) ==="

"$BUILD_DIR/fibi_search" \
    --base_bin_file "$BASE_BIN" \
    --base_label_file "$BASE_LABEL" \
    --query_bin_file "$QUERY_BIN" \
    --query_label_file "$QUERY_LABEL" \
    --gt_file "$GT_FILE" \
    --ung_dir "$RESULT_DIR" \
    --lssg_index_path "$LSSG_INDEX" \
    --remap_table_csv "$RESULT_DIR/remap_table.csv" \
    --frequent_sets_csv "$RESULT_DIR/frequent_sets.csv" \
    --inverted_lists "$RESULT_DIR/inverted_lists.bin" \
    --K "$K" \
    --lt "$LT" \
    --use_ung "$USE_UNG" \
    --num_threads "$THREADS" \
    --L_list "$LSEARCH" \
    --result_path "$RESULT_CSV" \
    --scenario "$SCENARIO" \
    --cache "$CACHE"

echo ""
echo "Done. Results: $RESULT_CSV"
