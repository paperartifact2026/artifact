#!/bin/bash
# storage FIBI search dispatcher.
# All artifacts (PQ, LSSG SSD, classifier files) live under
# /datasets/anns/<dataset>/fibi/.
set -e

export LD_LIBRARY_PATH=/usr/lib/x86_64-linux-gnu:$LD_LIBRARY_PATH

DATASET=""
NUM_LABELS=""
LT=""
THREADS=32
K=10
LSEARCH="50,100,200,400,800"
USE_UNG=0           # v1 storage FIBI only supports use_ung=0
SCENARIO="containment"
CACHE=1
BEAM_WIDTH=32
RERANK_R=40            # default; override with -rr / --rerank_r
CACHE_MAX_BYTES=""     # empty = use FIBI default (0 = unbounded)
EVICTION_POLICY=""     # empty = use FIBI default (none)
FLUSH_INTERVAL=""      # empty = use FIBI default (5000); only meaningful for ep=flush

while [[ $# -gt 0 ]]; do
    case $1 in
        -d) DATASET="$2"; shift 2;;
        -l) NUM_LABELS="$2"; shift 2;;
        -lt) LT="$2"; shift 2;;
        -t) THREADS="$2"; shift 2;;
        -K) K="$2"; shift 2;;
        -L) LSEARCH="$2"; shift 2;;
        -use_ung) USE_UNG="$2"; shift 2;;
        -s) SCENARIO="$2"; shift 2;;
        -cache) CACHE="$2"; shift 2;;
        -bw) BEAM_WIDTH="$2"; shift 2;;
        -rr|--rerank_r) RERANK_R="$2"; shift 2;;
        -cb|--cache_max_bytes) CACHE_MAX_BYTES="$2"; shift 2;;
        -ep|--eviction_policy) EVICTION_POLICY="$2"; shift 2;;
        -fi|--flush_interval) FLUSH_INTERVAL="$2"; shift 2;;
        *) echo "Usage: $0 -d <dataset> -l <num_labels> -lt <lt> [-s containment|overlap] [-cache 0|1|2|3] [-t threads] [-K 10] [-L \"50,100,200\"] [-use_ung 0] [-bw 32] [-rr 40] [-cb <bytes>] [-ep none|random|lru|flush] [-fi <queries>]"; exit 1;;
    esac
done

if [[ -z "$DATASET" || -z "$NUM_LABELS" || -z "$LT" ]]; then
    echo "Missing required args"; exit 1
fi
if [[ "$SCENARIO" != "containment" && "$SCENARIO" != "overlap" ]]; then
    echo "Error: -s must be 'containment' or 'overlap'"; exit 1
fi
if [[ "$CACHE" != "0" && "$CACHE" != "1" && "$CACHE" != "2" && "$CACHE" != "3" ]]; then
    echo "Error: -cache must be 0, 1, 2, or 3"; exit 1
fi
if [[ "$USE_UNG" != "0" ]]; then
    echo "Error: storage FIBI v1 only supports -use_ung 0"; exit 1
fi

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
STORAGE_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
BUILD_DIR="$STORAGE_DIR/build"

DATASET_DIR="/datasets/anns/$DATASET"
FIBI_DIR="/datasets/anns/_tmp/$DATASET/fibi"

BASE_BIN="$DATASET_DIR/base.fbin"
QUERY_BIN="${QUERY_BIN_OVERRIDE:-$DATASET_DIR/query.fbin}"
BASE_LABEL="/datasets/anns/_filter/$DATASET/zipf_${NUM_LABELS}_base.txt"
QUERY_LABEL="${QUERY_LABEL_OVERRIDE:-/datasets/anns/_filter/$DATASET/zipf_${NUM_LABELS}_${SCENARIO}_query.txt}"
GT_FILE="${GT_FILE_OVERRIDE:-/datasets/anns/_filter/$DATASET/zipf_${NUM_LABELS}_${SCENARIO}_gt.bin}"

PQ_PIVOTS="$FIBI_DIR/pq_pq_pivots.bin"
PQ_CODES="$FIBI_DIR/pq_pq_compressed.bin"
LSSG_DIR="$FIBI_DIR/lssg_ssd"
REMAP_TABLE="$FIBI_DIR/remap_table.csv"
FREQUENT_SETS="$FIBI_DIR/frequent_sets.csv"
INVERTED_LISTS="$FIBI_DIR/inverted_lists.bin"

for f in "$BASE_BIN" "$QUERY_BIN" "$BASE_LABEL" "$QUERY_LABEL" "$GT_FILE" \
         "$PQ_PIVOTS" "$PQ_CODES" "$LSSG_DIR/meta.txt" \
         "$REMAP_TABLE" "$FREQUENT_SETS" "$INVERTED_LISTS"; do
    if [ ! -f "$f" ] && [ ! -d "$f" ]; then
        echo "Error: missing file $f"
        exit 1
    fi
done

# In profile mode, redirect ALL outputs (result CSV, memory file) to the same
# directory as PROFILE_CSV so the canonical FIBI _result/ tree is never
# touched. Default behavior (no PROFILE) writes to FIBI _result/ as before.
PROFILE_ARGS=""
if [[ "${PROFILE:-0}" == "1" ]]; then
    if [[ -z "${PROFILE_CSV:-}" ]]; then
        echo "Error: PROFILE=1 set but PROFILE_CSV is empty" >&2
        exit 1
    fi
    RESULT_DIR="$(dirname "$PROFILE_CSV")"
    mkdir -p "$RESULT_DIR"
    PROFILE_ARGS+=" --profile 1 --profile_csv $PROFILE_CSV"
else
    RESULT_DIR="$STORAGE_DIR/_result/$DATASET"
    mkdir -p "$RESULT_DIR"
fi
RESULT_CSV="$RESULT_DIR/storage_search_${SCENARIO}_use_ung${USE_UNG}_cache${CACHE}.csv"
MEMORY_FILE="$RESULT_DIR/memory.txt"
export OMP_NUM_THREADS=$THREADS

if [[ -n "${MAX_QUERIES:-}" ]]; then
    PROFILE_ARGS+=" --max_queries $MAX_QUERIES"
fi

# Eviction args: appended only if user passed -cb / -ep. Empty = absent =
# FIBI binary uses its default (cache_max_bytes=0, eviction_policy=none).
EVICT_ARGS=()
if [[ -n "$CACHE_MAX_BYTES" ]]; then
    EVICT_ARGS+=(--cache_max_bytes "$CACHE_MAX_BYTES")
fi
if [[ -n "$EVICTION_POLICY" ]]; then
    EVICT_ARGS+=(--eviction_policy "$EVICTION_POLICY")
fi
if [[ -n "$FLUSH_INTERVAL" ]]; then
    EVICT_ARGS+=(--flush_interval "$FLUSH_INTERVAL")
fi

if (( ${#EVICT_ARGS[@]} > 0 )); then
    echo "=== Storage FIBI Search (scenario=$SCENARIO use_ung=$USE_UNG cache=$CACHE R=$RERANK_R cb=${CACHE_MAX_BYTES:-0} ep=${EVICTION_POLICY:-none} fi=${FLUSH_INTERVAL:-default}) ==="
else
    echo "=== Storage FIBI Search (scenario=$SCENARIO use_ung=$USE_UNG cache=$CACHE R=$RERANK_R) ==="
fi

"$BUILD_DIR/fibi_search_storage" \
    --base_bin_file "$BASE_BIN" \
    --base_label_file "$BASE_LABEL" \
    --query_bin_file "$QUERY_BIN" \
    --query_label_file "$QUERY_LABEL" \
    --gt_file "$GT_FILE" \
    --remap_table_csv "$REMAP_TABLE" \
    --frequent_sets_csv "$FREQUENT_SETS" \
    --inverted_lists "$INVERTED_LISTS" \
    --lssg_ssd_dir "$LSSG_DIR" \
    --pq_pivots "$PQ_PIVOTS" \
    --pq_compressed "$PQ_CODES" \
    --K "$K" \
    --lt "$LT" \
    --use_ung "$USE_UNG" \
    --cache "$CACHE" \
    --num_threads "$THREADS" \
    --beam_width "$BEAM_WIDTH" \
    --rerank_r "$RERANK_R" \
    --L_list "$LSEARCH" \
    --result_path "$RESULT_CSV" \
    --memory_file "$MEMORY_FILE" \
    --scenario "$SCENARIO" \
    "${EVICT_ARGS[@]}" \
    $PROFILE_ARGS

echo ""
echo "Done. Results: $RESULT_CSV"
if [[ -n "${PROFILE_CSV:-}" ]]; then
    echo "Profile rows: $PROFILE_CSV"
fi
exit 0
