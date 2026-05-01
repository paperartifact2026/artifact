#!/bin/bash
# FIBI Build — UNG popular subset + LSSG + inverted lists.
set -e

export LD_LIBRARY_PATH=/usr/lib/x86_64-linux-gnu:$LD_LIBRARY_PATH

DATASET=""
NUM_LABELS=""
LT=""
MD=3
THREADS=$(( $(nproc) - 4 ))
(( THREADS < 1 )) && THREADS=1
BUILD_UNG=0  # default: skip UNG build; pass -ung 1 to build it

# UNG params
UNG_R=32
UNG_LBUILD=100
UNG_ALPHA=1.2
UNG_CROSS=6

# LSSG params
R_PER_LABEL=16

while [[ $# -gt 0 ]]; do
    case $1 in
        -d) DATASET="$2"; shift 2;;
        -l) NUM_LABELS="$2"; shift 2;;
        -lt) LT="$2"; shift 2;;
        -md) MD="$2"; shift 2;;
        -bt) THREADS="$2"; shift 2;;
        -R) UNG_R="$2"; shift 2;;
        -ung) BUILD_UNG="$2"; shift 2;;
        *) echo "Usage: $0 -d <dataset> -l <num_labels> -lt <lt> [-md 3] [-bt threads] [-R ung_R] [-ung 0|1]"; exit 1;;
    esac
done

if [[ -z "$DATASET" || -z "$NUM_LABELS" || -z "$LT" ]]; then
    echo "Usage: $0 -d <dataset> -l <num_labels> -lt <lt> [-md 3] [-bt threads]"
    exit 1
fi

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
FIBI_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
REPO_ROOT="$(cd "$FIBI_DIR/../.." && pwd)"
BUILD_DIR="$FIBI_DIR/build"
RESULT_DIR="$FIBI_DIR/_result/$DATASET"
mkdir -p "$RESULT_DIR"

DATASET_DIR="/datasets/anns/$DATASET"
BASE_BIN="$DATASET_DIR/base.fbin"
BASE_LABEL="/datasets/anns/_filter/$DATASET/zipf_${NUM_LABELS}_base.txt"

FREQ_CSV="$RESULT_DIR/frequent_sets.csv"
EXPANDED_LABELS="$RESULT_DIR/expanded_labels.txt"
REMAP_TABLE="$RESULT_DIR/remap_table.csv"
IL_FILE="$RESULT_DIR/inverted_lists.bin"
LSSG_DIR="$RESULT_DIR/lssg"
UNG_DIR="$RESULT_DIR"  # extract_subset writes id_mapping.bin and ung_subset_labels.txt here

mkdir -p "$LSSG_DIR"

export OMP_NUM_THREADS=$THREADS

if [[ ! -f "$FREQ_CSV" ]]; then
    echo "Error: $FREQ_CSV not found. Run profile.sh first."
    exit 1
fi

echo "=== FIBI Build ==="
echo "  dataset: $DATASET, lt=$LT, threads=$THREADS"

# ---- 1. UNG: extract subset + build (no .fbin copy) ----
if [[ "$BUILD_UNG" == "1" ]]; then
    if [[ ! -d "$RESULT_DIR/ung" || ! -f "$RESULT_DIR/ung/graph" ]]; then
        echo ""
        echo "[1/3] Building UNG on lt-bounded subset..."
        "$BUILD_DIR/fibi_build_ung" \
            --base_bin_file "$BASE_BIN" \
            --base_label_file "$BASE_LABEL" \
            --output_dir "$UNG_DIR" \
            --lt "$LT" \
            --max_degree "$UNG_R" \
            --Lbuild "$UNG_LBUILD" \
            --alpha "$UNG_ALPHA" \
            --num_cross_edges "$UNG_CROSS" \
            --num_threads "$THREADS"
    else
        echo "[1/3] UNG already built, skipping"
    fi
else
    echo "[1/3] UNG build bypassed (pass -ung 1 to build)"
fi

# ---- 2. Label expansion + LSSG ----
if [[ ! -f "$EXPANDED_LABELS" ]]; then
    echo ""
    echo "[2a/3] Expanding labels..."
    "$BUILD_DIR/fibi_expand_labels" \
        --base_label_file "$BASE_LABEL" \
        --frequent_sets_csv "$FREQ_CSV" \
        --output_label_file "$EXPANDED_LABELS" \
        --output_remap_csv "$REMAP_TABLE" \
        --num_labels "$NUM_LABELS" \
        --max_depth "$MD" \
        --num_threads "$THREADS"
else
    echo "[2a/3] expanded_labels.txt already exists"
fi

if [[ ! -f "$LSSG_DIR/index_labels.txt" ]]; then
    echo ""
    echo "[2b/3] Building LSSG (variable-degree stitched, --no_cap)..."
    "$REPO_ROOT/in-mem/DiskANN/build/apps/build_stitched_variable_degree" \
        --data_path "$BASE_BIN" \
        --label_file "$EXPANDED_LABELS" \
        --index_path_prefix "$LSSG_DIR/index" \
        --R_per_label "$R_PER_LABEL" \
        --alpha "$UNG_ALPHA" \
        --no_cap \
        -T "$THREADS"
else
    echo "[2b/3] LSSG already built, skipping"
fi

# ---- 3. Inverted lists ----
# Max label = num_labels + (number of multi-label remap IDs). Read from remap_table.
MAX_REMAPPED=$NUM_LABELS
if [[ -f "$REMAP_TABLE" ]]; then
    MAX_FROM_REMAP=$(awk -F',' 'NR>1 {if($2>m) m=$2} END {print m}' "$REMAP_TABLE")
    if [[ -n "$MAX_FROM_REMAP" ]]; then MAX_REMAPPED=$MAX_FROM_REMAP; fi
fi

if [[ ! -f "$IL_FILE" ]]; then
    echo ""
    echo "[3/3] Building inverted lists (max_label=$NUM_LABELS)..."
    "$BUILD_DIR/fibi_build_il" \
        --base_label_file "$BASE_LABEL" \
        --max_label "$NUM_LABELS" \
        --output_path "$IL_FILE"
else
    echo "[3/3] Inverted lists already built, skipping"
fi

echo ""
echo "=== FIBI Build complete ==="
echo "  UNG:  $RESULT_DIR/ung/"
echo "  LSSG: $LSSG_DIR/"
echo "  IL:   $IL_FILE"
