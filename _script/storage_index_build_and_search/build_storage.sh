#!/bin/bash
# Driver for the two storage builders:
#   1. fibi_build_pq           — generates pq_pivots.bin + pq_compressed.bin
#   2. fibi_build_lssg_ssd     — converts the prebuilt stitched LSSG into SSD slice format
#
# Reads the in-mem FIBI artifacts at in-mem/FIBI/_result/<dataset>/ and writes
# all storage artifacts under /datasets/anns/<dataset>/fibi/.
set -e

export LD_LIBRARY_PATH=/usr/lib/x86_64-linux-gnu:$LD_LIBRARY_PATH

DATASET=""
NUM_LABELS=""
THREADS=64
OUT_DEGREE=16

while [[ $# -gt 0 ]]; do
    case $1 in
        -d) DATASET="$2"; shift 2;;
        -l) NUM_LABELS="$2"; shift 2;;
        -t) THREADS="$2"; shift 2;;
        -od) OUT_DEGREE="$2"; shift 2;;
        *) echo "Usage: $0 -d <dataset> -l <num_labels> [-t threads] [-od out_degree]"; exit 1;;
    esac
done

if [[ -z "$DATASET" || -z "$NUM_LABELS" ]]; then
    echo "Missing required args"
    exit 1
fi

export OMP_NUM_THREADS="$THREADS"

fmt_secs() {
    local s=$1
    printf '%dh %02dm %02ds (%ds)' $((s/3600)) $(((s%3600)/60)) $((s%60)) "$s"
}

TOTAL_START=$SECONDS

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
STORAGE_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
BUILD_DIR="$STORAGE_DIR/build"
INMEM_RESULT_DIR="$STORAGE_DIR/../../in-mem/FIBI/_result/$DATASET"

DATASET_DIR="/datasets/anns/$DATASET"
BASE_BIN="$DATASET_DIR/base.fbin"
FIBI_DIR="/datasets/anns/_tmp/$DATASET/fibi"

if [ ! -f "$BASE_BIN" ]; then
    echo "Error: $BASE_BIN not found"
    exit 1
fi
if [ ! -d "$INMEM_RESULT_DIR" ]; then
    echo "Error: $INMEM_RESULT_DIR not found — run in-mem FIBI build first"
    exit 1
fi

mkdir -p "$FIBI_DIR"

# ---- 0. Copy in-mem FIBI artifacts ----
echo "[0/3] Copying in-mem FIBI artifacts to $FIBI_DIR..."
T0_START=$SECONDS
for f in remap_table.csv frequent_sets.csv inverted_lists.bin expanded_labels.txt; do
    if [ ! -f "$FIBI_DIR/$f" ]; then
        if [ -f "$INMEM_RESULT_DIR/$f" ]; then
            cp "$INMEM_RESULT_DIR/$f" "$FIBI_DIR/$f"
            echo "  copied $f"
        else
            echo "  WARNING: $INMEM_RESULT_DIR/$f not found, skipping"
        fi
    else
        echo "  $f already exists, skipping"
    fi
done
T0_ELAPSED=$((SECONDS - T0_START))
echo "[0/3] copy phase took $(fmt_secs $T0_ELAPSED)"

# ---- 1. PQ ----
PQ_PREFIX="$FIBI_DIR/pq"
T1_START=$SECONDS
T1_RAN=0
if [ ! -f "${PQ_PREFIX}_pq_pivots.bin" ] || [ ! -f "${PQ_PREFIX}_pq_compressed.bin" ]; then
    echo "[1/3] Building PQ (nc = dim/4)..."
    "$BUILD_DIR/fibi_build_pq" \
        --data_path "$BASE_BIN" \
        --output_prefix "$PQ_PREFIX"
    T1_RAN=1
else
    echo "[1/3] PQ files already exist, skipping"
fi
T1_ELAPSED=$((SECONDS - T1_START))
if [ "$T1_RAN" -eq 1 ]; then
    echo "[1/3] PQ build took $(fmt_secs $T1_ELAPSED)"
fi

# ---- 2. LSSG SSD slice format (converted from prebuilt stitched index) ----
LSSG_OUT_DIR="$FIBI_DIR/lssg_ssd"
LSSG_INDEX="$INMEM_RESULT_DIR/lssg/index"
MEDOIDS_FILE="$INMEM_RESULT_DIR/lssg/index_labels_to_medoids.txt"

if [ ! -f "$LSSG_INDEX" ]; then
    echo "Error: $LSSG_INDEX not found — run in-mem FIBI LSSG build first"
    exit 1
fi

T2_START=$SECONDS
T2_RAN=0
if [ ! -f "$LSSG_OUT_DIR/meta.txt" ]; then
    echo "[2/3] Converting stitched LSSG to SSD slice format..."
    MEDOID_ARG=""
    if [ -f "$MEDOIDS_FILE" ]; then
        MEDOID_ARG="--medoids_file $MEDOIDS_FILE"
    fi
    "$BUILD_DIR/fibi_build_lssg_ssd" \
        --lssg_index "$LSSG_INDEX" \
        --label_file "$FIBI_DIR/expanded_labels.txt" \
        $MEDOID_ARG \
        --output_dir "$LSSG_OUT_DIR" \
        --out_degree "$OUT_DEGREE" \
        -T "$THREADS"
    T2_RAN=1
else
    echo "[2/3] LSSG SSD already built, skipping"
fi
T2_ELAPSED=$((SECONDS - T2_START))
if [ "$T2_RAN" -eq 1 ]; then
    echo "[2/3] LSSG SSD conversion took $(fmt_secs $T2_ELAPSED)"
fi

TOTAL_ELAPSED=$((SECONDS - TOTAL_START))

echo ""
echo "=== Done ==="
echo "  All artifacts: $FIBI_DIR/"
ls -lh "$FIBI_DIR/"*.csv "$FIBI_DIR/"*.bin "$FIBI_DIR/"*.txt 2>/dev/null || true
echo ""
ls -lh "$LSSG_OUT_DIR/" 2>/dev/null || true
echo ""
echo "=== Build timing ==="
echo "  [0/3] copy artifacts:    $(fmt_secs $T0_ELAPSED)"
echo "  [1/3] PQ build:          $(fmt_secs $T1_ELAPSED)$([ "$T1_RAN" -eq 0 ] && echo ' (skipped)')"
echo "  [2/3] LSSG SSD convert:  $(fmt_secs $T2_ELAPSED)$([ "$T2_RAN" -eq 0 ] && echo ' (skipped)')"
echo "  total:                   $(fmt_secs $TOTAL_ELAPSED)"
