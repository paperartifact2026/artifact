#!/bin/bash
# Build (skip-if-exists) + search storage FIBI for 10M-yfcc.
# - Search skips if result CSV already exists.
# - Each search is capped at SEARCH_TIMEOUT (30m).
# - Failures in one phase don't abort the others.
#
# Usage:
#   bash run_350M-deep.sh                       # search both scenarios (default)
#   bash run_350M-deep.sh -m i                  # build only
#   bash run_350M-deep.sh -m s                  # search only (same as default)
#   bash run_350M-deep.sh -s containment        # search containment only
#   bash run_350M-deep.sh -s overlap            # search overlap only

set +e

trap 'trap - INT TERM EXIT; echo ""; echo "[interrupted] aborting wrapper"; kill 0 2>/dev/null; exit 130' INT TERM

DATASET="350M-deep"
NUM_LABELS="400000"
LT="${LT:-16}"
THREADS_BUILD="${THREADS_BUILD:-64}"
THREADS_SEARCH="${THREADS_SEARCH:-32}"
SEARCH_TIMEOUT="${SEARCH_TIMEOUT:-30m}"
USE_UNG=0
CACHE=1
LSEARCH="50,100,200,400,800"

# 350M-deep: cap LSSG slice out-degree at 8 (vs default 16) so slices.bin
# fits on /datasets — predicted ~240 GB at -od 8 vs ~480 GB at -od 16.
OUT_DEGREE=8

MODE="s"
SCENARIOS="containment overlap"
while [[ $# -gt 0 ]]; do
    case $1 in
        -m|--mode)          MODE="$2"; shift 2 ;;
        -s|-ss|--scenarios) SCENARIOS="${2//,/ }"; shift 2 ;;
        *) echo "Unknown option: $1"; exit 1 ;;
    esac
done
if [[ "$MODE" != "i" && "$MODE" != "s" ]]; then
    echo "Error: -m must be 'i' (build only) or 's' (search only)"; exit 1
fi

SCRIPT_DIR="$(cd "$(dirname "$(realpath "$0")")/.." && pwd)"
STORAGE_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
RESULTS_ROOT="$STORAGE_DIR/_result/$DATASET"
BUILD_LOGS_ROOT="$STORAGE_DIR/_build_logs"

FIBI_DIR="/datasets/anns/_tmp/$DATASET/fibi"
PQ_SENTINEL="$FIBI_DIR/pq_pq_pivots.bin"
LSSG_SENTINEL="$FIBI_DIR/lssg_ssd/meta.txt"

SUMMARY=()

# ============================================================
# BUILD PHASE
# ============================================================
if [[ "$MODE" == "i" ]]; then
    echo "============================================================"
    echo "BUILD PHASE — $DATASET (labels=$NUM_LABELS)"
    echo "============================================================"
    if [[ -f "$PQ_SENTINEL" && -f "$LSSG_SENTINEL" ]]; then
        echo "[skip-build] FIBI_storage (PQ + LSSG SSD already built)"
        SUMMARY+=("FIBI_storage/build skipped")
    else
        echo "[build] FIBI_storage"
        mkdir -p "$BUILD_LOGS_ROOT"
        logfile="$BUILD_LOGS_ROOT/${DATASET}_fibi_storage.log"
        bash "$SCRIPT_DIR/build_storage.sh" -d "$DATASET" -l "$NUM_LABELS" -t "$THREADS_BUILD" -od "$OUT_DEGREE" 2>&1 | tee "$logfile"
        rc=${PIPESTATUS[0]}
        SUMMARY+=("FIBI_storage/build rc=$rc  log=$logfile")
    fi
fi

# ============================================================
# SEARCH PHASE
# ============================================================
run_search() {
    local scenario="$1"
    local result_csv="$RESULTS_ROOT/storage_search_${scenario}_use_ung${USE_UNG}_cache${CACHE}.csv"
    local label="FIBI_storage/$scenario"
    if [[ -f "$result_csv" ]]; then
        echo "[skip] $label ($result_csv already exists)"
        SUMMARY+=("$label skipped")
        return
    fi
    echo "--- $label ---"
    timeout --foreground --kill-after=30s "$SEARCH_TIMEOUT" \
        bash "$SCRIPT_DIR/search.sh" \
            -d "$DATASET" -l "$NUM_LABELS" -lt "$LT" \
            -t "$THREADS_SEARCH" -s "$scenario" \
            -use_ung "$USE_UNG" -cache "$CACHE" \
            -L "$LSEARCH"
    local rc=$?
    if [[ $rc -eq 124 || $rc -eq 137 ]]; then
        echo "[timeout] $label exceeded $SEARCH_TIMEOUT"
        SUMMARY+=("$label TIMEOUT($SEARCH_TIMEOUT)")
    else
        SUMMARY+=("$label rc=$rc")
    fi
}

if [[ "$MODE" == "s" ]]; then
    for SS in $SCENARIOS; do
        echo ""
        echo "============================================================"
        echo "SEARCH PHASE — scenario: $SS"
        echo "============================================================"
        run_search "$SS"
    done
fi

# ============================================================
# SUMMARY
# ============================================================
echo ""
echo "============================================================"
echo "SUMMARY: $DATASET (labels=$NUM_LABELS)"
echo "============================================================"
for line in "${SUMMARY[@]}"; do
    echo "  $line"
done
echo ""
echo "Results: $RESULTS_ROOT"
