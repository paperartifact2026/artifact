#!/bin/bash
set -e
set -o pipefail
SCRIPT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
FIBI_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
RESULT_DIR="$FIBI_DIR/_result/12M-pd"

DATASET="12M-pd"
NUM_LABELS=7032

# NVMe SSDs are on NUMA node 1 on this machine.
SSD_NUMA=1

# ---- Step 1: SSD profile → determines initial lst ----
bash "$SCRIPT_DIR/ssd_profile.sh" -d "$DATASET" -bt 64 -pt 16 -numa "$SSD_NUMA"

OPTIMAL_LST=$(cat "$RESULT_DIR/lst.txt")
echo ""
echo "=== SSD profiler chose lst=$OPTIMAL_LST ==="

# ---- Step 2: Apriori profile with the SSD profiler's lst → frequent_sets_optimal.csv ----
bash "$SCRIPT_DIR/profile.sh" -d "$DATASET" -l "$NUM_LABELS" -lst "$OPTIMAL_LST" -t 64
mv "$RESULT_DIR/frequent_sets.csv" "$RESULT_DIR/frequent_sets_optimal.csv"
echo "  Saved as frequent_sets_optimal.csv"

# ---- Step 3: LSSG size predictor → shows size table ----
echo ""
"$FIBI_DIR/build/lssg_size_predictor" \
    --base_labels "/datasets/anns/_filter/$DATASET/zipf_${NUM_LABELS}_base.txt" \
    --frequent_sets "$RESULT_DIR/frequent_sets_optimal.csv" \
    --max_depth 3 \
    -T 64 \
    | tee "$RESULT_DIR/lssg_size_prediction.txt"

# ---- Step 4: PAUSE — user picks lst ----
echo ""
echo "=============================================="
echo "  SSD profiler's lst = $OPTIMAL_LST"
echo "  Review the size table above."
echo "  Press Enter to use lst=$OPTIMAL_LST,"
echo "  or type a new lst value:"
echo "=============================================="
read -r USER_LST

if [[ -z "$USER_LST" ]]; then
    USER_LST="$OPTIMAL_LST"
fi
echo "Using lst=$USER_LST"

# ---- Step 5: Produce final frequent_sets.csv ----
if [[ "$USER_LST" == "$OPTIMAL_LST" ]]; then
    echo "lst unchanged — copying frequent_sets_optimal.csv → frequent_sets.csv"
    cp "$RESULT_DIR/frequent_sets_optimal.csv" "$RESULT_DIR/frequent_sets.csv"
else
    echo "lst changed — re-running profile.sh with lst=$USER_LST"
    bash "$SCRIPT_DIR/profile.sh" -d "$DATASET" -l "$NUM_LABELS" -lst "$USER_LST" -t 64
fi

# ---- Step 6: Build ----
bash "$SCRIPT_DIR/build.sh" -d "$DATASET" -l "$NUM_LABELS" -lt 16 -bt 64 \
    2>&1 | tee "$RESULT_DIR/build.log"
# bash "$SCRIPT_DIR/search.sh" -d "$DATASET" -l "$NUM_LABELS" -lt 16 -t 32
