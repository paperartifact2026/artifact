#!/bin/bash
# FIBI SSD profile — thin wrapper around the existing storage Profiler.
# Determines the `lst` value (graph vs linear-scan crossover).
set -e

DATASET=""
PQ_BEAM_DIV=4
PQ_BF_DIV=4
TARGET_RECALL=90
BUILD_THREADS=""      # threads for GT/index/PQ build (no NUMA pinning)
PROFILE_THREADS=""    # threads for graph/scan latency profiling (NUMA-pinned if -numa given)
NUMA_NODE=""          # NUMA node for profiling commands; empty = no pinning

while [[ $# -gt 0 ]]; do
    case $1 in
        -d) DATASET="$2"; shift 2 ;;
        -pq_beam) PQ_BEAM_DIV="$2"; shift 2 ;;
        -pq_bf) PQ_BF_DIV="$2"; shift 2 ;;
        -recall) TARGET_RECALL="$2"; shift 2 ;;
        -bt) BUILD_THREADS="$2"; shift 2 ;;
        -pt) PROFILE_THREADS="$2"; shift 2 ;;
        -numa) NUMA_NODE="$2"; shift 2 ;;
        *) echo "Usage: $0 -d <dataset> [-pq_beam 4] [-pq_bf 4] [-recall 90] [-bt build_threads] [-pt profile_threads] [-numa node]"; exit 1 ;;
    esac
done

if [ -z "$DATASET" ]; then
    echo "Usage: $0 -d <dataset> [-pq_beam 4] [-pq_bf 4] [-recall 90]"
    exit 1
fi

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
FIBI_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
REPO_ROOT="$(cd "$FIBI_DIR/../.." && pwd)"
PROFILER_SH="$REPO_ROOT/_script/run_ssd_profiler.sh"

if [ ! -f "$PROFILER_SH" ]; then
    echo "Error: $PROFILER_SH not found"
    exit 1
fi

echo "Running storage Profiler for $DATASET (PQ beam=dim/$PQ_BEAM_DIV, bf=dim/$PQ_BF_DIV)..."
# Pass thread/NUMA config to the storage Profiler via env vars (additive — empty means use defaults).
[[ -n "$BUILD_THREADS"   ]] && export SSD_PROFILER_BUILD_THREADS="$BUILD_THREADS"
[[ -n "$PROFILE_THREADS" ]] && export SSD_PROFILER_PROFILE_THREADS="$PROFILE_THREADS"
[[ -n "$NUMA_NODE"       ]] && export SSD_PROFILER_NUMA_NODE="$NUMA_NODE"
bash "$PROFILER_SH" -d "$DATASET" -pq_beam "$PQ_BEAM_DIV" -pq_bf "$PQ_BF_DIV" -recall "$TARGET_RECALL"

# The Profiler emits beam.csv + bruteforce.csv at:
PROFILER_OUT_DIR="$REPO_ROOT/_results/profile_storage/$DATASET/beam${PQ_BEAM_DIV}_bf${PQ_BF_DIV}"
BEAM_CSV="$PROFILER_OUT_DIR/beam.csv"
BF_CSV="$PROFILER_OUT_DIR/bruteforce.csv"

if [ ! -f "$BEAM_CSV" ] || [ ! -f "$BF_CSV" ]; then
    echo "Error: profiler did not produce CSVs at $PROFILER_OUT_DIR"
    exit 1
fi

# Compute crossover lst by fitting bf=a*N+b and beam=c*ln(N)+d at the target recall.
RESULT_DIR="$FIBI_DIR/_result/$DATASET"
mkdir -p "$RESULT_DIR"
LST_PATH="$RESULT_DIR/lst.txt"

python3 - "$BEAM_CSV" "$BF_CSV" "$TARGET_RECALL" > "$LST_PATH" <<'PYEOF'
import sys, csv, math
import numpy as np
from scipy.optimize import brentq

beam_csv, bf_csv, target_recall = sys.argv[1], sys.argv[2], float(sys.argv[3])

def best_param_per_size(rows, recall_idx, latency_idx, target):
    by_size = {}
    for r in rows:
        size = int(r['Size'])
        recall = float(r['Recall'])
        lat = float(r[latency_idx])
        if recall < target:
            continue
        if size not in by_size or lat < by_size[size][1]:
            by_size[size] = (recall, lat)
    return sorted(by_size.items())

def load_csv(path):
    with open(path) as f:
        return list(csv.DictReader(f))

beam_rows = load_csv(beam_csv)
bf_rows = load_csv(bf_csv)

beam = best_param_per_size(beam_rows, 'Recall', 'AvgLatencyUs', target_recall)
bf = best_param_per_size(bf_rows, 'Recall', 'AvgLatencyUs', target_recall)

if len(beam) < 2 or len(bf) < 2:
    sys.stderr.write("Not enough data points to fit curves\n")
    sys.exit(1)

beam_x = np.array([s for s, _ in beam], dtype=float)
beam_y = np.array([l for _, (_, l) in beam], dtype=float)
bf_x = np.array([s for s, _ in bf], dtype=float)
bf_y = np.array([l for _, (_, l) in bf], dtype=float)

# beam ≈ c*ln(N) + d
c, d = np.polyfit(np.log(beam_x), beam_y, 1)
# bf ≈ a*N + b
a, b = np.polyfit(bf_x, bf_y, 1)

def f(x):
    return (a*x + b) - (c*math.log(x) + d)

# Search for crossover in plausible range
lo = max(min(beam_x.min(), bf_x.min()), 1.0)
hi = max(beam_x.max(), bf_x.max()) * 100
try:
    n_star = brentq(f, lo, hi)
except Exception as e:
    sys.stderr.write(f"crossover not found in [{lo},{hi}]: {e}\n")
    sys.exit(1)

print(int(round(n_star)))
PYEOF

LST=$(cat "$LST_PATH")
echo ""
echo "==> lst = $LST (saved to $LST_PATH)"

# ---- FIBI plot: graph vs scan latency curve with crossover marked ----
FIBI_PYTHON="$FIBI_DIR/python/plot_ssd_profile.py"
if [ -f "$FIBI_PYTHON" ]; then
    echo ""
    echo "Generating FIBI latency plot..."
    python3 "$FIBI_PYTHON" \
        --beam_csv      "$BEAM_CSV" \
        --bf_csv        "$BF_CSV" \
        --output_dir    "$RESULT_DIR" \
        --dataset       "$DATASET" \
        --target_recall "$TARGET_RECALL" \
        --bf_limit      32000
else
    echo "Warning: $FIBI_PYTHON not found, skipping FIBI plot."
fi
