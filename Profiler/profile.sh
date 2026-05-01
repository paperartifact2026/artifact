
DATASET="$1"
DATADIR="${2}/../${DATASET}"
PROFILEDIR="${3}/../${DATASET}"

R=$4
LBUILD=$5
ALPHA=$6
NUM_THREADS=${SSD_PROFILER_BUILD_THREADS:-$7}
IO_WIDTH=$8
TOP_K=$9
MEM_L=${10}
MEM_SAMPLE_RATE=${11}
MEM_R=${12}
MEM_L_BUILD=${13}
DATA_TYPE=${14}
DIST_FN=${15}
NBR_TYPE=${16}
MAX_MEM_GB=${17}
MAX_SLICE_SIZE=${18:-0}
PQ_BEAM_DIV=${19:-4}
PQ_BF_DIV=${20:-4}

# All data (slices, indexes, PQ) saved under /datasets/anns/<dataset>/profile
OUTPUT_DIR="${DATADIR}/profile"
INDEX_NAME="profile_R${R}_L${LBUILD}_A${ALPHA}"

# Paths to Profiler binaries (built locally)
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROFILER_DIR="${SCRIPT_DIR}"
BUILD_DIR="${PROFILER_DIR}/build"
REPO_ROOT="$(cd "$PROFILER_DIR/../.." && pwd)"

COMPUTE_GT="${BUILD_DIR}/compute_groundtruth"
BUILD_DISK_INDEX="${BUILD_DIR}/build_disk_index"
BUILD_MEMORY_INDEX="${BUILD_DIR}/build_memory_index"
GEN_RANDOM_SLICE="${BUILD_DIR}/gen_random_slice"
SEARCH_BRUTEFORCE="${BUILD_DIR}/search_bruteforce"
SEARCH_DISK_INDEX="${BUILD_DIR}/search_disk_index"
PQ_BIN="$REPO_ROOT/in-mem/compression/PQ/binary/generate_pq"

# Helper: check if a slice size should be processed
should_process_size() {
    local size=$1
    if [ "$MAX_SLICE_SIZE" -gt 0 ] 2>/dev/null && [ "$size" -gt "$MAX_SLICE_SIZE" ]; then
        return 1
    fi
    return 0
}

# Verify required binaries exist
for BIN in "$COMPUTE_GT" "$BUILD_DISK_INDEX" "$BUILD_MEMORY_INDEX" "$GEN_RANDOM_SLICE" "$SEARCH_BRUTEFORCE" "$SEARCH_DISK_INDEX" "$PQ_BIN"; do
    if [ ! -f "$BIN" ]; then
        echo "Error: Binary not found at $BIN"
        echo "Please build first: cd $PROFILER_DIR && bash build.sh"
        exit 1
    fi
done

# Pin OMP threads for all build/GT/PQ steps to NUM_THREADS (controlled by -bt).
export OMP_NUM_THREADS=$NUM_THREADS

###################################################################################
# Create slices
echo ""
echo "Starting slicer - generating exponential slices (1000, 2000, 4000, ...)"
echo "==============================================================="
mkdir -p ${OUTPUT_DIR}
if [ "$MAX_SLICE_SIZE" -gt 0 ] 2>/dev/null; then
    python3 ${PROFILER_DIR}/python_utils/profile_slicer.py --in_path ${DATADIR}/base.fbin --out_path ${OUTPUT_DIR} --max_size ${MAX_SLICE_SIZE}
else
    python3 ${PROFILER_DIR}/python_utils/profile_slicer.py --in_path ${DATADIR}/base.fbin --out_path ${OUTPUT_DIR}
fi

echo "Done! All slices created in ${OUTPUT_DIR}"
ls ${OUTPUT_DIR}/base_*.fbin

# Copy query file
if [ ! -f "${OUTPUT_DIR}/query.fbin" ]; then
    cp ${DATADIR}/query.fbin ${OUTPUT_DIR}/query.fbin
fi

# Configuration
DATA_TYPE="float"
K=10
QUERY_FILE="${OUTPUT_DIR}/query.fbin"

# Read dimension and compute PQ chunks
FIRST_SLICE=$(ls ${OUTPUT_DIR}/base_*.fbin 2>/dev/null | head -1)
if [ -z "$FIRST_SLICE" ]; then
    echo "Error: No slice files found"
    exit 1
fi
DIM=$(python3 -c "
import struct
with open('$FIRST_SLICE', 'rb') as f:
    _, dim = struct.unpack('II', f.read(8))
    print(dim)
")
PQ_BEAM=$((DIM / PQ_BEAM_DIV))
PQ_BF=$((DIM / PQ_BF_DIV))
echo "Dimension: ${DIM}"
echo "  Beam PQ:       dim/${PQ_BEAM_DIV} = ${PQ_BEAM} chunks"
echo "  Bruteforce PQ: dim/${PQ_BF_DIV} = ${PQ_BF} chunks"

# build_disk_index uses a throwaway PQ (will be replaced)
# Use a small default so graph build is fast
BYTES_PER_NBR=32
if [ "$BYTES_PER_NBR" -gt "$DIM" ]; then
    BYTES_PER_NBR=$DIM
fi

###################################################################################
# Compute groundtruth
echo ""
echo "Computing groundtruth..."
echo "========================================="

for BASE_FILE in ${OUTPUT_DIR}/base_*.fbin; do
    SIZE=$(basename ${BASE_FILE} | sed 's/base_//;s/\.fbin//')
    should_process_size "$SIZE" || continue
    GT_FILE="${OUTPUT_DIR}/gt_${SIZE}.ibin"

    if [ -f "${GT_FILE}" ]; then
        echo "✓ GT for ${SIZE} exists, skipping"
    else
        echo "Computing GT for ${SIZE}..."
        ${COMPUTE_GT} ${DATA_TYPE} ${BASE_FILE} ${QUERY_FILE} ${K} ${GT_FILE}
    fi
done

###################################################################################
# Build disk index (graph only — PQ from build is throwaway)
echo ""
echo "Building disk indices..."
echo "========================================="

for BASE_FILE in ${OUTPUT_DIR}/base_*.fbin; do
    SIZE=$(basename ${BASE_FILE} | sed 's/base_//;s/\.fbin//')
    should_process_size "$SIZE" || continue

    INDEX_DIR="${OUTPUT_DIR}/${INDEX_NAME}/index_${SIZE}"
    mkdir -p "${INDEX_DIR}"
    INDEX_PREFIX="${INDEX_DIR}/${SIZE}"

    if [ -f "${INDEX_PREFIX}_disk.index" ]; then
        echo "✓ Disk index for ${SIZE} exists, skipping"
    else
        echo "Building disk index for ${SIZE}..."
        ${BUILD_DISK_INDEX} ${DATA_TYPE} ${BASE_FILE} ${INDEX_PREFIX} ${R} ${LBUILD} ${BYTES_PER_NBR} ${MAX_MEM_GB} ${NUM_THREADS} l2 ${NBR_TYPE}
        # Remove the throwaway PQ (will be rebuilt with correct chunks below)
        rm -f "${INDEX_PREFIX}_pq_pivots.bin" "${INDEX_PREFIX}_pq_compressed.bin"
    fi
done

###################################################################################
# Build in-memory index
echo ""
echo "Building in-memory indices..."
echo "========================================="

for BASE_FILE in ${OUTPUT_DIR}/base_*.fbin; do
    SIZE=$(basename ${BASE_FILE} | sed 's/base_//;s/\.fbin//')
    should_process_size "$SIZE" || continue

    INDEX_DIR="${OUTPUT_DIR}/${INDEX_NAME}/index_${SIZE}"
    INDEX_PREFIX="${INDEX_DIR}/${SIZE}"

    SAMPLE_PREFIX="${INDEX_DIR}/${SIZE}_SAMPLE_RATE_${MEM_SAMPLE_RATE}"
    MEM_INDEX_FILE="${INDEX_PREFIX}_mem.index"

    if [ -f "${MEM_INDEX_FILE}" ]; then
        echo "✓ Memory index for ${SIZE} exists, skipping"
    else
        echo "Building memory index for ${SIZE}..."
        if [ ! -f "${SAMPLE_PREFIX}_data.bin" ]; then
            ${GEN_RANDOM_SLICE} ${DATA_TYPE} ${BASE_FILE} ${SAMPLE_PREFIX} ${MEM_SAMPLE_RATE}
        fi
        ${BUILD_MEMORY_INDEX} ${DATA_TYPE} ${SAMPLE_PREFIX}_data.bin ${SAMPLE_PREFIX}_ids.bin ${MEM_INDEX_FILE} 0 0 ${MEM_R} ${MEM_L_BUILD} 1.2 ${NUM_THREADS} l2
    fi
done

###################################################################################
# Generate PQ files with explicit names: {size}_pq_div{N}_pq_*.bin
# Build unique divisors only (skip if beam == bf)
echo ""
echo "Generating PQ files..."
echo "========================================="

PQ_DIVS_TO_BUILD="${PQ_BEAM_DIV}"
if [ "${PQ_BF_DIV}" -ne "${PQ_BEAM_DIV}" ]; then
    PQ_DIVS_TO_BUILD="${PQ_BEAM_DIV} ${PQ_BF_DIV}"
fi

for DIV in ${PQ_DIVS_TO_BUILD}; do
    NC=$((DIM / DIV))
    echo "--- PQ div${DIV} (${NC} chunks) ---"

    for BASE_FILE in ${OUTPUT_DIR}/base_*.fbin; do
        SIZE=$(basename ${BASE_FILE} | sed 's/base_//;s/\.fbin//')
        should_process_size "$SIZE" || continue
        INDEX_DIR="${OUTPUT_DIR}/${INDEX_NAME}/index_${SIZE}"
        PQ_PREFIX="${INDEX_DIR}/${SIZE}_pq_div${DIV}"

        if [ -f "${PQ_PREFIX}_pq_compressed.bin" ]; then
            echo "  ✓ PQ div${DIV} for ${SIZE} exists, skipping"
        else
            echo "  Generating PQ div${DIV} for ${SIZE} (${NC} chunks)..."
            LD_LIBRARY_PATH=/usr/lib/x86_64-linux-gnu:$LD_LIBRARY_PATH \
            OMP_NUM_THREADS=${NUM_THREADS} "${PQ_BIN}" \
                --data_file "${BASE_FILE}" \
                --output_prefix "${PQ_PREFIX}" \
                --num_chunks "${NC}" --data_type float
        fi
    done
done

###################################################################################

#===== Search parameters =====#
L_SEARCH_BEAM="10 10 20 30 40 50 60 70 80 90 100 110 120 130 140 150 160 170 180 190 200"
L_SEARCH_BF="10 10 20 40 80 100"
ALLOWED_DEGREE=0
SEARCH_MODE=0
NUMBER_OF_PROFILE_THREADS=${SSD_PROFILER_PROFILE_THREADS:-32}
# Switch OMP threads to profile count (controlled by -pt) for latency-sensitive search.
export OMP_NUM_THREADS=$NUMBER_OF_PROFILE_THREADS
NUMBER_OF_PROFILE_QUERIES=10000
BF_THRESHOLD=6
#=============================#

# NUMA pinning for profile commands (latency-sensitive). Set SSD_PROFILER_NUMA_NODE
# to bind both CPU and memory to the SSD-close NUMA node.
NUMA_PREFIX=""
if [ -n "${SSD_PROFILER_NUMA_NODE}" ]; then
    if command -v numactl >/dev/null 2>&1; then
        NUMA_PREFIX="numactl --cpunodebind=${SSD_PROFILER_NUMA_NODE} --membind=${SSD_PROFILER_NUMA_NODE}"
        echo "Using NUMA pinning for profile commands: ${NUMA_PREFIX}"
    else
        echo "Warning: SSD_PROFILER_NUMA_NODE set but numactl not found; ignoring."
    fi
fi

###################################################################################
# Bruteforce search — load pq_div{PQ_BF_DIV}
echo ""
echo "Running bruteforce search (PQ: div${PQ_BF_DIV}=${PQ_BF} chunks)..."
echo "========================================="

SLICE_LIST=(${OUTPUT_DIR}/base_*.fbin)
SLICE_LIST_SORTED=($(printf '%s\n' "${SLICE_LIST[@]}" | sort -V))
NUM_SLICES=${#SLICE_LIST_SORTED[@]}

for ((i=0; i<BF_THRESHOLD && i<NUM_SLICES; i++)); do
    BASE_FILE="${SLICE_LIST_SORTED[$i]}"
    SIZE=$(basename ${BASE_FILE} | sed 's/base_//;s/\.fbin//')
    should_process_size "$SIZE" || continue
    GT_FILE="${OUTPUT_DIR}/gt_${SIZE}.ibin"

    INDEX_DIR="${OUTPUT_DIR}/${INDEX_NAME}/index_${SIZE}"
    INDEX_PREFIX="${INDEX_DIR}/${SIZE}"

    # Load BF PQ
    cp "${INDEX_DIR}/${SIZE}_pq_div${PQ_BF_DIV}_pq_pivots.bin" "${INDEX_PREFIX}_pq_pivots.bin"
    cp "${INDEX_DIR}/${SIZE}_pq_div${PQ_BF_DIV}_pq_compressed.bin" "${INDEX_PREFIX}_pq_compressed.bin"

    echo "Running bruteforce for ${SIZE} (PQ: div${PQ_BF_DIV}=${PQ_BF} chunks)..."
    ${NUMA_PREFIX} ${SEARCH_BRUTEFORCE} ${DATA_TYPE} ${INDEX_PREFIX} ${NUMBER_OF_PROFILE_THREADS} ${QUERY_FILE} ${GT_FILE} ${TOP_K} l2 ${NBR_TYPE} \
        ${NUMBER_OF_PROFILE_QUERIES} ${L_SEARCH_BF} \
        2>&1 | tee ${INDEX_DIR}/bruteforce_search.log

    echo ""
done

###################################################################################
# Beam search — load pq_div{PQ_BEAM_DIV}
echo ""
echo "Running beam search (PQ: div${PQ_BEAM_DIV}=${PQ_BEAM} chunks)..."
echo "========================================="

for BASE_FILE in ${OUTPUT_DIR}/base_*.fbin; do
    SIZE=$(basename ${BASE_FILE} | sed 's/base_//;s/\.fbin//')
    should_process_size "$SIZE" || continue
    GT_FILE="${OUTPUT_DIR}/gt_${SIZE}.ibin"

    INDEX_DIR="${OUTPUT_DIR}/${INDEX_NAME}/index_${SIZE}"
    INDEX_PREFIX="${INDEX_DIR}/${SIZE}"

    # Load beam PQ
    cp "${INDEX_DIR}/${SIZE}_pq_div${PQ_BEAM_DIV}_pq_pivots.bin" "${INDEX_PREFIX}_pq_pivots.bin"
    cp "${INDEX_DIR}/${SIZE}_pq_div${PQ_BEAM_DIV}_pq_compressed.bin" "${INDEX_PREFIX}_pq_compressed.bin"

    echo "Running beam search for ${SIZE} (PQ: div${PQ_BEAM_DIV}=${PQ_BEAM} chunks)..."
    ${NUMA_PREFIX} ${SEARCH_DISK_INDEX} ${DATA_TYPE} ${INDEX_PREFIX} ${NUMBER_OF_PROFILE_THREADS} ${IO_WIDTH} ${QUERY_FILE} ${GT_FILE} ${TOP_K} l2 ${NBR_TYPE} ${SEARCH_MODE} ${MEM_L} ${ALLOWED_DEGREE} ${L_SEARCH_BEAM} \
        2>&1 | tee ${INDEX_DIR}/beam_search.log

    echo ""
done

echo "========================================="
echo "Done! Profiling complete."
