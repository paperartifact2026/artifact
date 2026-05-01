cmake_minimum_required(VERSION 3.15)
project(fibi_storage)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(OpenMP REQUIRED)
find_package(Boost COMPONENTS program_options filesystem)

set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -mavx2 -mfma -msse2 -ftree-vectorize -fopenmp -funroll-loops -DUSE_AVX2 -Wno-unused-result")
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()
set(CMAKE_CXX_FLAGS_RELEASE "-Ofast -DNDEBUG")

# ---------------------------------------------------------------------------
# External libs (UNG, DiskANN, MKL) — only used by build-time tools.
# Storage FIBI search (fibi_search_storage) does NOT link against DiskANN.
# ---------------------------------------------------------------------------
get_filename_component(REPO_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../.." ABSOLUTE)
set(UNG_DIR     "${REPO_ROOT}/in-mem/UNG")
set(DISKANN_DIR "${REPO_ROOT}/in-mem/DiskANN")

include_directories(${UNG_DIR}/codes/include ${UNG_DIR}/codes)
include_directories(${DISKANN_DIR}/include)

find_library(ANNS_LIB    ANNS    PATHS "${UNG_DIR}/build/src"    NO_DEFAULT_PATH)
find_library(VAMANA_LIB  Vamana  PATHS "${UNG_DIR}/build/vamana" NO_DEFAULT_PATH)
find_library(DISKANN_LIB diskann_s PATHS "${DISKANN_DIR}/build/src" NO_DEFAULT_PATH)

# Intel MKL (DiskANN dependency)
set(MKL_ROOT "/opt/intel/oneapi/mkl/latest")
include_directories(${MKL_ROOT}/include)
set(MKL_LIBS
    ${MKL_ROOT}/lib/intel64/libmkl_intel_ilp64.so
    ${MKL_ROOT}/lib/intel64/libmkl_intel_thread.so
    ${MKL_ROOT}/lib/intel64/libmkl_core.so
    -liomp5 -lpthread -lm -ldl
)
add_compile_definitions(MKL_ILP64)

# ---------------------------------------------------------------------------
# Vendored liburing
# build.sh runs `./configure && make -C src` in third_party/liburing first,
# producing third_party/liburing/src/liburing.a. We just point at it.
# ---------------------------------------------------------------------------
set(LIBURING_DIR "${CMAKE_CURRENT_SOURCE_DIR}/third_party/liburing")
include_directories(${LIBURING_DIR}/src/include)

# Vendored tsl::robin_set / robin_map (header-only).
include_directories(${CMAKE_CURRENT_SOURCE_DIR}/third_party)
set(LIBURING_LIB "${LIBURING_DIR}/src/liburing.a")
if(NOT EXISTS ${LIBURING_LIB})
    message(WARNING "Vendored liburing not built yet — run build.sh which does this first")
endif()

# ---------------------------------------------------------------------------
# fibi_core: classifier + IL store + subset extract (copied from in-mem)
# ---------------------------------------------------------------------------
include_directories(${CMAKE_CURRENT_SOURCE_DIR}/codes/include)

add_library(fibi_core_storage STATIC
    codes/src/fibi_classifier.cpp
    codes/src/fibi_il_scan.cpp
    codes/src/fibi_subset_extract.cpp
)
target_link_libraries(fibi_core_storage PUBLIC OpenMP::OpenMP_CXX)

# ---------------------------------------------------------------------------
# Storage runtime modules: aligned reader, PQ store, LSSG SSD reader, rerank
# ---------------------------------------------------------------------------
add_library(fibi_storage_rt STATIC
    codes/src/fibi_aligned_reader.cpp
    codes/src/fibi_pq_store.cpp
    codes/src/fibi_lssg_ssd.cpp
    codes/src/fibi_rerank.cpp
)
target_link_libraries(fibi_storage_rt PUBLIC
    fibi_core_storage
    OpenMP::OpenMP_CXX
    ${LIBURING_LIB}
)

# ---------------------------------------------------------------------------
# Build-time tools: need DiskANN for per-label sub-graph builds and PQ.
# ---------------------------------------------------------------------------
# fibi_build_lssg_ssd: reads the prebuilt stitched index + labels + medoids.
# No DiskANN dependency — just file I/O + OpenMP.
add_executable(fibi_build_lssg_ssd codes/apps/fibi_build_lssg_ssd.cpp)
target_link_libraries(fibi_build_lssg_ssd PRIVATE
    fibi_storage_rt
    OpenMP::OpenMP_CXX)

# fibi_build_pq: still needs DiskANN for PQ pivot generation.
if(DISKANN_LIB)
    add_executable(fibi_build_pq codes/apps/fibi_build_pq.cpp)
    target_link_libraries(fibi_build_pq PRIVATE
        ${DISKANN_LIB}
        ${MKL_LIBS}
        -ltcmalloc
        OpenMP::OpenMP_CXX
        Boost::filesystem)
else()
    message(WARNING "DiskANN library not found — fibi_build_pq will not be built")
endif()

# ---------------------------------------------------------------------------
# Search dispatcher: NO DiskANN dependency.
# ---------------------------------------------------------------------------
add_executable(fibi_search_storage codes/apps/fibi_search_storage.cpp)
target_link_libraries(fibi_search_storage PRIVATE
    fibi_storage_rt
    OpenMP::OpenMP_CXX
)
