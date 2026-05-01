cmake_minimum_required(VERSION 3.15)
project(fibi)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(OpenMP REQUIRED)
find_package(Boost COMPONENTS program_options filesystem)

set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -mavx2 -mfma -msse2 -ftree-vectorize -fopenmp -funroll-loops -DUSE_AVX2 -Wno-unused-result")
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()
set(CMAKE_CXX_FLAGS_RELEASE "-Ofast -DNDEBUG")

# ---- UNG ----
get_filename_component(REPO_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../../.." ABSOLUTE)
set(UNG_DIR "${REPO_ROOT}/in-mem/UNG")
include_directories(${UNG_DIR}/codes/include ${UNG_DIR}/codes)

find_library(ANNS_LIB ANNS PATHS "${UNG_DIR}/build/src" NO_DEFAULT_PATH)
find_library(VAMANA_LIB Vamana PATHS "${UNG_DIR}/build/vamana" NO_DEFAULT_PATH)

# ---- DiskANN ----
set(DISKANN_DIR "${REPO_ROOT}/in-mem/DiskANN")
include_directories(${DISKANN_DIR}/include)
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

# ---- FIBI core ----
include_directories(${CMAKE_CURRENT_SOURCE_DIR}/include)
add_library(fibi_core STATIC
    src/fibi_apriori.cpp
    src/fibi_subset_extract.cpp
    src/fibi_label_expand.cpp
    src/fibi_il_scan.cpp
    src/fibi_classifier.cpp
)
target_link_libraries(fibi_core PUBLIC OpenMP::OpenMP_CXX)

# ---- Apps that don't depend on UNG/DiskANN ----
add_executable(fibi_profile apps/fibi_profile.cpp)
target_link_libraries(fibi_profile PRIVATE fibi_core)

add_executable(fibi_extract_subset apps/fibi_extract_subset.cpp)
target_link_libraries(fibi_extract_subset PRIVATE fibi_core)

add_executable(fibi_expand_labels apps/fibi_expand_labels.cpp)
target_link_libraries(fibi_expand_labels PRIVATE fibi_core)

add_executable(fibi_build_il apps/fibi_build_il.cpp)
target_link_libraries(fibi_build_il PRIVATE fibi_core)

# ---- Utils (standalone, no fibi_core dependency) ----
add_executable(lssg_size_predictor utils/lssg_size_predictor.cpp)
target_link_libraries(lssg_size_predictor PRIVATE OpenMP::OpenMP_CXX)

# ---- Apps that need UNG ----
if(ANNS_LIB AND VAMANA_LIB)
    add_executable(fibi_build_ung apps/fibi_build_ung.cpp)
    target_link_libraries(fibi_build_ung PRIVATE
        fibi_core
        ${ANNS_LIB} ${VAMANA_LIB}
        OpenMP::OpenMP_CXX
        Boost::filesystem
        Boost::program_options)
else()
    message(WARNING "UNG libraries not found — fibi_build_ung will not be built")
endif()

# ---- Unified search needs UNG + DiskANN ----
if(ANNS_LIB AND VAMANA_LIB AND DISKANN_LIB)
    add_executable(fibi_search apps/fibi_search.cpp)
    target_link_libraries(fibi_search PRIVATE
        fibi_core
        ${ANNS_LIB} ${VAMANA_LIB}
        ${DISKANN_LIB}
        ${MKL_LIBS}
        -ltcmalloc
        OpenMP::OpenMP_CXX
        Boost::filesystem)
else()
    message(WARNING "UNG or DiskANN libraries not found — fibi_search will not be built")
endif()
