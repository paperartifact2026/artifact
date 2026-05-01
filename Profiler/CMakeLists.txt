cmake_minimum_required(VERSION 3.5)
project(profiler)

set(CMAKE_STANDARD 17)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
option(USE_AIO "Use AIO instead of liburing" OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

include_directories(
	${PROJECT_SOURCE_DIR}/include
	${PROJECT_SOURCE_DIR}/include/tsl/include
)

add_compile_options(
	-fopenmp
	-fopenmp-simd
	-Wall
	-Wextra
	-Wfatal-errors
	-Wno-class-memaccess
	-Wno-unused-variable
	-Wno-unused-parameter
	-Wno-unused-but-set-variable
)
add_compile_options(-g -O3 -march=native -mtune=native -ftree-vectorize -funroll-loops -Wl,--no-as-needed)

add_definitions(
	-DNDEBUG
	-DBG_IO_THREAD
)

include_directories(
	${PROJECT_SOURCE_DIR}/third_party/liburing/src/include
)
link_directories(
	${PROJECT_SOURCE_DIR}/third_party/liburing/src
)

if(USE_AIO)
	message(STATUS "Using AIO for asynchronous I/O")
	link_libraries(aio)
	add_definitions(-DUSE_AIO)
else()
	message(STATUS "Using liburing for asynchronous I/O")
	link_libraries(uring)
endif()

link_libraries(tcmalloc)

# AVX detection
include(CheckCXXCompilerFlag)
check_cxx_compiler_flag("-mavx512f" COMPILER_SUPPORTS_AVX512F)
check_cxx_compiler_flag("-mavx2" COMPILER_SUPPORTS_AVX2)

set(CPU_SUPPORTS_AVX512 FALSE)
set(CPU_SUPPORTS_AVX2 FALSE)
try_run(
	RUN_RESULT COMPILE_RESULT
	"${CMAKE_BINARY_DIR}"
	SOURCES "${PROJECT_SOURCE_DIR}/src/apps/utils/test_cpu.cpp"
	COMPILE_OUTPUT_VARIABLE COMPILE_OUT
	RUN_OUTPUT_VARIABLE RUN_OUT
)

if(COMPILE_RESULT AND RUN_RESULT EQUAL 3)
	set(CPU_SUPPORTS_AVX512 TRUE)
	message(STATUS "CPU supports AVX512")
elseif(COMPILE_RESULT AND RUN_RESULT EQUAL 1)
	set(CPU_SUPPORTS_AVX2 TRUE)
	message(STATUS "CPU supports AVX2")
endif()

if(COMPILER_SUPPORTS_AVX512F AND CPU_SUPPORTS_AVX512)
	message(STATUS "Enabling AVX512F")
	add_definitions(-DUSE_AVX512)
elseif(COMPILER_SUPPORTS_AVX2 AND CPU_SUPPORTS_AVX2)
	message(STATUS "Enabling AVX2")
	add_definitions(-DUSE_AVX2)
endif()

# OpenMP
find_package(OpenMP REQUIRED)
set(CMAKE_C_FLAGS "${CMAKE_C_FLAGS} ${OpenMP_C_FLAGS}")
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${OpenMP_CXX_FLAGS}")

# BLAS
find_package(BLAS)
if(BLAS_FOUND)
	message(STATUS "BLAS found ${BLAS_LIBRARIES}")
	if("${BLAS_LIBRARIES}" MATCHES "mkl")
		message(STATUS "BLAS is MKL, adding mkl_rt")
		set(BLAS_LIBRARIES mkl_rt)
	endif()
	link_libraries(${BLAS_LIBRARIES})
endif()

# Library: pipeann
file(GLOB LIB_CPP src/lib/*.cpp src/lib/search/*.cpp src/lib/update/*.cpp src/lib/utils/*.cpp)
add_library(pipeann ${LIB_CPP})

# Executables: only the 6 binaries needed by profile.sh
add_executable(build_disk_index src/apps/build_disk_index.cpp)
target_link_libraries(build_disk_index pipeann)

add_executable(build_memory_index src/apps/build_memory_index.cpp)
target_link_libraries(build_memory_index pipeann)

add_executable(search_disk_index src/apps/search_disk_index.cpp)
target_link_libraries(search_disk_index pipeann)

add_executable(search_bruteforce src/apps/search_bruteforce.cpp)
target_link_libraries(search_bruteforce pipeann)

add_executable(compute_groundtruth src/apps/utils/compute_groundtruth.cpp)
target_link_libraries(compute_groundtruth pipeann)

add_executable(gen_random_slice src/apps/utils/gen_random_slice.cpp)
target_link_libraries(gen_random_slice pipeann)
