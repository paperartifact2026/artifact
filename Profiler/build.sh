#!/bin/bash
set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR"

# Build liburing if not already built
if [ ! -f third_party/liburing/src/liburing.a ]; then
    echo "Building liburing..."
    cd third_party/liburing
    make library -j
    cd "$SCRIPT_DIR"
else
    echo "liburing already built, skipping."
fi

# Build main project
echo "Building Profiler binaries..."
mkdir -p build
cd build

# Clean stale cmake cache if it points to a different source directory
if [ -f CMakeCache.txt ]; then
    CACHED_SRC=$(grep 'CMAKE_HOME_DIRECTORY' CMakeCache.txt 2>/dev/null | cut -d= -f2)
    if [ -n "$CACHED_SRC" ] && [ "$CACHED_SRC" != "$SCRIPT_DIR" ]; then
        echo "Stale CMakeCache.txt detected, cleaning..."
        rm -rf CMakeCache.txt CMakeFiles
    fi
fi

# Optional extra include path for Eigen3 (e.g. a conda env). Set EIGEN3_INCLUDE
# to point at the directory containing the `Eigen/` headers if the system
# install is not on the default search path.
EXTRA_CXX_FLAGS=""
if [ -n "$EIGEN3_INCLUDE" ]; then
    EXTRA_CXX_FLAGS="-I${EIGEN3_INCLUDE}"
fi
cmake -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_FLAGS="${EXTRA_CXX_FLAGS}" ..
make -j
cd "$SCRIPT_DIR"

echo "Build complete!"
