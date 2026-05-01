#!/bin/bash
# Build in-memory FIBI: configures CMake project under codes/ and runs make.
# Apps that depend on UNG / DiskANN libraries (which are not vendored in this
# artifact) are skipped automatically with a warning at configure time.
set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
BUILD_DIR="$SCRIPT_DIR/build"

mkdir -p "$BUILD_DIR"
cd "$BUILD_DIR"

# Clean stale cmake cache if it points to a different source directory.
if [ -f CMakeCache.txt ]; then
    CACHED_SRC=$(grep 'CMAKE_HOME_DIRECTORY' CMakeCache.txt 2>/dev/null | cut -d= -f2)
    if [ -n "$CACHED_SRC" ] && [ "$CACHED_SRC" != "$SCRIPT_DIR/codes" ]; then
        echo "Stale CMakeCache.txt detected, cleaning..."
        rm -rf CMakeCache.txt CMakeFiles
    fi
fi

cmake -DCMAKE_BUILD_TYPE=Release ../codes
make -j$(nproc)

echo ""
echo "Done. Binaries in $BUILD_DIR/"
ls "$BUILD_DIR/" | grep -E "^(fibi_|lssg_)" || true
