#!/bin/bash
# Build storage FIBI: vendored liburing, then CMake project.
set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
LIBURING_DIR="$SCRIPT_DIR/third_party/liburing"
BUILD_DIR="$SCRIPT_DIR/build"

# ---- 1. Build liburing if not already built ----
if [ ! -f "$LIBURING_DIR/src/liburing.a" ]; then
    echo "[1/2] Building vendored liburing..."
    pushd "$LIBURING_DIR" > /dev/null
    ./configure
    make -j$(nproc) -C src
    popd > /dev/null
else
    echo "[1/2] liburing already built, skipping"
fi

# ---- 2. CMake build ----
echo "[2/2] CMake build..."
mkdir -p "$BUILD_DIR"
cd "$BUILD_DIR"
cmake -DCMAKE_BUILD_TYPE=Release ..
make -j$(nproc)

echo ""
echo "Done. Binaries in $BUILD_DIR/"
ls "$BUILD_DIR/" | grep -E "^fibi_" || true
