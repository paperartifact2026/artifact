"""
Slice a .fbin file into exponentially growing subsets.
Generates: base_1000.fbin, base_2000.fbin, base_4000.fbin, ...
"""

import argparse
import struct
import os
import numpy as np


def read_fbin_header(path):
    with open(path, "rb") as f:
        npts, dim = struct.unpack("II", f.read(8))
    return npts, dim


def slice_fbin(in_path, out_dir, sizes=None, max_size=None):
    npts, dim = read_fbin_header(in_path)
    print(f"Input: {npts} vectors, dim={dim}")

    if sizes is None:
        # Generate exponential sizes: 1000, 2000, 4000, ..., up to npts
        limit = npts if max_size is None else min(npts, max_size)
        sizes = []
        s = 1000
        while s <= limit:
            sizes.append(s)
            s *= 2
        # Always include limit if not already
        if sizes and sizes[-1] != limit:
            sizes.append(limit)

    header_bytes = 8  # 2 x uint32
    bytes_per_vec = dim * 4  # float32

    for size in sizes:
        if size > npts:
            print(f"Skipping size={size} (exceeds npts={npts})")
            continue

        out_path = os.path.join(out_dir, f"base_{size}.fbin")
        if os.path.exists(out_path):
            print(f"  {out_path} already exists, skipping")
            continue

        print(f"  Slicing {size} vectors -> {out_path}")
        with open(in_path, "rb") as fin, open(out_path, "wb") as fout:
            # Skip input header
            fin.read(header_bytes)
            # Write output header
            fout.write(struct.pack("II", size, dim))
            # Copy vectors in chunks
            total = size * bytes_per_vec
            chunk = 64 * 1024 * 1024  # 64MB
            remaining = total
            while remaining > 0:
                to_read = min(remaining, chunk)
                data = fin.read(to_read)
                fout.write(data)
                remaining -= to_read

    print(f"Done. Generated {len(sizes)} slices.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--in_path", required=True, help="Input .fbin file")
    parser.add_argument("--out_path", required=True, help="Output directory")
    parser.add_argument("--sizes", nargs="*", type=int, default=None,
                        help="Explicit slice sizes (default: exponential 1000,2000,4000,...)")
    parser.add_argument("--max_size", type=int, default=None,
                        help="Maximum slice size (only used with default exponential sizes)")
    args = parser.parse_args()

    os.makedirs(args.out_path, exist_ok=True)
    slice_fbin(args.in_path, args.out_path, args.sizes, args.max_size)
