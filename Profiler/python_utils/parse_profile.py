"""
Parse FIBI_reference profile logs (beam_search.log, bruteforce_search.log)
from a profile directory and output CSVs.

Usage:
    python3 parse_profile.py --profile_dir <dir> --output_dir <dir> [--target_recall 95]

Profile directory structure expected:
    profile_dir/
        index_1000/
            beam_search.log
            bruteforce_search.log
        index_2000/
            beam_search.log
            ...
"""

import argparse
import os
import re
import csv


def parse_beam_log(log_path, size):
    """
    Parse beam_search.log. Lines look like:
                 L   I/O Width         QPS  AvgLat(us)     P99 Lat   Mean Hops    Mean IOs     AvgIO(us)   AvgComp(us)   Recall@10
       10 (Warmup)          32   118720.47      244.53     4873.00        3.89       21.18         89.40         39.59        9.43
               20          32    86840.62      322.33     4152.00        3.99       38.89        130.28         69.31        9.67
    """
    rows = []
    if not os.path.exists(log_path):
        return rows

    with open(log_path) as f:
        for line in f:
            line = line.strip()
            # Skip warmup line
            if "(Warmup)" in line:
                continue
            # Match data lines: starts with number, has multiple numeric columns
            m = re.match(
                r"(\d+)\s+(\d+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)",
                line,
            )
            if m:
                rows.append({
                    "Size": size,
                    "Param": int(m.group(1)),  # L
                    "IOWidth": int(m.group(2)),
                    "QPS": float(m.group(3)),
                    "AvgLatencyUs": float(m.group(4)),
                    "P99LatencyUs": float(m.group(5)),
                    "MeanHops": float(m.group(6)),
                    "MeanIOs": float(m.group(7)),
                    "AvgIOUs": float(m.group(8)),
                    "AvgCompUs": float(m.group(9)),
                    "Recall": float(m.group(10)),
                })
    return rows


def parse_bruteforce_log(log_path, size):
    """
    Parse bruteforce_search.log. Lines look like:
                     L       Fetch    AvgLat(us)     AvgIO(us)   AvgComp(us)   Recall@10
       10 (Warmup)           0         89.48          0.00          0.00        6.71
               10           0         85.46          0.00          0.00        6.71
    """
    rows = []
    if not os.path.exists(log_path):
        return rows

    with open(log_path) as f:
        for line in f:
            line = line.strip()
            if "(Warmup)" in line:
                continue
            m = re.match(
                r"(\d+)\s+(\d+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)",
                line,
            )
            if m:
                rows.append({
                    "Size": size,
                    "Param": int(m.group(1)),  # L
                    "Fetch": int(m.group(2)),
                    "AvgLatencyUs": float(m.group(3)),
                    "AvgIOUs": float(m.group(4)),
                    "AvgCompUs": float(m.group(5)),
                    "Recall": float(m.group(6)),
                })
    return rows


def write_csv(rows, output_path, fieldnames):
    if not rows:
        return
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"  Written {len(rows)} rows to {output_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile_dir", required=True,
                        help="Profile directory containing index_<size>/ subdirs")
    parser.add_argument("--output_dir", default=None,
                        help="Output directory for CSVs (default: profile_dir)")
    parser.add_argument("--target_recall", type=float, default=95.0,
                        help="Target recall for summary (not used in CSV, just printed)")
    args = parser.parse_args()

    output_dir = args.output_dir or args.profile_dir
    os.makedirs(output_dir, exist_ok=True)

    # Find all index_<size> directories
    index_dirs = []
    for d in os.listdir(args.profile_dir):
        m = re.match(r"index_(\d+)$", d)
        if m:
            size = int(m.group(1))
            index_dirs.append((size, os.path.join(args.profile_dir, d)))

    index_dirs.sort(key=lambda x: x[0])
    print(f"Found {len(index_dirs)} index directories")

    beam_rows = []
    bf_rows = []

    for size, idx_dir in index_dirs:
        beam_log = os.path.join(idx_dir, "beam_search.log")
        bf_log = os.path.join(idx_dir, "bruteforce_search.log")

        beam_parsed = parse_beam_log(beam_log, size)
        bf_parsed = parse_bruteforce_log(bf_log, size)

        if beam_parsed:
            print(f"  Beam search @ size={size}: {len(beam_parsed)} entries")
            beam_rows.extend(beam_parsed)
        if bf_parsed:
            print(f"  Bruteforce  @ size={size}: {len(bf_parsed)} entries")
            bf_rows.extend(bf_parsed)

    # Write CSVs
    if beam_rows:
        beam_fields = ["Size", "Param", "IOWidth", "QPS", "AvgLatencyUs",
                        "P99LatencyUs", "MeanHops", "MeanIOs", "AvgIOUs",
                        "AvgCompUs", "Recall"]
        write_csv(beam_rows, os.path.join(output_dir, "beam.csv"), beam_fields)

    if bf_rows:
        bf_fields = ["Size", "Param", "Fetch", "AvgLatencyUs",
                      "AvgIOUs", "AvgCompUs", "Recall"]
        write_csv(bf_rows, os.path.join(output_dir, "bruteforce.csv"), bf_fields)

    if not beam_rows and not bf_rows:
        print("No results found!")


if __name__ == "__main__":
    main()
