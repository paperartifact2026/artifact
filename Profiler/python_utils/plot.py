"""
Plot profiling results from parsed CSVs (beam.csv, bruteforce.csv).
Plots latency vs dataset size at a target recall.

Usage:
    python3 plot.py --result_dir <dir> --dataset <name> [--target_recall 90] [--bf_limit 32000]
"""

import argparse
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def find_metric_at_target_recall(df_slice, metric_col, target_recall=90.0):
    """
    Find metric value at target recall for a given slice.
    Uses interpolation when possible. Falls back to best-recall point
    if target recall is far beyond measured range.
    """
    if df_slice.empty:
        return None

    df = df_slice.sort_values("Recall").reset_index(drop=True)

    # Exact match
    exact = df[np.isclose(df["Recall"], target_recall, atol=0.5)]
    if not exact.empty:
        return exact.iloc[0][metric_col]

    # Interpolate between two rows
    for i in range(len(df) - 1):
        r_lo, r_hi = df.iloc[i]["Recall"], df.iloc[i + 1]["Recall"]
        if r_lo < target_recall < r_hi:
            v_lo, v_hi = df.iloc[i][metric_col], df.iloc[i + 1][metric_col]
            frac = (target_recall - r_lo) / (r_hi - r_lo)
            return v_lo + frac * (v_hi - v_lo)

    # All recalls above target -> use the fastest (lowest param)
    if df["Recall"].min() >= target_recall:
        return df.loc[df["Param"].idxmin(), metric_col]

    # Target recall not reachable -> skip this size
    return None


def extrapolate_bruteforce(measured_results, all_sizes, bf_limit):
    """
    Extrapolate bruteforce latency for sizes beyond bf_limit.
    Bruteforce latency scales linearly with N, so log-log is linear.
    """
    if not measured_results or len(measured_results) < 2:
        return measured_results

    measured_sizes = sorted(measured_results.keys())
    log_sizes = np.log(np.array(measured_sizes, dtype=float))
    log_vals = np.log(np.array([measured_results[s] for s in measured_sizes]))

    coeffs = np.polyfit(log_sizes, log_vals, 1)
    slope, intercept = coeffs
    print(f"  Bruteforce extrapolation: log(metric) = {slope:.3f} * log(Size) + {intercept:.3f}")

    extrapolated = dict(measured_results)
    for size in all_sizes:
        if size > bf_limit and size not in extrapolated:
            predicted = np.exp(slope * np.log(size) + intercept)
            extrapolated[size] = predicted
            print(f"  Bruteforce @ size={size}: AvgLatency={predicted:.1f}us (extrapolated)")

    return extrapolated


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--result_dir", required=True,
                        help="Directory with beam.csv and bruteforce.csv")
    parser.add_argument("--dataset", required=True,
                        help="Dataset name for plot title")
    parser.add_argument("--target_recall", type=float, default=90.0,
                        help="Target recall percentage")
    parser.add_argument("--bf_limit", type=int, default=32000,
                        help="Bruteforce profiling limit size")
    args = parser.parse_args()

    beam_csv = os.path.join(args.result_dir, "beam.csv")
    bf_csv = os.path.join(args.result_dir, "bruteforce.csv")

    metric_col = "AvgLatencyUs"
    all_sizes = set()
    results = {}  # method -> {size: metric_value}

    for method, csv_path in [("Beam Search", beam_csv), ("Bruteforce", bf_csv)]:
        if not os.path.exists(csv_path):
            print(f"Warning: {csv_path} not found, skipping {method}")
            continue

        df = pd.read_csv(csv_path)
        if df.empty:
            continue

        sizes = sorted(df["Size"].unique())
        all_sizes.update(sizes)
        method_results = {}

        for size in sizes:
            df_slice = df[df["Size"] == size]
            val = find_metric_at_target_recall(df_slice, metric_col, args.target_recall)
            if val is not None:
                method_results[size] = val
                print(f"  {method} @ size={size}: AvgLatency={val:.1f}us (at {args.target_recall}% recall)")
            else:
                print(f"  {method} @ size={size}: could not determine latency at {args.target_recall}% recall")

        if method_results:
            results[method] = method_results

    if not results:
        print("No results to plot")
        return

    # ---- Plot 1: Latency vs Size with fitted curves ----
    fig, ax = plt.subplots(figsize=(10, 6))

    colors = {"Beam Search": "#1f77b4", "Bruteforce": "#ff7f0e"}

    # X range for fitted curves
    all_plot_sizes = set()
    for size_vals in results.values():
        all_plot_sizes.update(size_vals.keys())
    if all_plot_sizes:
        x_fit = np.linspace(min(all_plot_sizes) * 0.8, max(all_plot_sizes) * 1.2, 500)

    # Fit both curves first, then plot
    bf_a, bf_b = None, None
    beam_c, beam_d = None, None

    for method, size_vals in results.items():
        sizes = np.array(sorted(size_vals.keys()), dtype=float)
        vals = np.array([size_vals[s] for s in sizes])

        if method == "Bruteforce":
            bf_a, bf_b = np.polyfit(sizes, vals, 1)
            print(f"  Bruteforce fit: y = {bf_a:.6f} * x + {bf_b:.2f}")

        elif method == "Beam Search":
            from scipy.optimize import curve_fit
            def log_model(x, c, d):
                return c * np.log(x) + d
            popt, _ = curve_fit(log_model, sizes, vals)
            beam_c, beam_d = popt
            print(f"  Beam Search fit: y = {beam_c:.4f} * ln(x) + {beam_d:.2f}")

    # Find crossing point: a*x + b = c*ln(x) + d
    # Solve numerically
    cross_x, cross_y = None, None
    if bf_a is not None and beam_c is not None:
        from scipy.optimize import brentq
        def diff(x):
            return (bf_a * x + bf_b) - (beam_c * np.log(x) + beam_d)
        # Search for crossing in a wide range
        # Search multiple intervals to find crossing
        try:
            search_points = np.geomspace(1, 1e12, 10000)
            diffs = np.array([diff(x) for x in search_points])
            # Find sign changes
            sign_changes = np.where(np.diff(np.sign(diffs)))[0]
            if len(sign_changes) > 0:
                idx = sign_changes[-1]  # use last crossing (largest x)
                cross_x = brentq(diff, search_points[idx], search_points[idx + 1])
                cross_y = bf_a * cross_x + bf_b
                print(f"  Crossing point: x = {cross_x:.0f}, y = {cross_y:.0f}")
            else:
                print(f"  No crossing found (beam is always faster for measured range)")
        except Exception as e:
            print(f"  Could not find crossing: {e}")

    # Set x range: crossing point at center
    all_vals = []
    for size_vals in results.values():
        all_vals.extend(size_vals.values())
    all_sz = sorted(all_plot_sizes)
    lo = min(min(all_sz), min(all_vals)) * 0.5

    if cross_x is not None:
        x_max = cross_x * 2
    else:
        x_max = max(all_sz) * 1.2

    x_fit = np.linspace(min(all_sz) * 0.8, x_max, 500)

    # Plot
    for method, size_vals in results.items():
        sizes = np.array(sorted(size_vals.keys()), dtype=float)
        vals = np.array([size_vals[s] for s in sizes])

        if method == "Bruteforce":
            y_fit = bf_a * x_fit + bf_b
            ax.scatter(sizes, vals, marker="s", color=colors[method], s=60, zorder=5)
            ax.plot(x_fit, y_fit, color=colors[method], linewidth=2,
                    label=f"Bruteforce: y = {bf_a:.4f}x + {bf_b:.1f}")

        elif method == "Beam Search":
            y_fit = beam_c * np.log(x_fit) + beam_d
            ax.scatter(sizes, vals, marker="o", color=colors[method], s=60, zorder=5)
            ax.plot(x_fit, y_fit, color=colors[method], linewidth=2,
                    label=f"Beam: y = {beam_c:.1f}·ln(x) + {beam_d:.1f}")

    # Mark crossing point
    if cross_x is not None and cross_y is not None:
        ax.scatter([cross_x], [cross_y], marker="x", color="red", s=150, zorder=10, linewidths=3)
        ax.annotate(f"({cross_x:.0f}, {cross_y:.0f})",
                    (cross_x, cross_y), textcoords="offset points",
                    xytext=(10, 10), fontsize=10, color="red")

    ax.set_xlim(lo, x_max)
    ax.set_ylim(lo, max(all_vals) * 1.5)

    ax.set_xlabel("Dataset Size (number of vectors)", fontsize=12)
    ax.set_ylabel("Average Latency (us)", fontsize=12)
    ax.set_title(f"{args.dataset}: Avg Latency at {args.target_recall}% Recall", fontsize=14)
    ax.legend(fontsize=11)
    ax.grid(True, which="both", linestyle="--", alpha=0.5)

    plt.tight_layout()
    recall_str = str(int(args.target_recall)) if float(args.target_recall).is_integer() else str(args.target_recall)
    out_path = os.path.join(args.result_dir, f"latency_at_{recall_str}recall.png")
    plt.savefig(out_path, dpi=150)
    print(f"\nPlot saved to {out_path}")

    # ---- Plot 2: Recall vs Latency (per-size Pareto curves) ----
    fig2, axes = plt.subplots(1, 2, figsize=(16, 6))

    for ax_idx, (method, csv_path, title) in enumerate([
        ("Beam Search", beam_csv, "Beam Search"),
        ("Bruteforce", bf_csv, "Bruteforce"),
    ]):
        ax = axes[ax_idx]
        if not os.path.exists(csv_path):
            ax.set_title(f"{title} (no data)")
            continue

        df = pd.read_csv(csv_path)
        if df.empty:
            ax.set_title(f"{title} (no data)")
            continue

        sizes = sorted(df["Size"].unique())
        cmap = plt.cm.viridis(np.linspace(0, 1, len(sizes)))

        for i, size in enumerate(sizes):
            df_slice = df[df["Size"] == size].sort_values("Recall")
            ax.plot(df_slice["AvgLatencyUs"], df_slice["Recall"],
                    marker="o", color=cmap[i], label=f"N={size:,}", markersize=5)

        ax.set_xlabel("Average Latency (us)", fontsize=11)
        ax.set_ylabel("Recall@10 (%)", fontsize=11)
        ax.set_title(f"{args.dataset}: {title}", fontsize=13)
        ax.legend(fontsize=8, ncol=2)
        ax.grid(True, linestyle="--", alpha=0.5)

    plt.tight_layout()
    out_path2 = os.path.join(args.result_dir, "recall_vs_latency.png")
    plt.savefig(out_path2, dpi=150)
    print(f"Plot saved to {out_path2}")


if __name__ == "__main__":
    main()
