"""
FIBI SSD Profile Plotter
Reads beam.csv + bruteforce.csv from the storage Profiler output,
fits latency curves, finds the crossover (lst), and saves plots to
the FIBI result directory.

Usage:
    python3 plot_ssd_profile.py \
        --beam_csv  <path/to/beam.csv> \
        --bf_csv    <path/to/bruteforce.csv> \
        --output_dir <fibi_result_dir/dataset> \
        --dataset   <dataset_name> \
        [--target_recall 90] [--bf_limit 32000]
"""

import argparse
import os
import sys
import math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit, brentq


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def best_latency_at_recall(df_slice: pd.DataFrame, target: float) -> float | None:
    """Return the minimum average latency across all rows that achieve >= target recall."""
    above = df_slice[df_slice["Recall"] >= target]
    if above.empty:
        return None
    return above["AvgLatencyUs"].min()


def load_latency_curve(csv_path: str, target_recall: float) -> dict[int, float]:
    """Load a CSV and return {size: best_latency_at_target_recall}."""
    if not os.path.exists(csv_path):
        return {}
    df = pd.read_csv(csv_path)
    if df.empty:
        return {}
    result = {}
    for size in sorted(df["Size"].unique()):
        val = best_latency_at_recall(df[df["Size"] == size], target_recall)
        if val is not None:
            result[int(size)] = val
    return result


def extrapolate_linear(measured: dict[int, float], target_sizes: list[int],
                       bf_limit: int) -> dict[int, float]:
    """Extrapolate bruteforce (linear in N) beyond bf_limit using log-log fit."""
    if len(measured) < 2:
        return dict(measured)
    sizes = np.array(sorted(measured.keys()), dtype=float)
    vals  = np.array([measured[s] for s in sizes.astype(int)])
    # Linear fit in log-log space (bruteforce is O(N))
    a, b = np.polyfit(np.log(sizes), np.log(vals), 1)
    out = dict(measured)
    for s in target_sizes:
        if s > bf_limit and s not in out:
            out[s] = math.exp(a * math.log(s) + b)
    return out


def fit_log_model(sizes: np.ndarray, vals: np.ndarray):
    """Fit y = c*ln(x) + d to beam-search data. Returns (c, d)."""
    def _model(x, c, d):
        return c * np.log(x) + d
    popt, _ = curve_fit(_model, sizes, vals, p0=[1.0, 0.0], maxfev=5000)
    return float(popt[0]), float(popt[1])


def fit_linear(sizes: np.ndarray, vals: np.ndarray):
    """Fit y = a*x + b to bruteforce data. Returns (a, b)."""
    a, b = np.polyfit(sizes, vals, 1)
    return float(a), float(b)


def find_crossover(bf_a, bf_b, beam_c, beam_d) -> tuple[float, float] | None:
    """Solve a*x + b = c*ln(x) + d numerically. Returns (x*, y*) or None."""
    def diff(x):
        return (bf_a * x + bf_b) - (beam_c * math.log(x) + beam_d)
    xs = np.geomspace(1, 1e12, 20000)
    diffs = np.array([diff(x) for x in xs])
    sign_changes = np.where(np.diff(np.sign(diffs)))[0]
    if len(sign_changes) == 0:
        return None
    idx = sign_changes[-1]
    try:
        x_star = brentq(diff, xs[idx], xs[idx + 1])
        y_star = bf_a * x_star + bf_b
        return x_star, y_star
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="FIBI SSD profile latency plotter")
    parser.add_argument("--beam_csv",      required=True,  help="Path to beam.csv from storage Profiler")
    parser.add_argument("--bf_csv",        required=True,  help="Path to bruteforce.csv from storage Profiler")
    parser.add_argument("--output_dir",    required=True,  help="Directory to save plots (FIBI _result/<dataset>)")
    parser.add_argument("--dataset",       required=True,  help="Dataset name for plot titles")
    parser.add_argument("--target_recall", type=float, default=90.0)
    parser.add_argument("--bf_limit",      type=int,   default=32000,
                        help="Max size profiled for bruteforce (larger sizes are extrapolated)")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    # ---- Load MEASURED data (no extrapolation — fits should be on real points) ----
    beam_measured = load_latency_curve(args.beam_csv, args.target_recall)
    bf_measured   = load_latency_curve(args.bf_csv,   args.target_recall)

    if not beam_measured and not bf_measured:
        print("ERROR: No data loaded from either CSV.", file=sys.stderr)
        sys.exit(1)

    print(f"\n=== FIBI SSD Profile Plot: {args.dataset} ===")
    print(f"Target recall: {args.target_recall}%")

    # ---- Fit curves on measured data ONLY ----
    beam_c = beam_d = bf_a = bf_b = None

    if len(beam_measured) >= 2:
        bs = np.array(sorted(beam_measured.keys()), dtype=float)
        bv = np.array([beam_measured[int(s)] for s in bs])
        # Match the ssd_profile.sh fit: linear polyfit of y vs ln(x).
        beam_c, beam_d = np.polyfit(np.log(bs), bv, 1)
        beam_c, beam_d = float(beam_c), float(beam_d)
        print(f"Beam fit:       y = {beam_c:.4f} * ln(x) + {beam_d:.2f}")

    if len(bf_measured) >= 2:
        bfs = np.array(sorted(bf_measured.keys()), dtype=float)
        bfv = np.array([bf_measured[int(s)] for s in bfs])
        bf_a, bf_b = fit_linear(bfs, bfv)
        print(f"Bruteforce fit: y = {bf_a:.6f} * x + {bf_b:.2f}")

    # ---- Find crossover (wide search, matches ssd_profile.sh) ----
    crossover = None
    if beam_c is not None and bf_a is not None:
        from scipy.optimize import brentq
        def diff(x):
            return (bf_a * x + bf_b) - (beam_c * math.log(x) + beam_d)
        all_x = list(beam_measured.keys()) + list(bf_measured.keys())
        lo = max(1.0, min(all_x))
        hi = max(all_x) * 1000.0
        try:
            cx = brentq(diff, lo, hi)
            cy = bf_a * cx + bf_b
            crossover = (cx, cy)
            print(f"Crossover (lst): N = {int(round(cx)):,},  latency = {cy:.1f} us")
        except Exception as e:
            print(f"No crossover found in [{lo:.0f}, {hi:.0f}]: {e}")

    # Populate extrapolated bruteforce points for display only (not used in fit).
    all_sizes_for_extrap = sorted(set(beam_measured) | set(bf_measured))
    if crossover:
        all_sizes_for_extrap += [int(crossover[0] * 0.6), int(crossover[0]),
                                 int(crossover[0] * 1.4)]
    bf_data = extrapolate_linear(bf_measured, sorted(set(all_sizes_for_extrap)),
                                  args.bf_limit)
    beam_data = beam_measured

    # ---- Plot (x starts at 0, crossover at the visual center) ----
    if crossover is None:
        print("Cannot zoom — no crossover found. Aborting plot.")
        return

    cx, cy = crossover
    # x-axis: [0, 2*cx]  →  cx is exactly the midpoint.
    x_min_plot = 0.0
    x_max_plot = 2.0 * cx

    # Sample curves over the visible x range. The beam curve is undefined at
    # x=0 (ln(0) = -inf), so we draw it only for x >= max(1, cx*0.01) — the
    # small gap on the left is hidden by matplotlib's clip at y_min_plot.
    x_bf_fit   = np.linspace(x_min_plot, x_max_plot, 500)
    beam_start = max(1.0, cx * 0.01)
    x_beam_fit = np.linspace(beam_start, x_max_plot, 500)
    y_beam_fit = beam_c * np.log(x_beam_fit) + beam_d
    y_bf_fit   = bf_a * x_bf_fit + bf_b

    # y-axis: symmetric around cy, wide enough to show both curves at the
    # plot edges (but ignoring the beam curve's left-edge singularity).
    y_extremes = [
        bf_a * x_min_plot + bf_b,                          # bf at left edge
        bf_a * x_max_plot + bf_b,                          # bf at right edge
        beam_c * math.log(x_max_plot) + beam_d,            # beam at right edge
        beam_c * math.log(beam_start) + beam_d,            # beam at left edge (where we start drawing)
    ]
    y_half = max(abs(v - cy) for v in y_extremes)
    y_half = max(y_half, abs(cy) * 0.15)                   # min 15% headroom
    y_min_plot = cy - y_half * 1.1
    y_max_plot = cy + y_half * 1.1

    fig, ax = plt.subplots(figsize=(11, 7))

    COLORS = {"beam": "#1f77b4", "bf": "#ff7f0e", "cross": "#d62728"}

    # Fitted curves
    ax.plot(x_beam_fit, y_beam_fit, color=COLORS["beam"], linewidth=2.2,
            label=f"Graph (beam): {beam_c:.1f}·ln(N) + {beam_d:.1f}")
    ax.plot(x_bf_fit, y_bf_fit, color=COLORS["bf"], linewidth=2.2,
            label=f"Scan (bruteforce): {bf_a:.5f}·N + {bf_b:.1f}")

    # Measured points that happen to fall inside the zoom window.
    if beam_data:
        bsizes = np.array(sorted(beam_data.keys()), dtype=float)
        bvals  = np.array([beam_data[int(s)] for s in bsizes])
        mask = (bsizes >= x_min_plot) & (bsizes <= x_max_plot)
        if mask.any():
            ax.scatter(bsizes[mask], bvals[mask],
                       color=COLORS["beam"], marker="o", s=70, zorder=6,
                       edgecolors="white", linewidths=1.2)
    if bf_data:
        bfs = np.array(sorted(bf_data.keys()), dtype=float)
        bfv = np.array([bf_data[int(s)] for s in bfs])
        mask = (bfs >= x_min_plot) & (bfs <= x_max_plot)
        if mask.any():
            # Distinguish measured (filled) vs extrapolated (hollow) within the window.
            is_extrap = bfs[mask] > args.bf_limit
            bfs_m = bfs[mask]
            bfv_m = bfv[mask]
            if (~is_extrap).any():
                ax.scatter(bfs_m[~is_extrap], bfv_m[~is_extrap],
                           color=COLORS["bf"], marker="s", s=70, zorder=6,
                           edgecolors="white", linewidths=1.2)
            if is_extrap.any():
                ax.scatter(bfs_m[is_extrap], bfv_m[is_extrap],
                           color=COLORS["bf"], marker="s", s=70, zorder=6,
                           facecolors="none", linewidths=1.5)

    # Crossover guide lines and marker
    ax.axvline(cx, color=COLORS["cross"], linestyle="--", linewidth=1.2, alpha=0.6)
    ax.axhline(cy, color=COLORS["cross"], linestyle="--", linewidth=1.2, alpha=0.6)
    ax.scatter([cx], [cy], color=COLORS["cross"], marker="X", s=260, zorder=10,
               linewidths=2.5, edgecolors="white",
               label=f"Crossover (lst) = {int(round(cx)):,}")

    # Big (x, y) label anchored to the data point.
    coord_text = f"N* = {int(round(cx)):,}\nlatency* = {cy:.1f} µs"
    ax.annotate(
        coord_text,
        xy=(cx, cy),
        xytext=(18, 18),
        textcoords="offset points",
        fontsize=13,
        fontweight="bold",
        color=COLORS["cross"],
        bbox=dict(boxstyle="round,pad=0.4",
                  facecolor="white",
                  edgecolor=COLORS["cross"],
                  linewidth=1.5,
                  alpha=0.95),
    )

    # Axis / labels
    ax.set_xlim(x_min_plot, x_max_plot)
    ax.set_ylim(y_min_plot, y_max_plot)
    ax.set_xlabel("Dataset Size (vectors)", fontsize=12)
    ax.set_ylabel("Avg Latency at target recall (µs)", fontsize=12)
    ax.set_title(
        f"{args.dataset}: Graph vs Scan Crossover (zoom on N* = {int(round(cx)):,})\n"
        f"at {args.target_recall:.0f}% Recall",
        fontsize=14,
    )
    ax.legend(loc="upper left", fontsize=11, framealpha=0.9)
    ax.grid(True, linestyle="--", alpha=0.45)
    ax.ticklabel_format(style="plain", axis="x")

    plt.tight_layout()
    recall_tag = str(int(args.target_recall)) if args.target_recall == int(args.target_recall) else str(args.target_recall)
    out_path = os.path.join(args.output_dir, f"ssd_profile_latency_{recall_tag}pct_recall.png")
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"Plot saved → {out_path}")


if __name__ == "__main__":
    main()
