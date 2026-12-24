#!/usr/bin/env python3
"""
Visualise particle-filter trajectory CSV files.

Expected filename examples:
    trajectory_sequential_N1000_T1000_seed1.csv
    trajectory_gpu_N10000_T1000_seed3.csv

Expected columns:
    step,true_x,true_y,est_x,est_y,true_theta,est_theta

Usage:
    python scripts/visualise.py
    python scripts/visualise.py --input-dir results
    python scripts/visualise.py --pattern "trajectory_*.csv"
"""

import argparse
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


# Change these if you change the simulation landmarks.
LANDMARKS = np.array([
    [ 5.0,  5.0],
    [-5.0,  5.0],
    [-5.0, -5.0],
    [ 5.0, -5.0],
])


def parse_filename(path: Path):
    """Extract N, T and optional seed from a trajectory filename."""
    match = re.search(
        r"_N(?P<N>\d+)_T(?P<T>\d+)(?:_seed(?P<seed>\d+))?",
        path.stem
    )

    if not match:
        return None

    return {
        "N": int(match.group("N")),
        "T": int(match.group("T")),
        "seed": int(match.group("seed")) if match.group("seed") else None,
    }


def analyse_run(path: Path):
    """Load one CSV and calculate localisation errors."""
    config = parse_filename(path)

    if config is None:
        print(f"Skipping {path.name}: could not read N/T from filename")
        return None

    df = pd.read_csv(path)

    required = {
        "step",
        "true_x", "true_y",
        "est_x", "est_y",
        "true_theta", "est_theta",
    }

    missing = required - set(df.columns)
    if missing:
        raise ValueError(
            f"{path.name} is missing columns: {sorted(missing)}"
        )

    # Position error.
    dx = df["est_x"] - df["true_x"]
    dy = df["est_y"] - df["true_y"]
    position_error = np.sqrt(dx**2 + dy**2)

    # Wrapped heading error in [-pi, pi].
    theta_diff = df["est_theta"] - df["true_theta"]
    heading_error = np.arctan2(
        np.sin(theta_diff),
        np.cos(theta_diff)
    )

    metrics = {
        "file": path.name,
        "N": config["N"],
        "T": config["T"],
        "seed": config["seed"],
        "position_rmse": np.sqrt(np.mean(position_error**2)),
        "mean_position_error": np.mean(position_error),
        "position_error_p95": np.quantile(position_error, 0.95),
        "max_position_error": np.max(position_error),
        "heading_rmse_rad": np.sqrt(np.mean(heading_error**2)),
        "heading_rmse_deg": np.degrees(
            np.sqrt(np.mean(heading_error**2))
        ),
    }

    return df, position_error, heading_error, metrics


def plot_run(df, position_error, heading_error, config, output_dir):
    """Make validation plots for one run."""
    N = config["N"]
    T = config["T"]
    seed = config["seed"]

    suffix = f"N{N}_T{T}"
    if seed is not None:
        suffix += f"_seed{seed}"

    # True vs estimated trajectory.
    plt.figure(figsize=(7, 7))
    plt.plot(
        df["true_x"], df["true_y"],
        label="True trajectory"
    )
    plt.plot(
        df["est_x"], df["est_y"],
        label="Estimated trajectory"
    )
    plt.scatter(
        LANDMARKS[:, 0],
        LANDMARKS[:, 1],
        marker="x",
        s=80,
        label="Landmarks",
    )
    plt.xlabel("x")
    plt.ylabel("y")
    plt.title(f"Particle filter trajectory — N={N}")
    plt.axis("equal")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(
        output_dir / f"trajectory_{suffix}.png",
        dpi=180
    )
    plt.close()

    # Position error over time.
    plt.figure(figsize=(8, 4.5))
    plt.plot(df["step"], position_error)
    plt.xlabel("Timestep")
    plt.ylabel("Position error")
    plt.title(f"Position error — N={N}")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(
        output_dir / f"position_error_{suffix}.png",
        dpi=180
    )
    plt.close()

    # Wrapped heading error over time.
    plt.figure(figsize=(8, 4.5))
    plt.plot(
        df["step"],
        np.degrees(heading_error)
    )
    plt.xlabel("Timestep")
    plt.ylabel("Heading error (degrees)")
    plt.title(f"Wrapped heading error — N={N}")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(
        output_dir / f"heading_error_{suffix}.png",
        dpi=180
    )
    plt.close()


def plot_accuracy_vs_particles(summary, output_dir):
    """Plot accuracy as particle count increases."""
    grouped = (
        summary
        .groupby("N")["position_rmse"]
        .agg(["mean", "std", "count"])
        .reset_index()
        .sort_values("N")
    )

    plt.figure(figsize=(7.5, 4.8))

    # If there are repeated seeds, use error bars.
    if (grouped["count"] > 1).any():
        yerr = grouped["std"].fillna(0.0)
        plt.errorbar(
            grouped["N"],
            grouped["mean"],
            yerr=yerr,
            marker="o",
            capsize=4,
        )
    else:
        plt.plot(
            grouped["N"],
            grouped["mean"],
            marker="o",
        )

    plt.xscale("log")
    plt.xlabel("Number of particles (N)")
    plt.ylabel("Position RMSE")
    plt.title("Particle count vs localisation error")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(
        output_dir / "particle_count_vs_position_rmse.png",
        dpi=180
    )
    plt.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input-dir",
        default=".",
        help="Directory containing trajectory CSV files",
    )
    parser.add_argument(
        "--pattern",
        default="trajectory_*.csv",
        help="Glob pattern for trajectory files",
    )
    parser.add_argument(
        "--output-dir",
        default="plots",
        help="Directory for generated plots and summary CSV",
    )
    parser.add_argument(
        "--all-run-plots",
        action="store_true",
        help="Generate trajectory/error plots for every run",
    )
    args = parser.parse_args()

    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    paths = sorted(input_dir.glob(args.pattern))
    if not paths:
        raise SystemExit(
            f"No files matching {args.pattern!r} in {input_dir}"
        )

    metrics_rows = []
    analysed_runs = []

    for path in paths:
        result = analyse_run(path)
        if result is None:
            continue

        df, position_error, heading_error, metrics = result
        metrics_rows.append(metrics)
        analysed_runs.append(
            (df, position_error, heading_error, metrics)
        )

    if not metrics_rows:
        raise SystemExit("No valid trajectory files found")

    summary = (
        pd.DataFrame(metrics_rows)
        .sort_values(["N", "seed"], na_position="first")
    )

    summary_path = output_dir / "accuracy_summary.csv"
    summary.to_csv(summary_path, index=False)

    # Overall N-vs-accuracy plot.
    plot_accuracy_vs_particles(summary, output_dir)

    # Generate detailed plots either for every run or, by default,
    # for the largest-N run.
    if args.all_run_plots:
        selected = analysed_runs
    else:
        selected = [
            max(
                analysed_runs,
                key=lambda item: item[3]["N"]
            )
        ]

    for df, pos_error, heading_error, metrics in selected:
        plot_run(
            df,
            pos_error,
            heading_error,
            metrics,
            output_dir,
        )

    print("\nAccuracy summary:")
    print(
        summary[
            [
                "N",
                "T",
                "seed",
                "position_rmse",
                "mean_position_error",
                "position_error_p95",
                "heading_rmse_deg",
            ]
        ].to_string(index=False)
    )

    print(f"\nWrote results to: {output_dir.resolve()}")


if __name__ == "__main__":
    main()
