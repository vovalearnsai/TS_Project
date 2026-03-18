"""
Entry point: run all experiments and save results to CSV.

Usage:
    cd Completed_HW/Project
    python run_experiment.py
"""

import sys
from pathlib import Path

# Ensure project root is on sys.path
PROJECT_DIR = Path(__file__).resolve().parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

import config
from src.data import load_data, prepare_data
from src.experiment import run_all_experiments


def main() -> None:
    results_dir = Path(config.RESULTS_DIR)
    results_dir.mkdir(parents=True, exist_ok=True)

    print("Loading data …")
    df = load_data()
    df = prepare_data(df)
    print(f"  {df['series_id'].nunique()} series, {len(df)} rows total.\n")

    metrics_agg, metrics_per_series, seasonality_df = run_all_experiments(df)

    # ── Save outputs ─────────────────────────────────────────────────
    metrics_agg.to_csv(results_dir / "metrics.csv", index=False)
    print(f"\nAggregated metrics  → {results_dir / 'metrics.csv'}")

    if not metrics_per_series.empty:
        metrics_per_series.to_csv(results_dir / "metrics_per_series.csv", index=False)
        print(f"Per-series metrics  → {results_dir / 'metrics_per_series.csv'}")

    seasonality_df.to_csv(results_dir / "seasonality.csv", index=False)
    print(f"Seasonality table   → {results_dir / 'seasonality.csv'}")

    print("\nDone. Open results/analysis_results.ipynb for the report.")


if __name__ == "__main__":
    main()
