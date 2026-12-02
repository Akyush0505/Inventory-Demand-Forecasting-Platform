"""
Run the whole pipeline with one command (from the project root, the folder that contains app.py):

    python -m src.run_all

Steps (the same as running them one by one):
    1. python -m src.data_prep        clean the two CSV files and build the weekly tables
    2. python -m src.features         prove that future data cannot leak into the features
    3. python -m src.train_model      compare grains, evaluate on held-out weeks, train the final model
    4. python -m src.inference_utils  check the recommendation maths, then build forecasts and stock tables

Options:
    --skip-ablation   skip the feature-group comparison in step 3 (about half the training time)
    --data-dir PATH   folder holding the two CSV files (default: data)

When it finishes, start the dashboard with:  streamlit run app.py
"""

import argparse
import sys
import time

from src import config as cfg
from src import data_prep, features, inference_utils, train_model


def _step(number: int, total: int, title: str) -> float:
    print("\n" + "=" * 72)
    print(f"STEP {number}/{total}: {title}")
    print("=" * 72)
    return time.time()


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Run data preparation, training and forecasting in one go.")
    parser.add_argument("--skip-ablation", action="store_true", help="Skip the feature-group comparison (faster)")
    parser.add_argument("--data-dir", default=cfg.DATA_DIR, help="Folder containing the two CSV files")
    args = parser.parse_args(argv)
    started = time.time()
    total = 4

    try:
        t = _step(1, total, "Prepare the data")
        data_prep.prepare_all(args.data_dir)
        print(f"(step 1 took {time.time() - t:.0f}s)")

        t = _step(2, total, "Check that the features cannot see the future")
        if not features.verify_no_future_leakage(cfg.PRIMARY_LEVEL):
            print("\nSTOPPED: a feature changed when future data changed. Do not continue.")
            sys.exit(2)
        print("PASS: features use only information available at each origin week.")
        print(f"(step 2 took {time.time() - t:.0f}s)")

        t = _step(3, total, "Train and evaluate the model (this is the slow step)")
        train_model.main(["--skip-ablation"] if args.skip_ablation else [])
        print(f"(step 3 took {time.time() - t:.0f}s)")

        t = _step(4, total, "Build forecasts and inventory recommendations")
        print("Self-test of the recommendation maths:")
        if not inference_utils.run_selftest():
            print("\nSTOPPED: a self-test check failed. Do not continue.")
            sys.exit(2)
        print("PASS: all checks passed.\n")
        inference_utils.generate_all()
        print(f"(step 4 took {time.time() - t:.0f}s)")
    except (FileNotFoundError, ValueError, RuntimeError) as e:
        print(f"\nERROR: {e}")
        sys.exit(1)

    print("\n" + "=" * 72)
    print(f"ALL DONE in {(time.time() - started) / 60:.1f} minutes.")
    print("Start the dashboard with:  streamlit run app.py")
    print("=" * 72)


if __name__ == "__main__":
    main()