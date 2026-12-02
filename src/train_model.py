"""
Training and evaluation of the weekly demand forecasting model.

Run from the project root (the folder that contains app.py), AFTER Phase 1:

    python -m src.train_model

What it does
------------
1. Compares three store-level forecasting grains (store x subcategory, store x category,
   store x division) and a chain-wide product grain using chronological,
   rolling-origin evaluation with XGBoost and simple baselines.
2. Picks the grain to keep using a rule that is written down in code and in the report.
3. Trains the final model for the kept grain on all data up to the last complete week.
4. Saves the model, encoders, feature list, held-out predictions, metrics, forecast
   error statistics (used for safety stock) and feature importance.

Honesty rules enforced here
---------------------------
* Every reported metric comes from HELD-OUT rows: forecasts made at an origin week for
  target weeks after it, using a model trained only on rows whose targets were already
  observed at that origin.
* Early stopping uses a later chronological block of the TRAINING period, never a
  random split and never test rows.
* Category encoders are fitted on training rows only.
* The final model is retrained on all data afterwards, so it has no held-out score of
  its own. The metrics describe the procedure on the rolling test folds.
* Old repository artifacts (made from a different dataset) are deleted.
"""

import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import xgboost as xgb

from src import config as cfg
from src import features as F

# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------
MODEL_DIR = os.path.join(cfg.ARTIFACT_DIR, "models")
EVAL_DIR = os.path.join(cfg.ARTIFACT_DIR, "evaluation")

EVAL_LEVELS = list(cfg.COMPARISON_LEVELS) + ["chain_product"]

TEST_TARGET_WEEKS = 8        # held-out target weeks = the last 8 complete weeks
FOLD_STEP_WEEKS = 2          # a new forecast origin every 2 weeks
VALIDATION_WEEKS = 6         # chronological early-stopping block inside each training set
EARLY_STOPPING_ROUNDS = 30
SELECTION_TOLERANCE = 0.05   # finer grain is kept unless >5% worse (store x division WAPE) than the best
MIN_IMPROVEMENT_OVER_BASELINE = 0.02   # model must beat the best baseline WAPE by >=2% (relative)

# The calendar group (week-of-year, month of the target week) is NOT used. The training data
# starts in June 2025, so the weeks we forecast (late April to mid May) occupy calendar positions
# the model has never seen; those features could only extrapolate. This is a design decision made
# before looking at test scores. The ablation reports the calendar group for transparency.
TRAIN_GROUPS = ["demand", "history", "price", "inventory", "horizon"]

XGB_PARAMS = dict(
    objective="count:poisson",       # non-negative, suited to small counts with many zeros
    learning_rate=0.05,
    max_depth=4,
    min_child_weight=5,
    subsample=0.8,
    colsample_bytree=0.8,
    reg_lambda=5.0,
    n_estimators=1000,
    tree_method="hist",
    random_state=42,
    n_jobs=-1,
)

# baseline name -> feature column that holds its forecast (same value for every horizon)
BASELINES = {
    "naive_last_week": "lag_0",
    "mean_last_4_weeks": "roll_mean_4",
    "mean_last_13_weeks": "roll_mean_13",
}

# Old files from the original repository (Kaggle data). They must not survive.
LEGACY_FILES = [
    "xgb_demand_model.json", "label_encoders.pkl", "feature_cols.json", "metrics.json",
    "feature_importance.csv", "historical_engineered.parquet", "test_predictions_sample.csv",
]

# Aggregations used to compare grains on a common footing (only when columns exist)
AGGREGATE_LEVELS = {
    "store_division": ["store", "division"],
    "chain_category": ["category"],
    "chain_division": ["division"],
}


_LEVEL_CACHE = {}


def get_level_data(level: str) -> tuple:
    """(feature_table, panel) for one grain, built once per run."""
    if level not in _LEVEL_CACHE:
        _LEVEL_CACHE[level] = (F.build_level_feature_table(level), pd.read_parquet(cfg.panel_file(level)))
    return _LEVEL_CACHE[level]


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------


def compute_metrics(y, pred, scale=None) -> dict:
    """MAE, RMSE, WAPE, bias and (optionally) MASE for held-out rows."""
    y = np.asarray(y, dtype=float)
    pred = np.asarray(pred, dtype=float)
    err = pred - y
    total = float(y.sum())
    out = {
        "n_rows": int(len(y)),
        "actual_units": total,
        "mae": float(np.abs(err).mean()),
        "rmse": float(np.sqrt((err ** 2).mean())),
        "wape": float(np.abs(err).sum() / total) if total > 0 else None,
        "bias_pct": float(err.sum() / total) if total > 0 else None,     # >0 = over-forecast
        "mean_error_units": float(err.mean()),
    }
    if scale is not None:
        s = np.asarray(scale, dtype=float)
        ok = np.isfinite(s) & (s > 0)
        out["mase"] = float((np.abs(err[ok]) / s[ok]).mean()) if ok.any() else None
    return out


def insample_naive_scale(panel: pd.DataFrame, level: str, origin: pd.Timestamp) -> float:
    """
    Pooled in-sample MAE of the one-week naive forecast using weeks <= origin only.
    This is the denominator of MASE. (Pooled across series because many series have
    long runs of zeros, which makes per-series scales zero.)
    """
    keys = cfg.LEVELS[level]
    p = panel[panel["week_start"] <= origin].sort_values(keys + ["week_start"])
    d = p.groupby(keys, sort=False)["units"].diff().abs()
    d = d.dropna()
    return float(d.mean()) if len(d) else float("nan")


def fold_origins(last_week: pd.Timestamp) -> list:
    """
    Forecast origins for the rolling-origin test. With last_week = 2026-04-13 and the
    default settings: 2026-02-16, 2026-03-02, 2026-03-16, 2026-03-30. Target weeks of
    the test therefore run from 2026-02-23 to 2026-04-13.
    """
    first = last_week - pd.Timedelta(weeks=TEST_TARGET_WEEKS)
    origins = []
    o = first
    while o < last_week:
        origins.append(o)
        o = o + pd.Timedelta(weeks=FOLD_STEP_WEEKS)
    return origins


# ---------------------------------------------------------------------------
# Model fitting
# ---------------------------------------------------------------------------


def _xgb_regressor(**overrides) -> xgb.XGBRegressor:
    params = dict(XGB_PARAMS)
    params.update(overrides)
    return xgb.XGBRegressor(**params)


def fit_model(train: pd.DataFrame, level: str, groups: list, origin: pd.Timestamp) -> dict:
    """
    Fit on `train` (all rows must have target_week <= origin).
    A chronological validation block (the last VALIDATION_WEEKS target weeks) picks the number
    of trees; the model is then refitted on ALL training rows with that number of trees.
    """
    assert train["target_week"].max() <= origin, "training rows must not look beyond the origin"
    cols = F.feature_columns(level, groups)
    encoders = F.fit_encoders(train, level)
    enc = F.apply_encoders(train, encoders)

    cut = origin - pd.Timedelta(weeks=VALIDATION_WEEKS)
    fit_part = enc[enc["target_week"] <= cut]
    val_part = enc[enc["target_week"] > cut]

    best_n = None
    if len(fit_part) >= 2000 and len(val_part) >= 500:
        m = _xgb_regressor(early_stopping_rounds=EARLY_STOPPING_ROUNDS, eval_metric="poisson-nloglik")
        m.fit(fit_part[cols], fit_part["target"], eval_set=[(val_part[cols], val_part["target"])], verbose=False)
        best_n = int(m.best_iteration) + 1
    n_trees = best_n if best_n is not None else 200

    final = _xgb_regressor(n_estimators=max(n_trees, 20))
    final.fit(enc[cols], enc["target"], verbose=False)
    return {"model": final, "encoders": encoders, "columns": cols, "n_trees": max(n_trees, 20),
            "train_rows": int(len(enc)), "train_target_weeks": [enc["target_week"].min(), enc["target_week"].max()]}


def predict(bundle: dict, df: pd.DataFrame) -> np.ndarray:
    enc = F.apply_encoders(df, bundle["encoders"])
    pred = bundle["model"].predict(enc[bundle["columns"]])
    return np.clip(pred, 0.0, None)


# ---------------------------------------------------------------------------
# Rolling-origin evaluation
# ---------------------------------------------------------------------------


def evaluate_level(level: str, groups: list, verbose: bool = True) -> tuple:
    """Returns (predictions_dataframe, info_dict) for one grain."""
    table, panel = get_level_data(level)
    last_week = panel["week_start"].max()
    labelled = table[table["is_labelled"]]
    hier = [c for c in ["store", "product_no", "subcategory", "category", "division"] if c in table.columns]

    parts, folds = [], []
    for o in fold_origins(last_week):
        train = labelled[labelled["target_week"] <= o]
        test = labelled[labelled["origin_week"] == o].copy()
        if test.empty:
            continue
        t0 = time.time()
        bundle = fit_model(train, level, groups, o)
        test["pred_xgboost"] = predict(bundle, test)
        for name, col in BASELINES.items():
            test[f"pred_{name}"] = test[col].astype(float)
        test["fold_origin"] = o
        test["mase_scale"] = insample_naive_scale(panel, level, o)
        parts.append(test[hier + ["origin_week", "horizon", "target_week", "target", "fold_origin",
                                  "mase_scale", "pred_xgboost"] + [f"pred_{b}" for b in BASELINES]])
        folds.append({"origin": o, "train_rows": bundle["train_rows"], "trees": bundle["n_trees"],
                      "train_target_weeks": bundle["train_target_weeks"], "test_rows": int(len(test))})
        if verbose:
            print(f"    fold origin {o.date()}: train rows {bundle['train_rows']:,}, trees {bundle['n_trees']}, "
                  f"test rows {len(test):,} ({time.time() - t0:.0f}s)")
    preds = pd.concat(parts, ignore_index=True)
    preds = preds.rename(columns={"target": "actual"})
    info = {"level": level, "folds": folds, "groups": groups,
            "test_target_weeks": [preds["target_week"].min(), preds["target_week"].max()]}
    return preds, info


def model_columns(preds: pd.DataFrame) -> list:
    return ["pred_xgboost"] + [f"pred_{b}" for b in BASELINES]


def summarise(preds: pd.DataFrame, with_mase: bool = True) -> dict:
    """Overall and by-horizon metrics for XGBoost and every baseline."""
    out = {}
    for col in model_columns(preds):
        name = col[len("pred_"):]
        scale = preds["mase_scale"] if (with_mase and "mase_scale" in preds) else None
        entry = {"overall": compute_metrics(preds["actual"], preds[col], scale), "by_horizon": {}}
        for h, g in preds.groupby("horizon"):
            entry["by_horizon"][int(h)] = compute_metrics(g["actual"], g[col], g["mase_scale"] if scale is not None else None)
        out[name] = entry
    return out


def best_baseline(summary: dict) -> str:
    cands = {n: summary[n]["overall"]["wape"] for n in BASELINES if summary[n]["overall"]["wape"] is not None}
    return min(cands, key=cands.get)


def aggregate_predictions(preds: pd.DataFrame, group_cols: list) -> pd.DataFrame:
    """Sum actuals and forecasts over series inside each group (same origin / horizon / target week)."""
    keys = group_cols + ["fold_origin", "origin_week", "horizon", "target_week"]
    cols = ["actual"] + model_columns(preds)
    return preds.groupby(keys, as_index=False)[cols].sum()


# ---------------------------------------------------------------------------
# Forecast-error statistics (feed the safety-stock calculation later)
# ---------------------------------------------------------------------------


def compute_error_stats(preds: pd.DataFrame) -> dict:
    """
    Held-out forecast error spread by horizon and by size of the forecast.
    RMSE is used because safety stock needs the standard deviation of forecast error.
    """
    err = preds["actual"] - preds["pred_xgboost"]
    edges = [0.0, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, float("inf")]
    bins = pd.cut(preds["pred_xgboost"], bins=edges, right=False, include_lowest=True)
    labels = [f"{edges[i]}-{edges[i + 1]}" for i in range(len(edges) - 1)]
    stats = {"edges": [e if np.isfinite(e) else None for e in edges], "bin_labels": labels,
             "rmse_by_horizon": {}, "rmse_by_horizon_and_bin": {}, "rows_by_horizon_and_bin": {},
             "note": "Held-out rolling-origin errors (actual - forecast) of the XGBoost model at the model grain."}
    for h, g in preds.assign(_err=err, _bin=bins).groupby("horizon"):
        stats["rmse_by_horizon"][int(h)] = float(np.sqrt((g["_err"] ** 2).mean()))
        row_r, row_n = [], []
        for b in bins.cat.categories:
            gb = g[g["_bin"] == b]
            row_n.append(int(len(gb)))
            row_r.append(float(np.sqrt((gb["_err"] ** 2).mean())) if len(gb) >= 30 else None)
        stats["rmse_by_horizon_and_bin"][int(h)] = row_r
        stats["rows_by_horizon_and_bin"][int(h)] = row_n
    return stats


# ---------------------------------------------------------------------------
# Grain selection
# ---------------------------------------------------------------------------


def choose_grain(results: dict) -> tuple:
    """
    Rule (fixed before looking at results):
      1. Candidates are the store-level grains whose XGBoost WAPE beats the best baseline
         WAPE (at their own grain) by at least MIN_IMPROVEMENT_OVER_BASELINE (relative).
      2. Compare candidates on a common footing: XGBoost WAPE after summing forecasts to
         store x division.
      3. Keep the FINEST candidate whose store x division WAPE is within SELECTION_TOLERANCE
         (relative) of the best candidate.
      4. If no candidate beats its baseline, keep the coarsest store-level grain and
         flag that the model does not beat a simple baseline.
    """
    order = list(cfg.COMPARISON_LEVELS)           # finest -> coarsest
    cands = []
    for lv in order:
        s = results[lv]["own_level"]
        bb = results[lv]["best_baseline"]
        model_wape = s["xgboost"]["overall"]["wape"]
        base_wape = s[bb]["overall"]["wape"]
        results[lv]["beats_best_baseline"] = bool(model_wape < base_wape * (1 - MIN_IMPROVEMENT_OVER_BASELINE))
        if results[lv]["beats_best_baseline"]:
            cands.append(lv)
    if not cands:
        return order[-1], "No store-level grain beat its best baseline; kept the coarsest grain.", False
    common = {lv: results[lv]["aggregated"]["store_division"]["xgboost"]["overall"]["wape"] for lv in cands}
    best = min(common.values())
    for lv in order:
        if lv in cands and common[lv] <= best * (1 + SELECTION_TOLERANCE):
            reason = (f"Finest grain whose store x division WAPE ({common[lv]:.3f}) is within "
                      f"{SELECTION_TOLERANCE:.0%} of the best candidate ({best:.3f}).")
            return lv, reason, True
    return cands[0], "Fallback to the first candidate.", True


# ---------------------------------------------------------------------------
# Final model, saving
# ---------------------------------------------------------------------------


def train_final(level: str, groups: list) -> dict:
    """Train on every labelled row up to the last complete week and save the artifacts."""
    table, panel = get_level_data(level)
    last_week = panel["week_start"].max()
    labelled = table[table["is_labelled"]]
    bundle = fit_model(labelled, level, groups, last_week)

    out_dir = os.path.join(MODEL_DIR, level)
    os.makedirs(out_dir, exist_ok=True)
    bundle["model"].save_model(os.path.join(out_dir, "xgb_model.json"))
    F.save_encoders(bundle["encoders"], os.path.join(out_dir, "encoders.json"))
    with open(os.path.join(out_dir, "feature_columns.json"), "w") as f:
        json.dump(bundle["columns"], f, indent=1)

    imp = bundle["model"].get_booster().get_score(importance_type="gain")
    imp_df = pd.DataFrame({"feature": bundle["columns"]})
    imp_df["importance_gain"] = imp_df["feature"].map(imp).fillna(0.0)
    total = imp_df["importance_gain"].sum()
    imp_df["importance_share"] = imp_df["importance_gain"] / total if total > 0 else 0.0
    imp_df = imp_df.sort_values("importance_gain", ascending=False)
    imp_df.to_csv(os.path.join(out_dir, "feature_importance.csv"), index=False)
    bundle["importance"] = imp_df
    bundle["last_week"] = last_week
    return bundle


def remove_legacy_artifacts() -> list:
    removed = []
    for name in LEGACY_FILES:
        path = os.path.join(cfg.ARTIFACT_DIR, name)
        if os.path.exists(path):
            os.remove(path)
            removed.append(name)
    return removed


def _py(obj):
    from src.data_prep import _py as conv
    return conv(obj)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main(argv=None):
    parser = argparse.ArgumentParser(description="Train and evaluate the weekly demand model.")
    parser.add_argument("--skip-ablation", action="store_true", help="Skip the feature-group ablation (faster)")
    args = parser.parse_args(argv)

    if not os.path.exists(cfg.PREP_META_FILE):
        print("ERROR: prepared data not found. Run this first:  python -m src.data_prep")
        sys.exit(1)
    os.makedirs(EVAL_DIR, exist_ok=True)
    with open(cfg.PREP_META_FILE) as f:
        meta = json.load(f)

    results = {}
    all_preds = {}
    for level in EVAL_LEVELS:
        print(f"\n=== Rolling-origin evaluation: {level} ===")
        preds, info = evaluate_level(level, TRAIN_GROUPS)
        all_preds[level] = preds
        own = summarise(preds, with_mase=True)
        agg = {}
        for name, cols in AGGREGATE_LEVELS.items():
            if all(c in preds.columns for c in cols):
                agg[name] = summarise(aggregate_predictions(preds, cols), with_mase=False)
        results[level] = {"info": info, "own_level": own, "best_baseline": best_baseline(own), "aggregated": agg}
        x = own["xgboost"]["overall"]
        b = own[results[level]["best_baseline"]]["overall"]
        print(f"    XGBoost  WAPE {x['wape']:.3f}  MAE {x['mae']:.3f}  RMSE {x['rmse']:.3f}  bias {x['bias_pct']:+.1%}  MASE {x['mase']:.3f}")
        print(f"    best baseline ({results[level]['best_baseline']})  WAPE {b['wape']:.3f}  MAE {b['mae']:.3f}")
        preds.to_parquet(os.path.join(EVAL_DIR, f"heldout_predictions_{level}.parquet"), index=False)

    chosen, reason, beats = choose_grain(results)
    print(f"\nKept grain: {chosen}\n  Reason: {reason}")

    # chain-wide product forecasts are supported only if that model beats its baseline
    cp = results["chain_product"]
    cp_x = cp["own_level"]["xgboost"]["overall"]["wape"]
    cp_b = cp["own_level"][cp["best_baseline"]]["overall"]["wape"]
    chain_product_supported = bool(cp_x < cp_b * (1 - MIN_IMPROVEMENT_OVER_BASELINE))
    print(f"Chain-wide product model supported: {chain_product_supported} (WAPE {cp_x:.3f} vs best baseline {cp_b:.3f})")

    ablation = {}
    if not args.skip_ablation:
        print(f"\n=== Feature-group ablation on '{chosen}' (information only; the feature set was not tuned on test) ===")
        variants = {
            "used_groups": TRAIN_GROUPS,
            "plus_calendar": TRAIN_GROUPS + ["calendar"],
            "without_inventory": [g for g in TRAIN_GROUPS if g != "inventory"],
            "without_price": [g for g in TRAIN_GROUPS if g != "price"],
            "demand_history_only": ["demand", "history", "horizon"],
        }
        for name, groups in variants.items():
            if groups == TRAIN_GROUPS:
                p = all_preds[chosen]
            else:
                print(f"  variant: {name}")
                p, _ = evaluate_level(chosen, groups, verbose=False)
            m = compute_metrics(p["actual"], p["pred_xgboost"], p["mase_scale"])
            ablation[name] = {"groups": groups, **m}
            print(f"    {name:22s} WAPE {m['wape']:.3f}  MAE {m['mae']:.3f}  RMSE {m['rmse']:.3f}  MASE {m['mase']:.3f}")

    print(f"\n=== Training the final '{chosen}' model on all data up to {meta['last_complete_week_start']} ===")
    bundle = train_final(chosen, TRAIN_GROUPS)
    error_stats = compute_error_stats(all_preds[chosen])
    error_stats["level"] = chosen

    final_chain_product = None
    if chain_product_supported:
        print("=== Training the final chain-wide product model ===")
        final_chain_product = train_final("chain_product", TRAIN_GROUPS)
        cp_stats = compute_error_stats(all_preds["chain_product"])
        cp_stats["level"] = "chain_product"
        with open(os.path.join(EVAL_DIR, "error_stats_chain_product.json"), "w") as f:
            json.dump(_py(cp_stats), f, indent=1)

    removed = remove_legacy_artifacts()
    if removed:
        print(f"Removed old repository artifacts: {removed}")

    report = {
        "data_files": {"sales": meta["sales_file"], "inventory": meta["inventory_file"]},
        "data_window": {"first_week": meta["first_week_start"], "last_complete_week": meta["last_complete_week_start"],
                        "inventory_snapshot_as_of": meta["inventory_snapshot_as_of"]},
        "evaluation_design": {
            "type": "rolling-origin, chronological, expanding window, horizon 1-4 weeks",
            "fold_origins": fold_origins(pd.Timestamp(meta["last_complete_week_start"])),
            "test_target_weeks": results[chosen]["info"]["test_target_weeks"],
            "validation_weeks_for_early_stopping": VALIDATION_WEEKS,
            "baselines": {k: f"feature '{v}'" for k, v in BASELINES.items()},
            "seasonal_naive": "Not available: the data covers under one year (about 46 weeks).",
            "mase_scale": "Pooled in-sample one-week naive MAE using weeks up to each fold origin.",
            "note": "Metrics are held-out. The final model is retrained on all data afterwards.",
        },
        "xgboost_params": XGB_PARAMS,
        "feature_groups": TRAIN_GROUPS,
        "grain_selection": {"chosen": chosen, "reason": reason, "model_beats_best_baseline": beats,
                            "min_improvement_over_baseline": MIN_IMPROVEMENT_OVER_BASELINE,
                            "tolerance": SELECTION_TOLERANCE},
        "chain_product_model_supported": chain_product_supported,
        "results_by_grain": results,
        "ablation": ablation,
        "final_model": {"level": chosen, "trees": bundle["n_trees"], "train_rows": bundle["train_rows"],
                        "train_target_weeks": bundle["train_target_weeks"]},
    }
    with open(os.path.join(EVAL_DIR, "evaluation_report.json"), "w") as f:
        json.dump(_py(report), f, indent=1)
    with open(os.path.join(EVAL_DIR, "error_stats.json"), "w") as f:
        json.dump(_py(error_stats), f, indent=1)
    with open(os.path.join(MODEL_DIR, "active_model.json"), "w") as f:
        json.dump(_py({"level": chosen, "chain_product_model": "chain_product" if final_chain_product else None,
                       "trained_through_week": bundle["last_week"],
                       "model_beats_best_baseline": beats,
                       "best_baseline": results[chosen]["best_baseline"]}), f, indent=1)

    print("\nTop features of the final model (importance = share of total gain; this is NOT an accuracy metric):")
    print(bundle["importance"].head(8).to_string(index=False))
    print(f"\nDONE. Files saved in {EVAL_DIR} and {MODEL_DIR}")


if __name__ == "__main__":
    main()