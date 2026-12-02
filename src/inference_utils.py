"""
Forecasting and inventory-recommendation logic (used by the dashboard in app.py).

Run from the project root (the folder that contains app.py), AFTER Phases 1 and 2:

    python -m src.inference_utils              # builds forecasts + stock tables (needed once)
    python -m src.inference_utils --selftest   # checks the maths with small made-up examples

Two layers
----------
1. HEAVY, run once:  generate_all()
   Forecasts the next 4 weeks with the trained model, summarises the historical stock
   snapshot and writes everything to artifacts/forecasts/.
2. LIGHT, run live in the app:  build_series_recommendations()
   Turns the saved forecasts + stock into alerts, safety stock and reorder suggestions for
   the lead time / service level the user chooses.

ASSUMPTIONS (also shown in the dashboard)
-----------------------------------------
* The inventory is a HISTORICAL snapshot (records valid on the last data date). It is not live stock.
* Lead time and review period are user assumptions. The data holds no purchase orders or lead times.
* Stock already on order is unknown and ignored, so suggestions can over-order if orders are pending.
* Demand inside a week is spread evenly over its days. Week 1 of the forecast is partly over by the
  snapshot date, so only its remaining days are counted against the snapshot stock.
* Safety stock = z x forecast-error spread. The spread comes from HELD-OUT errors of this model
  (by horizon and forecast size) and weekly errors are treated as independent.
* Item-level numbers are an ALLOCATION of the series forecast by each item's share of the last
  13 weeks of sales. They are not separate item forecasts.
* A missing inventory record means stock is UNKNOWN. It is never treated as zero. Items without a
  record are left out of BOTH sides of the comparison (their stock and their share of demand), so
  stock and demand are always compared like with like.
* Negative stock records are kept and flagged; they count as 0 units available for cover maths.
* Demand means gross units sold. Sales are not true demand when an item is out of stock, and
  returns are not netted off.
"""

import argparse
import json
import math
import os
import sys
from dataclasses import dataclass
from statistics import NormalDist

import numpy as np
import pandas as pd
import xgboost as xgb

from src import config as cfg
from src import features as F
from src.data_prep import latest_inventory_snapshot

# ---------------------------------------------------------------------------
# Paths and constants
# ---------------------------------------------------------------------------
MODEL_DIR = os.path.join(cfg.ARTIFACT_DIR, "models")
EVAL_DIR = os.path.join(cfg.ARTIFACT_DIR, "evaluation")
FORECAST_DIR = os.path.join(cfg.ARTIFACT_DIR, "forecasts")
ACTIVE_MODEL_FILE = os.path.join(MODEL_DIR, "active_model.json")
EVALUATION_REPORT_FILE = os.path.join(EVAL_DIR, "evaluation_report.json")
ERROR_STATS_FILE = os.path.join(EVAL_DIR, "error_stats.json")
SERIES_STOCK_FILE = os.path.join(FORECAST_DIR, "series_stock.parquet")
ITEM_STOCK_FILE = os.path.join(FORECAST_DIR, "item_stock.parquet")
FORECAST_META_FILE = os.path.join(FORECAST_DIR, "forecast_meta.json")


def forecast_file(name: str) -> str:
    return os.path.join(FORECAST_DIR, f"forecast_{name}.parquet")


DEFAULT_OVERSTOCK_WEEKS = 26      # cover above this many weeks = overstock (adjustable in the app)
RECENT_ACTIVITY_WEEKS = 13        # window for "recently sold" items and demand shares
MIN_WEEKLY_DEMAND = 0.05          # below this forecast (units/week) a series counts as "No demand"
# "No demand" also applies to a series with no sales at all in the last 13 weeks: there is no recent
# evidence to base an order on, and no item to assign it to.
HORIZONS = list(range(1, cfg.HORIZON_WEEKS + 1))

STATUS_ORDER = ["Critical", "Warning", "Healthy", "Overstock", "No demand", "Unknown"]

ASSUMPTIONS = [
    "Stock is a HISTORICAL snapshot (records valid on the last data date). It is not live inventory.",
    "Lead time and review period are your assumptions: the data has no purchase orders or lead times.",
    "Stock already on order is unknown and ignored, so suggestions can over-order if orders are pending.",
    "Demand inside a week is spread evenly over its days; only the part of week 1 after the snapshot date is counted.",
    "Safety stock = z x forecast-error spread, taken from held-out errors of this model by horizon and forecast size; weekly errors are assumed independent.",
    "Item-level figures are an allocation of the series forecast by each item's share of the last 13 weeks of sales, not separate item forecasts.",
    "A missing inventory record means stock is UNKNOWN, never zero. Such items are left out of both stock and demand in the recommendation, so the two are compared like with like.",
    "Negative stock records are kept and flagged; they count as 0 units available for cover calculations.",
    "Demand = gross units sold. Sales understate demand when an item is out of stock, and returns are not netted off.",
]


# ---------------------------------------------------------------------------
# Planning parameters
# ---------------------------------------------------------------------------


@dataclass
class PlanningParams:
    lead_time_weeks: float = cfg.DEFAULT_LEAD_TIME_WEEKS
    review_period_weeks: float = cfg.DEFAULT_REVIEW_PERIOD_WEEKS
    service_level: float = cfg.DEFAULT_SERVICE_LEVEL
    overstock_weeks: float = DEFAULT_OVERSTOCK_WEEKS

    def lead_days(self) -> int:
        return int(round(7 * self.lead_time_weeks))

    def plan_days(self) -> int:
        return int(round(7 * (self.lead_time_weeks + self.review_period_weeks)))

    def z_value(self) -> float:
        return NormalDist().inv_cdf(self.service_level)

    def validate(self, max_days: int) -> None:
        if self.lead_time_weeks <= 0 or self.review_period_weeks <= 0:
            raise ValueError("Lead time and review period must be greater than zero.")
        if not (0.5 <= self.service_level < 1.0):
            raise ValueError("Service level must be at least 0.50 and below 1.00.")
        if self.overstock_weeks <= 0:
            raise ValueError("The overstock threshold must be greater than zero.")
        if self.plan_days() > max_days:
            raise ValueError(
                f"Lead time + review period = {self.plan_days()} days, but the 4-week forecast covers only "
                f"{max_days} days after the stock snapshot. Use a shorter lead time or review period "
                f"(together at most {max_days // 7} weeks)."
            )


# ---------------------------------------------------------------------------
# Loading models and artifacts
# ---------------------------------------------------------------------------


def _need(path: str, hint: str) -> None:
    if not os.path.exists(path):
        raise FileNotFoundError(f"Missing file: {path}\nFix: {hint}")


def load_active_model_info() -> dict:
    _need(ACTIVE_MODEL_FILE, "run  python -m src.train_model")
    with open(ACTIVE_MODEL_FILE) as f:
        return json.load(f)


def load_model_bundle(level: str) -> dict:
    """Model, category encoders and feature list saved by train_model.py."""
    folder = os.path.join(MODEL_DIR, level)
    _need(os.path.join(folder, "xgb_model.json"), "run  python -m src.train_model")
    model = xgb.XGBRegressor()
    model.load_model(os.path.join(folder, "xgb_model.json"))
    encoders = F.load_encoders(os.path.join(folder, "encoders.json"))
    with open(os.path.join(folder, "feature_columns.json")) as f:
        columns = json.load(f)
    return {"model": model, "encoders": encoders, "columns": columns, "level": level}


def predict_with_bundle(bundle: dict, table: pd.DataFrame) -> np.ndarray:
    enc = F.apply_encoders(table, bundle["encoders"])
    missing = [c for c in bundle["columns"] if c not in enc.columns]
    if missing:
        raise ValueError(f"Feature columns missing at prediction time: {missing}")
    return np.clip(bundle["model"].predict(enc[bundle["columns"]]), 0.0, None)


def sigma_for(forecast: np.ndarray, horizon: int, error_stats: dict) -> np.ndarray:
    """
    Typical forecast error (RMSE, units) for a weekly forecast of a given size and horizon,
    from held-out errors. Sparse forecast-size bins fall back to the horizon-level RMSE.
    """
    edges = np.array([np.inf if e is None else e for e in error_stats["edges"]], dtype=float)
    h_key = str(horizon)
    base = float(error_stats["rmse_by_horizon"][h_key])
    by_bin = error_stats["rmse_by_horizon_and_bin"][h_key]
    bin_idx = np.clip(np.digitize(forecast, edges[1:-1], right=False), 0, len(by_bin) - 1)
    vals = np.array([base if v is None else float(v) for v in by_bin], dtype=float)
    return vals[bin_idx]


# ---------------------------------------------------------------------------
# Forecast generation (heavy, run once)
# ---------------------------------------------------------------------------


def generate_forecast_for_level(level: str, error_stats: dict) -> tuple:
    """Forecast weeks 1-4 after the last complete week for every series of one grain."""
    table = F.build_level_feature_table(level)
    panel = pd.read_parquet(cfg.panel_file(level))
    origin = panel["week_start"].max()
    rows = table[table["origin_week"] == origin].copy()
    if rows.empty or rows["is_labelled"].any():
        raise RuntimeError("Unexpected feature table: forecast rows should have no known target yet.")
    bundle = load_model_bundle(level)
    rows["forecast_units"] = predict_with_bundle(bundle, rows)
    sigma = np.zeros(len(rows))
    for h in HORIZONS:
        m = (rows["horizon"] == h).to_numpy()
        sigma[m] = sigma_for(rows.loc[m, "forecast_units"].to_numpy(), h, error_stats)
    rows["typical_error_units"] = sigma
    hier = [c for c in ["store", "product_no", "subcategory", "category", "division"] if c in rows.columns]
    out = rows[hier + ["origin_week", "horizon", "target_week", "forecast_units", "typical_error_units"]]
    return out.sort_values(hier + ["horizon"]).reset_index(drop=True), origin


def aggregate_forecast(forecast: pd.DataFrame, group_cols: list) -> pd.DataFrame:
    """Sum series forecasts into chain-wide groups (errors are not additive, so none are shown)."""
    keys = group_cols + ["origin_week", "horizon", "target_week"]
    return forecast.groupby(keys, as_index=False)["forecast_units"].sum()


# ---------------------------------------------------------------------------
# Stock tables from the historical snapshot
# ---------------------------------------------------------------------------


def build_stock_tables(level: str, snapshot_date: pd.Timestamp, last_week: pd.Timestamp) -> tuple:
    """
    Returns (item_stock, series_stock).

    item_stock: one row per store-product that has a snapshot record OR sold in the last 13 weeks.
    series_stock: one row per forecasting series with stock totals, data-quality counts and recent demand.
    """
    keys = cfg.LEVELS[level]
    inv = pd.read_parquet(cfg.INVENTORY_CLEAN_FILE)
    sales = pd.read_parquet(cfg.SALES_CLEAN_FILE, columns=[
        "txn_date", "store", "product_no", "subcategory", "category", "division", "is_return", "qty"])
    snap = latest_inventory_snapshot(inv, snapshot_date)

    win_start = last_week - pd.Timedelta(weeks=RECENT_ACTIVITY_WEEKS - 1)
    win_end = last_week + pd.Timedelta(days=6)
    recent = sales[(sales["txn_date"] >= win_start) & (sales["txn_date"] <= win_end)
                   & (sales["is_return"] == 0) & (sales["qty"] > 0)]
    units = recent.groupby(["store", "product_no"], as_index=False)["qty"].sum().rename(columns={"qty": "units_13w"})
    hier_cols = ["subcategory", "category", "division"]
    recent_hier = recent.drop_duplicates(["store", "product_no"])[["store", "product_no"] + hier_cols]

    snap_cols = ["store", "product_no", "qty_on_hand", "qty_available", "negative_on_hand",
                 "unit_price", "stock_status"] + hier_cols
    items = snap[snap_cols].merge(units, on=["store", "product_no"], how="outer")
    items = items.merge(recent_hier, on=["store", "product_no"], how="left", suffixes=("", "_recent"))
    for c in hier_cols:
        items[c] = items[c].where(items[c].notna(), items[f"{c}_recent"])
        items = items.drop(columns=[f"{c}_recent"])
    items["units_13w"] = items["units_13w"].fillna(0.0)

    items["inventory_known"] = items["qty_on_hand"].notna()
    items["negative_on_hand"] = items["negative_on_hand"].astype("boolean").fillna(False).astype(bool)
    items["qty_available"] = items["qty_available"].astype(float)
    items["stock_state"] = np.select(
        [~items["inventory_known"], items["negative_on_hand"], items["qty_on_hand"] == 0],
        ["No inventory record", "Negative record (verify)", "Out of stock"],
        default="In stock",
    )
    series_units = items.groupby(keys)["units_13w"].transform("sum")
    items["share_of_series_13w"] = np.where(series_units > 0, items["units_13w"] / series_units, 0.0)
    items["snapshot_as_of"] = pd.Timestamp(snapshot_date)

    items["_known"] = items["inventory_known"].astype(int)
    items["_instock"] = (items["qty_on_hand"] > 0).astype(int)
    items["_zero"] = (items["qty_on_hand"] == 0).astype(int)
    items["_neg"] = items["negative_on_hand"].astype(int)
    items["_unknown_recent"] = ((~items["inventory_known"]) & (items["units_13w"] > 0)).astype(int)
    items["_known_units"] = np.where(items["inventory_known"], items["units_13w"], 0.0)
    price = items["unit_price"].where(items["unit_price"] > 0, 0.0)
    items["_value"] = items["qty_available"].fillna(0.0) * price

    extra = [c for c in ["store", "subcategory", "category", "division"] if c not in keys]
    agg = {"known_items": ("_known", "sum"), "items_in_stock": ("_instock", "sum"),
           "items_out_of_stock": ("_zero", "sum"), "items_negative": ("_neg", "sum"),
           "unknown_items_recently_sold": ("_unknown_recent", "sum"),
           "stock_units": ("qty_available", "sum"), "stock_selling_value": ("_value", "sum"),
           "units_13w": ("units_13w", "sum"), "_known_units_13w": ("_known_units", "sum")}
    for c in extra:
        if c in items.columns:
            agg[c] = (c, "first")
    series = items.groupby(keys, as_index=False).agg(**agg)
    series["stock_data_incomplete"] = series["unknown_items_recently_sold"] > 0
    # share of the last 13 weeks' sales that comes from items WITH a stock record (1.0 if nothing sold)
    series["known_demand_share"] = np.where(series["units_13w"] > 0,
                                            series["_known_units_13w"] / series["units_13w"], 1.0)
    series = series.drop(columns=["_known_units_13w"])
    series.loc[series["known_items"] == 0, "stock_units"] = np.nan      # no record at all = unknown, not zero
    series.loc[series["known_items"] == 0, "stock_selling_value"] = np.nan

    panel = pd.read_parquet(cfg.panel_file(level))
    last4 = panel[panel["week_start"] > last_week - pd.Timedelta(weeks=4)].groupby(keys, as_index=False)["units"].sum()
    last4 = last4.rename(columns={"units": "units_last_4w"})
    last13 = panel[panel["week_start"] > last_week - pd.Timedelta(weeks=RECENT_ACTIVITY_WEEKS)] \
        .groupby(keys, as_index=False)["units"].sum().rename(columns={"units": "units_last_13w_panel"})
    series = series.merge(last4, on=keys, how="outer").merge(last13, on=keys, how="outer")
    count_cols = ["known_items", "items_in_stock", "items_out_of_stock", "items_negative",
                  "unknown_items_recently_sold"]
    unit_cols = ["units_13w", "units_last_4w", "units_last_13w_panel"]
    series[count_cols] = series[count_cols].fillna(0).astype(int)
    series[unit_cols] = series[unit_cols].fillna(0.0).astype(float)
    series["stock_data_incomplete"] = series["stock_data_incomplete"].fillna(False).astype(bool)
    series["known_demand_share"] = series["known_demand_share"].fillna(1.0)
    return items, series


# ---------------------------------------------------------------------------
# Recommendation maths (light, run live)
# ---------------------------------------------------------------------------


def week_bounds(origin_week: pd.Timestamp, snapshot_date: pd.Timestamp) -> list:
    """
    For forecast weeks 1..4: (start_offset, end_offset) in days AFTER the snapshot date that each
    week still covers. Week 1 is partly over at the snapshot date, so its start offset is 0.
    """
    bounds = []
    for h in HORIZONS:
        week_end = origin_week + pd.Timedelta(days=7 * h + 6)
        end_off = (week_end - pd.Timestamp(snapshot_date)).days
        bounds.append((max(0, end_off - 7), end_off))
    return bounds


def window_weights(bounds: list, days: int) -> np.ndarray:
    """Share of each forecast week's demand that falls inside the first `days` days after the snapshot."""
    return np.array([max(0.0, min(days, e) - s) / 7.0 for s, e in bounds], dtype=float)


def forecast_wide(forecast: pd.DataFrame, keys: list) -> pd.DataFrame:
    """One row per series with f1..f4 (forecast units) and s1..s4 (typical error units)."""
    w = forecast.pivot_table(index=keys, columns="horizon",
                             values=["forecast_units", "typical_error_units"], aggfunc="first")
    w.columns = [f"f{h}" if a == "forecast_units" else f"s{h}" for a, h in w.columns]
    return w.reset_index()


def allocate_integer(total: int, weights) -> np.ndarray:
    """Split a whole number of units across items by weight (largest-remainder rule)."""
    w = np.asarray(weights, dtype=float)
    out = np.zeros(len(w), dtype=int)
    total = int(total)
    if total <= 0 or w.sum() <= 0:
        return out
    raw = total * w / w.sum()
    out = np.floor(raw).astype(int)
    left = total - int(out.sum())
    if left > 0:
        order = np.argsort(-(raw - out), kind="stable")
        out[order[:left]] += 1
    return out


def build_series_recommendations(forecast: pd.DataFrame, series_stock: pd.DataFrame, level: str,
                                 params: PlanningParams, bounds: list) -> pd.DataFrame:
    """
    Alerts, safety stock and reorder suggestions per forecasting series.

    Policy (a simple 's, S' rule):
      reorder point   = demand over the lead time + safety stock
      order-up-to     = demand over (lead time + review period) + safety stock over that window
      suggested order = order-up-to - stock on hand, but only when stock <= reorder point
    """
    keys = cfg.LEVELS[level]
    max_days = bounds[-1][1]
    params.validate(max_days)

    wide = forecast_wide(forecast, keys)
    df = series_stock.merge(wide, on=keys, how="inner")
    Fm_total = df[[f"f{h}" for h in HORIZONS]].to_numpy(dtype=float)
    Sm_total = df[[f"s{h}" for h in HORIZONS]].to_numpy(dtype=float)
    # Compare like with like: only items WITH a stock record count on the demand side as well.
    share = df["known_demand_share"].to_numpy(dtype=float)
    Fm = Fm_total * share[:, None]
    Sm = Sm_total * np.sqrt(share)[:, None]

    w_lead = window_weights(bounds, params.lead_days())
    w_plan = window_weights(bounds, params.plan_days())
    w_all = window_weights(bounds, max_days)
    z = params.z_value()

    df["forecast_next_4w"] = Fm_total.sum(axis=1)
    df["avg_weekly_demand_series"] = (Fm_total @ w_all) / (max_days / 7.0)      # whole series
    df["avg_weekly_demand"] = (Fm @ w_all) / (max_days / 7.0)                   # items with a stock record
    df["lead_time_demand"] = Fm @ w_lead
    sigma_lead = np.sqrt((Sm ** 2) @ w_lead)
    sigma_plan = np.sqrt((Sm ** 2) @ w_plan)
    df["safety_stock"] = z * sigma_lead
    df["reorder_point"] = df["lead_time_demand"] + df["safety_stock"]
    df["order_up_to"] = (Fm @ w_plan) + z * sigma_plan

    stock = df["stock_units"].to_numpy(dtype=float)
    weekly = df["avg_weekly_demand"].to_numpy(dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        df["weeks_of_cover"] = np.where(weekly >= MIN_WEEKLY_DEMAND, stock / weekly, np.nan)

    unknown = df["known_items"].to_numpy() == 0
    no_demand = (weekly < MIN_WEEKLY_DEMAND) | (df["units_13w"].to_numpy(dtype=float) <= 0)
    status = np.select(
        [unknown,
         no_demand,
         stock <= 0,
         stock < df["lead_time_demand"].to_numpy(),
         stock <= df["reorder_point"].to_numpy(),
         df["weeks_of_cover"].to_numpy() > params.overstock_weeks],
        ["Unknown", "No demand", "Critical", "Critical", "Warning", "Overstock"],
        default="Healthy",
    )
    df["status"] = status
    needs_order = np.isin(status, ["Critical", "Warning"])
    gap = np.where(np.isnan(stock), 0.0, df["order_up_to"].to_numpy() - stock)
    df["suggested_order_units"] = np.where(needs_order, np.ceil(np.clip(gap, 0, None)), 0).astype(int)

    notes = []
    for inc, unk, neg, st in zip(df["stock_data_incomplete"], df["unknown_items_recently_sold"],
                                 df["items_negative"], status):
        parts = []
        if st == "Unknown":
            parts.append("No inventory record for this group: stock unknown (not zero)")
        elif inc:
            parts.append(f"{int(unk)} recently sold item(s) have no inventory record and are left out of stock and demand here")
        if neg:
            parts.append(f"{int(neg)} negative stock record(s) counted as 0 - verify")
        notes.append("; ".join(parts))
    df["data_note"] = notes
    df["status"] = pd.Categorical(df["status"], categories=STATUS_ORDER, ordered=True)
    return df.sort_values(["status", "suggested_order_units"], ascending=[True, False]).reset_index(drop=True)


def item_view(series_key: dict, series_row: pd.Series, items: pd.DataFrame, level: str,
              params: PlanningParams) -> pd.DataFrame:
    """Items inside one series with stock state, demand share and an allocated order suggestion."""
    mask = pd.Series(True, index=items.index)
    for k in cfg.LEVELS[level]:
        mask &= items[k] == series_key[k]
    sub = items[mask].copy()
    weekly = float(series_row["avg_weekly_demand_series"])
    sub["item_weekly_demand"] = sub["share_of_series_13w"] * weekly
    with np.errstate(divide="ignore", invalid="ignore"):
        cover = sub["qty_available"] / sub["item_weekly_demand"]
    sub["item_weeks_of_cover"] = np.where(sub["inventory_known"] & ~sub["negative_on_hand"]
                                          & (sub["item_weekly_demand"] > 0), cover, np.nan)
    # the order is split only across items whose stock is known (same basis as the series calculation)
    order_weights = np.where(sub["inventory_known"], sub["share_of_series_13w"], 0.0)
    sub["suggested_order_units"] = allocate_integer(int(series_row["suggested_order_units"]), order_weights)
    alert = np.select(
        [sub["negative_on_hand"],
         (~sub["inventory_known"]) & (sub["units_13w"] > 0),
         sub["inventory_known"] & (sub["qty_on_hand"] == 0) & (sub["units_13w"] > 0),
         sub["inventory_known"] & (sub["item_weeks_of_cover"] < params.lead_time_weeks)],
        ["Negative record - verify", "No inventory record", "Out of stock", "Low cover"],
        default="",
    )
    sub["item_alert"] = alert
    cols = ["store", "product_no", "subcategory", "category", "division", "stock_state", "qty_on_hand",
            "stock_status", "unit_price", "units_13w", "share_of_series_13w", "item_weekly_demand",
            "item_weeks_of_cover", "item_alert", "suggested_order_units"]
    return sub[[c for c in cols if c in sub.columns]].sort_values(
        ["share_of_series_13w", "units_13w"], ascending=False).reset_index(drop=True)


# ---------------------------------------------------------------------------
# Build everything / load everything
# ---------------------------------------------------------------------------


def _json_safe(obj):
    from src.data_prep import _py
    return _py(obj)


def generate_all() -> dict:
    """Heavy step. Writes forecasts, stock tables and metadata to artifacts/forecasts/."""
    info = load_active_model_info()
    _need(ERROR_STATS_FILE, "run  python -m src.train_model")
    _need(cfg.PREP_META_FILE, "run  python -m src.data_prep")
    with open(ERROR_STATS_FILE) as f:
        error_stats = json.load(f)
    with open(cfg.PREP_META_FILE) as f:
        prep = json.load(f)
    os.makedirs(FORECAST_DIR, exist_ok=True)

    level = info["level"]
    snapshot = pd.Timestamp(prep["inventory_snapshot_as_of"])
    print(f"Forecasting with the '{level}' model ...")
    fc, origin = generate_forecast_for_level(level, error_stats)
    fc.to_parquet(forecast_file(level), index=False)
    print(f"  {fc.drop_duplicates(cfg.LEVELS[level]).shape[0]:,} series x {len(HORIZONS)} weeks "
          f"(weeks starting {fc['target_week'].min().date()} to {fc['target_week'].max().date()})")

    written = [level]
    for name, cols in [("chain_subcategory", ["subcategory"]), ("chain_category", ["category"]),
                       ("chain_division", ["division"])]:
        if all(c in fc.columns for c in cols) and not (set(cfg.LEVELS[level]) <= set(cols)):
            aggregate_forecast(fc, cols).to_parquet(forecast_file(name), index=False)
            written.append(name)

    chain_product_written = False
    if info.get("chain_product_model"):
        print("Forecasting with the chain-wide product model ...")
        cp_stats_path = os.path.join(EVAL_DIR, "error_stats_chain_product.json")
        with open(cp_stats_path) as f:
            cp_stats = json.load(f)
        cp, _ = generate_forecast_for_level("chain_product", cp_stats)
        cp.to_parquet(forecast_file("chain_product"), index=False)
        written.append("chain_product")
        chain_product_written = True

    print("Summarising the historical stock snapshot ...")
    items, series = build_stock_tables(level, snapshot, origin)
    items.to_parquet(ITEM_STOCK_FILE, index=False)
    series.to_parquet(SERIES_STOCK_FILE, index=False)

    bounds = week_bounds(origin, snapshot)
    meta = {
        "level": level,
        "series_keys": cfg.LEVELS[level],
        "origin_week": origin,
        "forecast_weeks": [fc["target_week"].min(), fc["target_week"].max()],
        "inventory_snapshot_as_of": snapshot,
        "snapshot_label": f"Historical inventory snapshot as of {snapshot.date()} (not live stock)",
        "week_bounds_days_after_snapshot": bounds,
        "max_planning_days": bounds[-1][1],
        "forecast_files": written,
        "chain_product_forecast": chain_product_written,
        "model_beats_best_baseline": info.get("model_beats_best_baseline"),
        "assumptions": ASSUMPTIONS,
        "recent_activity_weeks": RECENT_ACTIVITY_WEEKS,
    }
    with open(FORECAST_META_FILE, "w") as f:
        json.dump(_json_safe(meta), f, indent=2)

    params = PlanningParams()
    rec = build_series_recommendations(fc, series, level, params, bounds)
    print(f"\nPreview with defaults (lead time {params.lead_time_weeks:g} wk, review {params.review_period_weeks:g} wk, "
          f"service level {params.service_level:.0%}):")
    print(rec["status"].value_counts().reindex(STATUS_ORDER).fillna(0).astype(int).to_string())
    print(f"  Suggested order units in total: {int(rec['suggested_order_units'].sum()):,}")
    print(f"\nDONE. Files saved in {FORECAST_DIR}")
    return meta


def load_forecast_artifacts() -> dict:
    """Everything the dashboard needs, read from disk."""
    _need(FORECAST_META_FILE, "run  python -m src.inference_utils")
    with open(FORECAST_META_FILE) as f:
        meta = json.load(f)
    for k in ["origin_week", "inventory_snapshot_as_of"]:
        meta[k] = pd.Timestamp(meta[k])
    meta["forecast_weeks"] = [pd.Timestamp(x) for x in meta["forecast_weeks"]]
    level = meta["level"]

    art = {"meta": meta, "level": level, "keys": cfg.LEVELS[level]}
    art["forecast"] = pd.read_parquet(forecast_file(level))
    art["series_stock"] = pd.read_parquet(SERIES_STOCK_FILE)
    art["item_stock"] = pd.read_parquet(ITEM_STOCK_FILE)
    art["panel"] = pd.read_parquet(cfg.panel_file(level))
    art["chain"] = {}
    for name in meta["forecast_files"]:
        if name != level and name != "chain_product":
            art["chain"][name] = pd.read_parquet(forecast_file(name))
    art["chain_product"] = pd.read_parquet(forecast_file("chain_product")) if meta["chain_product_forecast"] else None
    with open(ERROR_STATS_FILE) as f:
        art["error_stats"] = json.load(f)
    with open(EVALUATION_REPORT_FILE) as f:
        art["evaluation"] = json.load(f)
    heldout = os.path.join(EVAL_DIR, f"heldout_predictions_{level}.parquet")
    art["heldout"] = pd.read_parquet(heldout) if os.path.exists(heldout) else None
    imp = os.path.join(MODEL_DIR, level, "feature_importance.csv")
    art["importance"] = pd.read_csv(imp) if os.path.exists(imp) else None
    art["bounds"] = [tuple(b) for b in meta["week_bounds_days_after_snapshot"]]
    return art


def recommendations(art: dict, params: PlanningParams) -> pd.DataFrame:
    """Convenience wrapper used by the dashboard."""
    return build_series_recommendations(art["forecast"], art["series_stock"], art["level"], params, art["bounds"])


# ---------------------------------------------------------------------------
# Self-test with small made-up examples (needs no data files)
# ---------------------------------------------------------------------------


def run_selftest() -> bool:
    ok = True

    def check(name, cond):
        nonlocal ok
        print(f"  {'PASS' if cond else 'FAIL'}: {name}")
        ok &= bool(cond)

    bounds = [(0, 2), (2, 9), (9, 16), (16, 23)]
    flat = np.array([[7.0, 7.0, 7.0, 7.0]])
    check("14 days of a flat 1 unit/day forecast = 14 units", abs((flat @ window_weights(bounds, 14))[0] - 14) < 1e-9)
    check("whole 23-day window = 23 units", abs((flat @ window_weights(bounds, 23))[0] - 23) < 1e-9)
    check("1 day = 1 unit", abs((flat @ window_weights(bounds, 1))[0] - 1) < 1e-9)
    sig = np.full((1, 4), 2.0)
    check("error spread over 14 days = sqrt(8)", abs(np.sqrt((sig ** 2) @ window_weights(bounds, 14))[0] - math.sqrt(8)) < 1e-9)
    check("z for 95% is 1.645", abs(PlanningParams(service_level=0.95).z_value() - 1.6449) < 1e-3)
    check("week bounds for origin 2026-04-13, snapshot 2026-04-24",
          week_bounds(pd.Timestamp("2026-04-13"), pd.Timestamp("2026-04-24")) == bounds)

    a = allocate_integer(5, [0.5, 0.3, 0.2])
    check("integer allocation of 5 units over weights 0.5/0.3/0.2 = 3/1/1", list(a) == [3, 1, 1])
    check("zero weights or zero total allocate nothing",
          allocate_integer(5, [0, 0]).sum() == 0 and allocate_integer(0, [1, 2]).sum() == 0)

    try:
        PlanningParams(lead_time_weeks=3, review_period_weeks=1).validate(23)
        check("too-long lead time + review is rejected", False)
    except ValueError:
        check("too-long lead time + review is rejected", True)
    PlanningParams().validate(23)
    check("default parameters are accepted", True)

    stats = {"edges": [0.0, 1.0, 4.0, None], "rmse_by_horizon": {"1": 1.5},
             "rmse_by_horizon_and_bin": {"1": [0.5, None, 3.0]}}
    got = sigma_for(np.array([0.2, 2.0, 9.0]), 1, stats)
    check("error spread lookup uses the bin, and falls back when the bin is sparse",
          list(np.round(got, 3)) == [0.5, 1.5, 3.0])

    # recommendation behaviour on five made-up series
    level = "store_division"
    keys = cfg.LEVELS[level]
    names = ["Out-of-stock", "Plenty", "NoRecord", "NoDemand", "NegativeOnly"]
    fc_rows = []
    for n in names:
        weekly = 0.0 if n == "NoDemand" else 7.0
        for h in HORIZONS:
            fc_rows.append({"store": "S1", "division": n, "origin_week": pd.Timestamp("2026-04-13"), "horizon": h,
                            "target_week": pd.Timestamp("2026-04-13") + pd.Timedelta(days=7 * h),
                            "forecast_units": weekly, "typical_error_units": 2.0})
    fc = pd.DataFrame(fc_rows)
    stock = pd.DataFrame({
        "store": "S1", "division": names,
        "known_items": [3, 3, 0, 3, 2], "items_in_stock": [0, 3, 0, 3, 0], "items_out_of_stock": [3, 0, 0, 0, 0],
        "items_negative": [0, 0, 0, 0, 2], "unknown_items_recently_sold": [0, 0, 2, 0, 0],
        "stock_units": [0.0, 1000.0, np.nan, 50.0, 0.0], "stock_selling_value": [0.0, 1.0, np.nan, 1.0, 0.0],
        "units_13w": [30, 30, 30, 0, 30], "units_last_4w": [10, 10, 10, 0, 10], "units_last_13w_panel": [30, 30, 30, 0, 30],
        "stock_data_incomplete": [False, False, True, False, False],
        "known_demand_share": [1.0, 1.0, 0.0, 1.0, 1.0]})
    rec = build_series_recommendations(fc, stock, level, PlanningParams(), bounds).set_index("division")
    check("zero stock with demand = Critical and an order is suggested",
          rec.loc["Out-of-stock", "status"] == "Critical" and rec.loc["Out-of-stock", "suggested_order_units"] > 0)
    check("very large stock = Overstock and no order", rec.loc["Plenty", "status"] == "Overstock"
          and rec.loc["Plenty", "suggested_order_units"] == 0)
    check("no inventory record = Unknown, stock stays blank (not zero), no order",
          rec.loc["NoRecord", "status"] == "Unknown" and np.isnan(rec.loc["NoRecord", "stock_units"])
          and rec.loc["NoRecord", "suggested_order_units"] == 0)
    check("zero forecast = No demand and no order", rec.loc["NoDemand", "status"] == "No demand"
          and rec.loc["NoDemand", "suggested_order_units"] == 0)
    check("negative stock is flagged in the note", "negative" in rec.loc["NegativeOnly", "data_note"])
    expected_order = math.ceil(rec.loc["Out-of-stock", "order_up_to"])
    check("order-up-to minus zero stock is the suggested order", rec.loc["Out-of-stock", "suggested_order_units"] == expected_order)
    check("safety stock = z x spread over the lead time",
          abs(rec.loc["Out-of-stock", "safety_stock"] - 1.6449 * math.sqrt(8)) < 0.01)

    # items without a stock record must leave BOTH sides of the comparison
    half = stock[stock["division"] == "Out-of-stock"].copy()
    half["division"] = "Half"
    half["known_demand_share"] = 0.5
    half["unknown_items_recently_sold"] = 1
    half["stock_data_incomplete"] = True
    fc_half = fc[fc["division"] == "Out-of-stock"].copy()
    fc_half["division"] = "Half"
    rec2 = build_series_recommendations(pd.concat([fc, fc_half]), pd.concat([stock, half]), level,
                                        PlanningParams(), bounds).set_index("division")
    check("half of the sales from items without a stock record = half the lead-time demand compared with stock",
          abs(rec2.loc["Half", "lead_time_demand"] - 0.5 * rec2.loc["Out-of-stock", "lead_time_demand"]) < 1e-9)
    check("...while the whole-series forecast is unchanged",
          abs(rec2.loc["Half", "avg_weekly_demand_series"] - rec2.loc["Out-of-stock", "avg_weekly_demand_series"]) < 1e-9)

    items = pd.DataFrame({
        "store": "S1", "division": "Out-of-stock", "product_no": ["A", "B", "C"],
        "inventory_known": [True, True, False], "negative_on_hand": [False, False, False],
        "qty_on_hand": [0.0, 0.0, np.nan], "qty_available": [0.0, 0.0, np.nan],
        "units_13w": [5.0, 3.0, 2.0], "share_of_series_13w": [0.5, 0.3, 0.2],
        "stock_status": "Full Price", "unit_price": 10.0, "subcategory": "x", "category": "x",
        "stock_state": ["Out of stock", "Out of stock", "No inventory record"]})
    row = rec2.loc["Out-of-stock"].copy()
    row["suggested_order_units"] = 10
    iv = item_view({"store": "S1", "division": "Out-of-stock"}, row, items, level, PlanningParams()).set_index("product_no")
    check("series order is split over items with known stock only (total kept)",
          int(iv["suggested_order_units"].sum()) == 10 and iv.loc["C", "suggested_order_units"] == 0)
    check("an item with no inventory record is flagged, not treated as out of stock",
          iv.loc["C", "item_alert"] == "No inventory record" and iv.loc["A", "item_alert"] == "Out of stock")
    return ok


def main(argv=None):
    parser = argparse.ArgumentParser(description="Build forecasts and stock tables, or self-test the maths.")
    parser.add_argument("--selftest", action="store_true", help="Check the maths with small made-up examples")
    args = parser.parse_args(argv)
    if args.selftest:
        print("Self-test of the recommendation maths:")
        if run_selftest():
            print("PASS: all checks passed.")
        else:
            print("FAIL: at least one check failed. Do not continue.")
            sys.exit(2)
        return
    try:
        generate_all()
    except (FileNotFoundError, RuntimeError, ValueError) as e:
        print(f"\nERROR: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()