"""
Shared feature engineering for training AND inference.

Both src/train_model.py and src/inference_utils.py import build_feature_table()
from here, so the two can never drift apart (the old repo kept two copies "in
sync manually").

How the data is organised
-------------------------
* One time series per grain (see config.LEVELS), observed weekly.
* An "origin week" T is the last COMPLETE week whose data we are allowed to use.
* For every origin week T and horizon h = 1..4 there is one row that uses ONLY
  information up to the end of week T and has as target the units sold in week T+h.

No-leakage rules enforced here
------------------------------
* Lags / rolling statistics only look at weeks <= T (rolling windows include week T,
  which is complete at the origin).
* Missing history is left as NaN (never silently filled with 0). `history_weeks`
  tells the model how much history a series has.
* Inventory features use the stock recorded on the Sunday that closes week T
  (information available at the origin) - never stock from the target weeks.
* Calendar features describe the target week (known in advance).
* Category encoders are fitted on TRAINING rows only (see fit_encoders).

Run `python -m src.features` for a self-test that proves future data cannot
change the features of an origin week.
"""

import json
import os
import sys

import numpy as np
import pandas as pd

from src import config as cfg
from src.data_prep import aggregate_inventory_week

# ---------------------------------------------------------------------------
# Feature groups (training can switch groups on/off for ablation)
# ---------------------------------------------------------------------------
DEMAND_FEATURES = (
    [f"lag_{k}" for k in cfg.LAG_WEEKS]
    + [f"roll_mean_{w}" for w in cfg.ROLL_WINDOWS]
    + [f"roll_std_{w}" for w in cfg.STD_WINDOWS]
    + ["trend_4_13"]
)
HISTORY_FEATURES = ["history_weeks", "weeks_since_last_sale", f"nonzero_share_{cfg.NONZERO_WINDOW}"]
PRICE_FEATURES = [
    f"avg_price_{cfg.PRICE_WINDOW}", f"offprice_share_{cfg.PRICE_WINDOW}",
    f"clearance_share_{cfg.PRICE_WINDOW}", f"return_rate_{cfg.RETURN_WINDOW}",
]
INVENTORY_FEATURES = [
    "inv_units", "inv_skus_in_stock", "inv_records", "inv_negative_records",
    "inv_markdown_share", "inv_avg_unit_price", "inv_cover_weeks",
]
CALENDAR_FEATURES = ["target_weekofyear", "target_month"]
HORIZON_FEATURES = ["horizon"]

FEATURE_GROUPS = {
    "demand": DEMAND_FEATURES,
    "history": HISTORY_FEATURES,
    "price": PRICE_FEATURES,
    "inventory": INVENTORY_FEATURES,
    "calendar": CALENDAR_FEATURES,
    "horizon": HORIZON_FEATURES,
}
DEFAULT_GROUPS = ["demand", "history", "price", "inventory", "calendar", "horizon"]

# Columns copied from the panel that are only known after the fact
PANEL_VALUE_COLS = ["units", "return_units", "gross_amount", "offprice_units", "clearance_units", "n_lines"]


# ---------------------------------------------------------------------------
# Hierarchy attributes and encoders
# ---------------------------------------------------------------------------


def build_product_dimension(sales: pd.DataFrame, inventory: pd.DataFrame) -> pd.DataFrame:
    """One row per product with its division / category / subcategory."""
    cols = ["product_no", "subcategory", "category", "division"]
    dims = pd.concat([sales[cols], inventory[cols]], ignore_index=True)
    return dims.drop_duplicates("product_no").reset_index(drop=True)


def attach_hierarchy(df: pd.DataFrame, level: str, dims: pd.DataFrame) -> pd.DataFrame:
    """Add the parent hierarchy columns that the grain implies (e.g. subcategory -> category, division)."""
    keys = cfg.LEVELS[level]
    out = df.copy()
    if "product_no" in keys:
        out = out.merge(dims[["product_no", "subcategory", "category", "division"]], on="product_no", how="left")
    elif "subcategory" in keys:
        m = dims[["subcategory", "category", "division"]].drop_duplicates("subcategory")
        out = out.merge(m, on="subcategory", how="left")
    elif "category" in keys:
        m = dims[["category", "division"]].drop_duplicates("category")
        out = out.merge(m, on="category", how="left")
    return out


def static_columns(level: str) -> list:
    """Categorical attributes available at this grain (as encoded '<name>_code' columns)."""
    keys = cfg.LEVELS[level]
    avail = set(keys)
    if "product_no" in keys:
        avail |= {"subcategory", "category", "division"}
    elif "subcategory" in keys:
        avail |= {"category", "division"}
    elif "category" in keys:
        avail |= {"division"}
    return [f"{c}_code" for c in cfg.CATEGORICAL_COLUMNS if c in avail]


def feature_columns(level: str, groups=None) -> list:
    """Ordered list of model input columns for a grain and a set of feature groups."""
    groups = DEFAULT_GROUPS if groups is None else groups
    cols = []
    for g in groups:
        if g not in FEATURE_GROUPS:
            raise ValueError(f"Unknown feature group '{g}'. Choose from {list(FEATURE_GROUPS)}")
        cols += FEATURE_GROUPS[g]
    return cols + static_columns(level)


def fit_encoders(train_table: pd.DataFrame, level: str) -> dict:
    """Fit category -> integer maps on TRAINING rows only."""
    encoders = {}
    for code_col in static_columns(level):
        col = code_col[: -len("_code")]
        values = sorted(train_table[col].dropna().astype(str).unique().tolist())
        encoders[col] = {v: i for i, v in enumerate(values)}
    return encoders


def apply_encoders(table: pd.DataFrame, encoders: dict) -> pd.DataFrame:
    """Apply fitted encoders. A category never seen in training becomes -1."""
    out = table.copy()
    for col, mapping in encoders.items():
        out[f"{col}_code"] = out[col].astype(str).map(mapping).fillna(-1).astype(int)
    return out


def save_encoders(encoders: dict, path: str) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        json.dump(encoders, f, indent=1)


def load_encoders(path: str) -> dict:
    with open(path) as f:
        return json.load(f)


# ---------------------------------------------------------------------------
# Rolling helpers (vectorised, causal: windows end at the current week)
# ---------------------------------------------------------------------------


def _group_arrays(df: pd.DataFrame, keys: list) -> list:
    return [df[k] for k in keys]


def _rolling_sum(df: pd.DataFrame, col: str, window: int, keys: list) -> pd.Series:
    """Sum of `col` over the last `window` weeks (including the current week), within each series."""
    cs = df.groupby(keys, sort=False)[col].cumsum()
    lagged = cs.groupby(_group_arrays(df, keys), sort=False).shift(window)
    return cs - lagged.fillna(0.0)


def build_origin_features(panel: pd.DataFrame, inv_week_level: pd.DataFrame, level: str) -> pd.DataFrame:
    """
    One row per series and origin week with every feature that is known at the end of that week.
    `panel` must be sorted by keys + week_start (data_prep guarantees this).
    """
    keys = cfg.LEVELS[level]
    df = panel.sort_values(keys + ["week_start"]).reset_index(drop=True).copy()
    g = df.groupby(keys, sort=False)

    df["history_weeks"] = g.cumcount() + 1
    n_hist = df["history_weeks"].to_numpy(dtype=float)

    # lags (lag_0 = the origin week itself, which is complete at the origin)
    for k in cfg.LAG_WEEKS:
        df[f"lag_{k}"] = g["units"].shift(k) if k > 0 else df["units"]

    # rolling mean / std
    df["_u2"] = df["units"] ** 2
    for w in sorted(set(cfg.ROLL_WINDOWS) | set(cfg.STD_WINDOWS)):
        n = np.minimum(w, n_hist)
        s1 = _rolling_sum(df, "units", w, keys)
        if w in cfg.ROLL_WINDOWS:
            df[f"roll_mean_{w}"] = s1 / n
        if w in cfg.STD_WINDOWS:
            s2 = _rolling_sum(df, "_u2", w, keys)
            var = (s2 - (s1 ** 2) / n) / np.where(n > 1, n - 1, np.nan)
            df[f"roll_std_{w}"] = np.sqrt(np.clip(var, 0, None))
    df["trend_4_13"] = df["roll_mean_4"] - df["roll_mean_13"]

    # history state
    df["_pos"] = (df["units"] > 0).astype(float)
    n_nz = np.minimum(cfg.NONZERO_WINDOW, n_hist)
    df[f"nonzero_share_{cfg.NONZERO_WINDOW}"] = _rolling_sum(df, "_pos", cfg.NONZERO_WINDOW, keys) / n_nz
    idx = g.cumcount().astype(float)
    last_sale_idx = idx.where(df["units"] > 0)
    last_sale_idx = last_sale_idx.groupby(_group_arrays(df, keys), sort=False).ffill()
    wsl = idx - last_sale_idx
    df["weeks_since_last_sale"] = wsl.fillna(df["history_weeks"].astype(float))  # never sold => history length

    # price / returns
    pw, rw = cfg.PRICE_WINDOW, cfg.RETURN_WINDOW
    u_p = _rolling_sum(df, "units", pw, keys)
    with np.errstate(divide="ignore", invalid="ignore"):
        df[f"avg_price_{pw}"] = np.where(u_p > 0, _rolling_sum(df, "gross_amount", pw, keys) / u_p, np.nan)
        df[f"offprice_share_{pw}"] = np.where(u_p > 0, _rolling_sum(df, "offprice_units", pw, keys) / u_p, np.nan)
        df[f"clearance_share_{pw}"] = np.where(u_p > 0, _rolling_sum(df, "clearance_units", pw, keys) / u_p, np.nan)
        u_r = _rolling_sum(df, "units", rw, keys)
        df[f"return_rate_{rw}"] = np.where(u_r > 0, _rolling_sum(df, "return_units", rw, keys) / u_r, np.nan)

    # inventory recorded on the Sunday that closes the origin week
    inv_cols = ["inv_units", "inv_skus_in_stock", "inv_records", "inv_negative_records",
                "inv_markdown_share", "inv_avg_unit_price"]
    df = df.merge(inv_week_level[keys + ["week_start"] + inv_cols], on=keys + ["week_start"], how="left")
    df["inv_records"] = df["inv_records"].fillna(0)          # 0 records = stock unknown (not zero stock)
    df["inv_negative_records"] = df["inv_negative_records"].fillna(0)
    with np.errstate(divide="ignore", invalid="ignore"):
        df["inv_cover_weeks"] = np.where(df["roll_mean_4"] > 0, df["inv_units"] / df["roll_mean_4"], np.nan)

    keep = keys + ["week_start", "series_start_week"] + [
        c for grp in ["demand", "history", "price", "inventory"] for c in FEATURE_GROUPS[grp]]
    return df[keep].rename(columns={"week_start": "origin_week"})


def build_feature_table(panel: pd.DataFrame, inv_week_level: pd.DataFrame, level: str,
                        dims: pd.DataFrame, horizons=None) -> pd.DataFrame:
    """
    Long table: one row per (series, origin_week, horizon).

    Columns: series keys, hierarchy columns, origin_week, horizon, target_week, target,
             is_labelled, calendar features of the target week, and all model features.
    `target` is NaN when target_week lies beyond the last observed complete week
    (those rows are what inference uses to forecast the future).
    """
    horizons = list(range(1, cfg.HORIZON_WEEKS + 1)) if horizons is None else list(horizons)
    keys = cfg.LEVELS[level]
    origin = build_origin_features(panel, inv_week_level, level)
    origin = attach_hierarchy(origin, level, dims)

    actual = panel[keys + ["week_start", "units"]].rename(columns={"week_start": "target_week", "units": "target"})
    parts = []
    for h in horizons:
        t = origin.copy()
        t["horizon"] = h
        t["target_week"] = (t["origin_week"] + pd.Timedelta(days=7 * h)).astype("datetime64[ns]")
        parts.append(t)
    table = pd.concat(parts, ignore_index=True)
    table = table.merge(actual, on=keys + ["target_week"], how="left")
    table["is_labelled"] = table["target"].notna()

    mid_week = table["target_week"] + pd.Timedelta(days=3)
    table["target_weekofyear"] = table["target_week"].dt.isocalendar().week.astype(int)
    table["target_month"] = mid_week.dt.month.astype(int)
    return table.sort_values(keys + ["origin_week", "horizon"]).reset_index(drop=True)


# ---------------------------------------------------------------------------
# Convenience: load prepared inputs and build the table for one grain
# ---------------------------------------------------------------------------


def load_prepared_inputs(level: str):
    """Read the files written by `python -m src.data_prep`."""
    needed = [cfg.panel_file(level), cfg.INVENTORY_WEEK_CLOSE_FILE, cfg.SALES_CLEAN_FILE, cfg.INVENTORY_CLEAN_FILE]
    missing = [p for p in needed if not os.path.exists(p)]
    if missing:
        raise FileNotFoundError(
            "Prepared data not found. Run this first from the project root:  python -m src.data_prep\n"
            f"Missing: {missing}")
    panel = pd.read_parquet(cfg.panel_file(level))
    inv_week = pd.read_parquet(cfg.INVENTORY_WEEK_CLOSE_FILE)
    inv_week_level = aggregate_inventory_week(inv_week, level)
    sales = pd.read_parquet(cfg.SALES_CLEAN_FILE, columns=["product_no", "subcategory", "category", "division"])
    inv = pd.read_parquet(cfg.INVENTORY_CLEAN_FILE, columns=["product_no", "subcategory", "category", "division"])
    dims = build_product_dimension(sales, inv)
    return panel, inv_week_level, dims


def build_level_feature_table(level: str) -> pd.DataFrame:
    panel, inv_week_level, dims = load_prepared_inputs(level)
    return build_feature_table(panel, inv_week_level, level, dims)


# ---------------------------------------------------------------------------
# Self-test: future data must not change the features of an origin week
# ---------------------------------------------------------------------------


def verify_no_future_leakage(level: str = cfg.PRIMARY_LEVEL, n_origins: int = 3) -> bool:
    """
    For several origin weeks T: corrupt ALL data after week T (panel and inventory),
    rebuild the features, and check that every feature at origin T is unchanged.
    Also checks that each target equals the real units of the target week.
    """
    panel, inv_wk, dims = load_prepared_inputs(level)
    keys = cfg.LEVELS[level]
    base = build_origin_features(panel, inv_wk, level)
    weeks = sorted(base["origin_week"].unique())
    candidates = [weeks[int(len(weeks) * f)] for f in np.linspace(0.45, 0.9, n_origins)]
    feat_cols = [c for grp in ["demand", "history", "price", "inventory"] for c in FEATURE_GROUPS[grp]]
    ok = True
    for T in candidates:
        p2 = panel.copy()
        fut = p2["week_start"] > T
        for col in ["units", "return_units", "gross_amount", "offprice_units", "clearance_units"]:
            p2.loc[fut, col] = p2.loc[fut, col] * 7.0 + 123.0
        i2 = inv_wk.copy()
        futi = i2["week_start"] > T
        for col in ["inv_units", "inv_skus_in_stock", "inv_markdown_share", "inv_avg_unit_price"]:
            i2.loc[futi, col] = i2.loc[futi, col] * 5.0 + 17.0
        alt = build_origin_features(p2, i2, level)
        a = base[base["origin_week"] == T].sort_values(keys).reset_index(drop=True)
        b = alt[alt["origin_week"] == T].sort_values(keys).reset_index(drop=True)
        same = np.allclose(a[feat_cols].to_numpy(dtype=float), b[feat_cols].to_numpy(dtype=float),
                           equal_nan=True, rtol=1e-9, atol=1e-9)
        print(f"  origin {pd.Timestamp(T).date()}: features unchanged after corrupting the future -> {same}")
        ok &= bool(same)

    table = build_feature_table(panel, inv_wk, level, dims)
    lab = table[table["is_labelled"]]
    chk = lab.merge(panel[keys + ["week_start", "units"]].rename(columns={"week_start": "target_week", "units": "u"}),
                    on=keys + ["target_week"])
    tgt_ok = bool(np.allclose(chk["target"], chk["u"]))
    gap_ok = bool(((table["target_week"] - table["origin_week"]).dt.days == 7 * table["horizon"]).all())
    print(f"  targets equal the real units of the target week -> {tgt_ok}")
    print(f"  target week = origin week + 7*horizon days       -> {gap_ok}")
    return ok and tgt_ok and gap_ok


def main():
    level = cfg.PRIMARY_LEVEL
    print(f"Building feature table for grain '{level}' ...")
    try:
        table = build_level_feature_table(level)
    except FileNotFoundError as e:
        print(f"\nERROR: {e}")
        sys.exit(1)
    lab = table[table["is_labelled"]]
    print(f"  rows: {len(table):,} (labelled: {len(lab):,})")
    print(f"  origin weeks: {table['origin_week'].min().date()} to {table['origin_week'].max().date()}")
    print(f"  feature columns (before encoding): {len(feature_columns(level))}")
    print("Leakage self-test:")
    if verify_no_future_leakage(level):
        print("PASS: features use only information available at each origin week.")
    else:
        print("FAIL: a feature changed when future data changed. Do not continue.")
        sys.exit(2)


if __name__ == "__main__":
    main()