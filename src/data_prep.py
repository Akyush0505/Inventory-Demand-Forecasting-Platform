"""
Data preparation for the Inventory Demand Forecasting Platform.

Run from the project root (the folder that contains app.py):

    python -m src.data_prep

What it does
------------
1. Loads the two raw CSV files from ./data (raw files are never modified).
2. Cleans them *transparently*: nothing is silently deleted. Returns, negative
   stock, zero-stock rows and zero-quantity sales are kept and flagged.
3. Builds the weekly demand panel for every forecasting grain in config.LEVELS.
4. Builds the weekly closing-stock table (inventory valid on each week's Sunday).
5. Writes a data-quality report and a small metadata file.

Key data facts this code relies on (verified on the supplied files):
  * An inventory record's Start Date state is the END-of-day stock. So the
    opening stock for day D is the record valid on day D-1.
  * An End Date in the year 9999 (written "9999-12-31" or "31-12-9999", with - / or .
    separators and an optional time) means "still valid" (open-ended record).
  * Demand target = gross units sold on non-return rows. Returns are tracked
    separately and are never turned into negative demand.
"""

import argparse
import glob
import json
import os
import sys

import numpy as np
import pandas as pd

from src import config as cfg

# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------


def _py(obj):
    """Convert numpy / pandas scalars to plain Python so json.dump works."""
    if isinstance(obj, dict):
        return {str(k): _py(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_py(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return None if np.isnan(obj) else float(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, (pd.Timestamp,)):
        return obj.strftime("%Y-%m-%d")
    if isinstance(obj, float) and np.isnan(obj):
        return None
    return obj


def _to_ns(series: pd.Series) -> pd.Series:
    """Force a datetime column to datetime64[ns] so merges never fail on unit mismatch."""
    return pd.to_datetime(series).astype("datetime64[ns]")


# Year first  -> year-month-day   e.g. 2025-08-07, 2025/08/07, 2025-08-07 00:00:00
# Year last   -> day-month-year   e.g. 07-08-2025, 07/08/2025, 07.08.2025
# Looking at where the 4-digit year sits removes any day/month ambiguity.
_ISO_PATTERN = r"^(\d{4})[-/.](\d{1,2})[-/.](\d{1,2})(?!\d)"
_DAY_FIRST_PATTERN = r"^(\d{1,2})[-/.](\d{1,2})[-/.](\d{4})(?!\d)"
_OPEN_ISO_PATTERN = r"^9999[-/.]\d{1,2}[-/.]\d{1,2}(?!\d)"
_OPEN_DAY_FIRST_PATTERN = r"^\d{1,2}[-/.]\d{1,2}[-/.]9999(?!\d)"
_MIN_YEAR, _MAX_YEAR = 1900, 2200      # anything else is treated as unparseable, never as a date


def is_open_ended_text(values: pd.Series) -> pd.Series:
    """
    True for every value whose year is 9999, whatever the format
    ("9999-12-31", "31-12-9999", "31/12/9999", "9999-12-31 00:00:00", ...).
    This runs on the raw TEXT, before any date parsing, so year 9999 never reaches pandas.
    """
    t = values.astype(str).str.strip()
    return t.str.match(_OPEN_ISO_PATTERN) | t.str.match(_OPEN_DAY_FIRST_PATTERN)


def parse_dates(values: pd.Series) -> pd.Series:
    """
    Parse date text to datetime64[ns] without guessing day/month order.
    Unparseable, impossible (e.g. 31 February) or out-of-range values become NaT.
    Open-ended (year 9999) values must be removed BEFORE calling this.
    """
    t = values.astype(str).str.strip()
    iso = t.str.extract(_ISO_PATTERN)
    dayfirst = t.str.extract(_DAY_FIRST_PATTERN)
    year = pd.to_numeric(iso[0].fillna(dayfirst[2]), errors="coerce")
    month = pd.to_numeric(iso[1].fillna(dayfirst[1]), errors="coerce")
    day = pd.to_numeric(iso[2].fillna(dayfirst[0]), errors="coerce")
    ok = year.between(_MIN_YEAR, _MAX_YEAR) & month.between(1, 12) & day.between(1, 31)
    parts = pd.DataFrame({"year": year.where(ok), "month": month.where(ok), "day": day.where(ok)})
    parsed = pd.to_datetime(parts, errors="coerce")
    return parsed.astype("datetime64[ns]")


def describe_date_formats(values: pd.Series) -> dict:
    """Counts of the text formats found in a date column (for the data-quality report)."""
    t = values.astype(str).str.strip()
    open_ended = is_open_ended_text(t)
    iso = t.str.match(_ISO_PATTERN) & ~open_ended
    dayfirst = t.str.match(_DAY_FIRST_PATTERN) & ~open_ended
    return {
        "year_first_ymd": int(iso.sum()),
        "year_last_dmy": int(dayfirst.sum()),
        "open_ended_year_9999": int(open_ended.sum()),
        "unrecognised": int((~(iso | dayfirst | open_ended)).sum()),
    }


def week_start_of(dates: pd.Series) -> pd.Series:
    """Monday (week start) of the week containing each date."""
    d = _to_ns(dates).dt.normalize()
    return (d - pd.to_timedelta(d.dt.weekday - cfg.WEEK_START_DAY, unit="D")).astype("datetime64[ns]")


def find_csv(data_dir: str, pattern: str, label: str) -> str:
    matches = sorted(glob.glob(os.path.join(data_dir, pattern)))
    if not matches:
        raise FileNotFoundError(
            f"Could not find the {label} CSV. Put it inside the '{data_dir}' folder. "
            f"Expected a file name matching '{pattern}' (for example "
            f"'{pattern.replace('*', '')}')."
        )
    if len(matches) > 1:
        print(f"  Note: several files match '{pattern}'. Using {matches[0]}")
    return matches[0]


def _check_columns(df: pd.DataFrame, required, label: str) -> None:
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(
            f"The {label} CSV is missing required columns: {missing}. "
            f"Columns found: {list(df.columns)}"
        )


# ---------------------------------------------------------------------------
# Loading and cleaning
# ---------------------------------------------------------------------------


def load_sales(path: str) -> tuple:
    """Load the sales CSV. Returns (clean_dataframe, notes_dict)."""
    raw = pd.read_csv(path)
    raw.columns = [c.strip() for c in raw.columns]
    _check_columns(raw, cfg.SALES_COLUMN_MAP.keys(), "sales")
    df = raw[list(cfg.SALES_COLUMN_MAP.keys())].rename(columns=cfg.SALES_COLUMN_MAP)
    notes = {"raw_rows": int(len(df))}

    notes["date_formats_txn_date"] = describe_date_formats(df["txn_date"])
    df["txn_date"] = parse_dates(df["txn_date"])
    bad_dates = int(df["txn_date"].isna().sum())
    notes["rows_dropped_unparseable_date"] = bad_dates
    if bad_dates:
        df = df[df["txn_date"].notna()].copy()

    for col in ["store", "product_no", "division", "category", "subcategory",
                "segment", "supplier", "sales_type"]:
        df[col] = df[col].astype(str).str.strip()

    df["is_return"] = pd.to_numeric(df["is_return"], errors="coerce").fillna(0).astype(int)
    for col in ["qty", "sales_amount", "cogs", "n_transactions"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Transparent flags (rows are kept, never removed)
    df["is_zero_qty"] = (df["qty"] == 0)
    df["is_zero_amount"] = (df["sales_amount"] == 0)
    df["is_missing_numeric"] = df[["qty", "sales_amount"]].isna().any(axis=1)

    # Columns that carry no information in the supplied file are dropped from the CLEAN copy
    # (the raw CSV is untouched). We record that here.
    dropped = []
    for col in ["return_reason", "sales_channel"]:
        if df[col].nunique(dropna=True) <= 1:
            dropped.append(col)
    df = df.drop(columns=dropped)
    notes["constant_or_empty_columns_dropped_from_clean_copy"] = dropped

    df = df.sort_values(["txn_date", "store", "product_no"]).reset_index(drop=True)
    return df, notes


def load_inventory(path: str) -> tuple:
    """
    Load the inventory CSV. Open-ended records (End Date in the year 9999, in any format)
    are detected on the raw text, flagged open_ended=True and given end_date = NaT here;
    close_open_ended() fills them once the data end date is known. Year 9999 is never
    converted to a pandas timestamp (that is what used to raise "Out of bounds nanosecond
    timestamp").
    """
    raw = pd.read_csv(path)
    raw.columns = [c.strip() for c in raw.columns]
    _check_columns(raw, cfg.INVENTORY_COLUMN_MAP.keys(), "inventory")
    df = raw[list(cfg.INVENTORY_COLUMN_MAP.keys())].rename(columns=cfg.INVENTORY_COLUMN_MAP)
    notes = {"raw_rows": int(len(df))}

    end_text = df["end_date"].astype(str).str.strip()
    notes["date_formats_start_date"] = describe_date_formats(df["start_date"])
    notes["date_formats_end_date"] = describe_date_formats(end_text)
    df["open_ended"] = is_open_ended_text(end_text)                 # 1. detect on raw text
    df["end_date"] = parse_dates(end_text.where(~df["open_ended"]))  # 2. parse only the rest
    df["start_date"] = parse_dates(df["start_date"])

    bad = int(df["start_date"].isna().sum() + ((~df["open_ended"]) & df["end_date"].isna()).sum())
    notes["rows_dropped_unparseable_date"] = bad
    if bad:
        keep = df["start_date"].notna() & (df["open_ended"] | df["end_date"].notna())
        df = df[keep].copy()

    for col in ["store", "product_no", "division", "category", "subcategory",
                "segment", "supplier", "stock_status"]:
        df[col] = df[col].astype(str).str.strip()

    for col in ["qty_on_hand", "stock_selling_amount", "cost_of_stocks", "unit_price", "unit_cost"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Transparent flags
    df["negative_on_hand"] = df["qty_on_hand"] < 0
    df["zero_on_hand"] = df["qty_on_hand"] == 0
    df["price_missing"] = ~(df["unit_price"] > 0)
    # Quantity used for stock-cover maths only. The raw qty_on_hand stays untouched.
    df["qty_available"] = df["qty_on_hand"].clip(lower=0)

    dropped = [c for c in ["store_type", "sales_channel"] if df[c].nunique(dropna=True) <= 1]
    df = df.drop(columns=dropped)
    notes["constant_or_empty_columns_dropped_from_clean_copy"] = dropped

    df = df.sort_values(["store", "product_no", "start_date"]).reset_index(drop=True)
    return df, notes


def infer_data_end(sales: pd.DataFrame, inventory: pd.DataFrame) -> pd.Timestamp:
    """Last date for which the supplied files contain information."""
    candidates = [sales["txn_date"].max(), inventory["start_date"].max()]
    closed = inventory.loc[~inventory["open_ended"], "end_date"]
    if len(closed):
        candidates.append(closed.max())
    return pd.Timestamp(max(candidates)).normalize()


def close_open_ended(inventory: pd.DataFrame, data_end: pd.Timestamp) -> pd.DataFrame:
    """Open-ended records are valid up to (and including) the data end date, no further."""
    inv = inventory.copy()
    inv["end_date"] = inv["end_date"].fillna(data_end).astype("datetime64[ns]")
    return inv


def first_complete_week_start(data_start: pd.Timestamp) -> pd.Timestamp:
    """Start (Monday) of the first week whose 7 days all fall on/after data_start."""
    ws = week_start_of(pd.Series([data_start])).iloc[0]
    if ws >= data_start:
        return ws
    return ws + pd.Timedelta(days=7)


def last_complete_week_start(data_end: pd.Timestamp) -> pd.Timestamp:
    """Start (Monday) of the last week whose 7 days are all <= data_end."""
    ws = week_start_of(pd.Series([data_end])).iloc[0]
    if ws + pd.Timedelta(days=6) <= data_end:
        return ws
    return ws - pd.Timedelta(days=7)


# ---------------------------------------------------------------------------
# Historical stock matching (no look-ahead)
# ---------------------------------------------------------------------------


def match_opening_stock(frame: pd.DataFrame, inventory: pd.DataFrame,
                        date_col: str = "date") -> pd.DataFrame:
    """
    For every row of `frame` (needs columns store, product_no and `date_col`)
    attach the OPENING stock for that date = the inventory record valid on the
    PREVIOUS day (date - 1).

    Why previous day: a record's Start Date state is end-of-day stock, so the
    record valid on the same date already contains that day's sales.

    Added columns:
      opening_qty_on_hand, opening_qty_available, opening_unit_price,
      opening_stock_status, opening_negative_on_hand,
      inventory_known (True only if a record was valid on date-1)
    If no record was valid, inventory_known is False and the values are NaN.
    Missing stock is NEVER filled with zero.
    """
    left = frame.copy()
    left["_row"] = np.arange(len(left))
    left["_prev_day"] = _to_ns(left[date_col]).dt.normalize() - pd.Timedelta(days=1)
    left["_prev_day"] = left["_prev_day"].astype("datetime64[ns]")

    right = inventory[["store", "product_no", "start_date", "end_date", "qty_on_hand",
                       "qty_available", "unit_price", "stock_status",
                       "negative_on_hand"]].copy()
    right["start_date"] = right["start_date"].astype("datetime64[ns]")
    right["end_date"] = right["end_date"].astype("datetime64[ns]")

    left_sorted = left.sort_values("_prev_day")
    right_sorted = right.sort_values("start_date")
    merged = pd.merge_asof(
        left_sorted, right_sorted,
        left_on="_prev_day", right_on="start_date",
        by=["store", "product_no"], direction="backward",
    )
    merged = merged.sort_values("_row")

    valid = merged["start_date"].notna() & (merged["end_date"] >= merged["_prev_day"])
    out = merged.drop(columns=["_row", "_prev_day", "start_date", "end_date"]).copy()
    out = out.rename(columns={
        "qty_on_hand": "opening_qty_on_hand",
        "qty_available": "opening_qty_available",
        "unit_price": "opening_unit_price",
        "stock_status": "opening_stock_status",
        "negative_on_hand": "opening_negative_on_hand",
    })
    out = out.reset_index(drop=True)
    ok = pd.Series(valid.values, index=out.index)
    for col in ["opening_qty_on_hand", "opening_qty_available", "opening_unit_price"]:
        out[col] = out[col].astype(float).where(ok)
    out["opening_stock_status"] = out["opening_stock_status"].astype(object).where(ok)
    out["opening_negative_on_hand"] = out["opening_negative_on_hand"].astype("boolean").where(ok)
    out["inventory_known"] = ok.to_numpy()
    return out


def latest_inventory_snapshot(inventory: pd.DataFrame, as_of: pd.Timestamp) -> pd.DataFrame:
    """
    Inventory records valid on `as_of` (one row per store-product).
    This is HISTORICAL stock as recorded in the file - it is not live stock.
    """
    as_of = pd.Timestamp(as_of).normalize()
    snap = inventory[(inventory["start_date"] <= as_of) & (inventory["end_date"] >= as_of)].copy()
    snap = snap.sort_values("start_date").drop_duplicates(["store", "product_no"], keep="last")
    snap["snapshot_as_of"] = as_of
    return snap.reset_index(drop=True)


# ---------------------------------------------------------------------------
# Weekly closing stock and weekly demand panels
# ---------------------------------------------------------------------------


def build_inventory_week_close(inventory: pd.DataFrame, first_week_start: pd.Timestamp,
                               last_week_start: pd.Timestamp) -> pd.DataFrame:
    """
    For every store-product and every week, the inventory record valid on that
    week's Sunday (= closing stock of the week). Only weeks in which a record
    exists appear - weeks with no record are NOT filled with zero.
    """
    week_starts = pd.date_range(first_week_start, last_week_start, freq="7D")
    n_weeks = len(week_starts)
    first_end = first_week_start + pd.Timedelta(days=6)

    start_days = (inventory["start_date"] - first_end).dt.days.to_numpy()
    end_days = (inventory["end_date"] - first_end).dt.days.to_numpy()
    k_first = np.clip(np.ceil(start_days / 7.0), 0, None).astype(int)
    k_last = np.clip(np.floor(end_days / 7.0), None, n_weeks - 1).astype(int)
    counts = np.where(k_last >= k_first, k_last - k_first + 1, 0)

    idx = np.repeat(np.arange(len(inventory)), counts)
    offsets = np.concatenate([np.arange(c) for c in counts if c > 0]) if counts.sum() else np.array([], dtype=int)
    week_idx = np.repeat(k_first, counts) + offsets

    cols = ["store", "product_no", "division", "category", "subcategory", "stock_status",
            "qty_on_hand", "qty_available", "unit_price", "negative_on_hand"]
    out = inventory.iloc[idx][cols].reset_index(drop=True)
    out["week_start"] = week_starts[week_idx].astype("datetime64[ns]")
    return out


def aggregate_inventory_week(inv_week: pd.DataFrame, level: str) -> pd.DataFrame:
    """Aggregate the weekly closing stock to one forecasting grain."""
    keys = cfg.LEVELS[level]
    df = inv_week.copy()
    df["_in_stock"] = (df["qty_on_hand"] > 0).astype(int)
    df["_neg"] = df["negative_on_hand"].astype(int)
    df["_markdown_units"] = np.where(df["stock_status"] != cfg.FULL_PRICE_LABEL, df["qty_available"], 0.0)
    df["_price_x_units"] = df["unit_price"].where(df["unit_price"] > 0, 0.0) * df["qty_available"]
    g = df.groupby(keys + ["week_start"], as_index=False).agg(
        inv_units=("qty_available", "sum"),
        inv_skus_in_stock=("_in_stock", "sum"),
        inv_records=("product_no", "size"),
        inv_negative_records=("_neg", "sum"),
        inv_markdown_units=("_markdown_units", "sum"),
        inv_price_x_units=("_price_x_units", "sum"),
    )
    g["inv_markdown_share"] = np.where(g["inv_units"] > 0, g["inv_markdown_units"] / g["inv_units"], np.nan)
    g["inv_avg_unit_price"] = np.where(g["inv_units"] > 0, g["inv_price_x_units"] / g["inv_units"], np.nan)
    return g.drop(columns=["inv_markdown_units", "inv_price_x_units"])


def build_weekly_panel(sales: pd.DataFrame, inventory: pd.DataFrame, level: str,
                       first_week_start: pd.Timestamp, last_week_start: pd.Timestamp) -> pd.DataFrame:
    """
    Weekly demand panel for one grain (complete grid, zero-filled sales).

    A series starts at the earliest of (its first sale week, its first inventory-record week),
    so weeks before the item existed are not turned into invented zeros.
    Weeks before `first_week_start` and after `last_week_start` (the incomplete first and
    last weeks) are excluded, so no week in the panel is only partly observed.

    Columns: keys..., week_start, units (gross units, non-return rows), return_units,
             gross_amount, offprice_units, clearance_units, n_lines, series_start_week
    """
    keys = cfg.LEVELS[level]
    s = sales.copy()
    s["week_start"] = week_start_of(s["txn_date"])
    s = s[(s["week_start"] >= first_week_start) & (s["week_start"] <= last_week_start)]

    is_sale = (s["is_return"] == 0) & (s["qty"] > 0)
    is_ret = s["is_return"] == 1
    s["units"] = np.where(is_sale, s["qty"], 0.0)
    s["return_units"] = np.where(is_ret, -s["qty"], 0.0)
    s["gross_amount"] = np.where(is_sale, s["sales_amount"], 0.0)
    s["offprice_units"] = np.where(is_sale & (s["sales_type"] != cfg.FULL_PRICE_LABEL), s["qty"], 0.0)
    s["clearance_units"] = np.where(is_sale & (s["sales_type"] == cfg.CLEARANCE_LABEL), s["qty"], 0.0)
    s["n_lines"] = 1

    value_cols = ["units", "return_units", "gross_amount", "offprice_units", "clearance_units", "n_lines"]
    weekly = s.groupby(keys + ["week_start"], as_index=False)[value_cols].sum()

    # series start = earliest of first sale week and first inventory week
    first_sale = weekly.groupby(keys)["week_start"].min().rename("first_sale_week")
    inv = inventory.copy()
    inv["week_start"] = week_start_of(inv["start_date"]).clip(lower=first_week_start)
    first_inv = inv.groupby(keys)["week_start"].min().rename("first_inv_week")
    starts = pd.concat([first_sale, first_inv], axis=1)
    starts["series_start_week"] = starts.min(axis=1)
    starts = starts[["series_start_week"]].reset_index()

    all_weeks = pd.DataFrame({"week_start": pd.date_range(first_week_start, last_week_start, freq="7D")})
    all_weeks["week_start"] = all_weeks["week_start"].astype("datetime64[ns]")
    grid = starts.merge(all_weeks, how="cross")
    grid = grid[grid["week_start"] >= grid["series_start_week"]]

    panel = grid.merge(weekly, on=keys + ["week_start"], how="left")
    for col in value_cols:
        panel[col] = panel[col].fillna(0.0)
    panel = panel.sort_values(keys + ["week_start"]).reset_index(drop=True)
    return panel


# ---------------------------------------------------------------------------
# Data-quality report
# ---------------------------------------------------------------------------


def build_quality_report(sales, inventory, sales_notes, inv_notes, data_end, first_week_start,
                         last_week_start, panels) -> dict:
    rep = {"sales": {}, "inventory": {}, "compatibility": {}, "panels": {}}

    # ---- sales ----
    s = sales
    all_days = pd.date_range(s["txn_date"].min(), s["txn_date"].max(), freq="D")
    missing_days = [d.strftime("%Y-%m-%d") for d in all_days if d not in set(s["txn_date"].unique())]
    rep["sales"] = {
        **sales_notes,
        "rows": len(s),
        "date_min": s["txn_date"].min(), "date_max": s["txn_date"].max(),
        "stores": s["store"].nunique(), "products": s["product_no"].nunique(),
        "return_rows": int((s["is_return"] == 1).sum()),
        "return_units": float(-s.loc[s["is_return"] == 1, "qty"].sum()),
        "gross_units": float(s.loc[(s["is_return"] == 0) & (s["qty"] > 0), "qty"].sum()),
        "zero_quantity_rows_kept": int(s["is_zero_qty"].sum()),
        "zero_amount_rows_kept": int(s["is_zero_amount"].sum()),
        "calendar_days_with_no_sales_rows": missing_days,
        "note_on_missing_days": "Treated as zero-sales days (possible closures). Not imputed.",
        "full_duplicate_rows": int(s.duplicated().sum()),
    }

    # ---- inventory ----
    i = inventory
    srt = i.sort_values(["store", "product_no", "start_date"])
    prev_end = srt.groupby(["store", "product_no"])["end_date"].shift()
    rep["inventory"] = {
        **inv_notes,
        "rows": len(i),
        "start_min": i["start_date"].min(), "start_max": i["start_date"].max(),
        "open_ended_records": int(i["open_ended"].sum()),
        "open_ended_closed_at": data_end,
        "negative_on_hand_rows_kept": int(i["negative_on_hand"].sum()),
        "zero_on_hand_rows": int(i["zero_on_hand"].sum()),
        "price_missing_rows": int(i["price_missing"].sum()),
        "rows_with_end_before_start": int((i["end_date"] < i["start_date"]).sum()),
        "overlapping_intervals_same_store_product": int((srt["start_date"] <= prev_end).sum()),
        "gaps_between_intervals": int(((srt["start_date"] - prev_end).dt.days > 1).sum()),
        "note_on_cost_fields": "Cost of Stocks / unit cost are unreliable on zero-quantity rows and are not used.",
        "full_duplicate_rows": int(i.duplicated().sum()),
    }

    # ---- compatibility: how many sales rows have known opening stock? ----
    sale_rows = s[["store", "product_no", "txn_date"]].rename(columns={"txn_date": "date"})
    matched = match_opening_stock(sale_rows, i)
    same_day = sale_rows.copy()
    same_day["date"] = same_day["date"] + pd.Timedelta(days=1)   # date-1 lookup == same-day record
    same_matched = match_opening_stock(same_day, i)
    store_prod_sales = set(zip(s["store"], s["product_no"]))
    store_prod_inv = set(zip(i["store"], i["product_no"]))
    rep["compatibility"] = {
        "sales_rows_with_known_opening_stock_prev_day": float(matched["inventory_known"].mean()),
        "sales_rows_with_record_on_same_day_(NOT_used_leaks_sales)": float(same_matched["inventory_known"].mean()),
        "sales_store_product_pairs": len(store_prod_sales),
        "pairs_also_in_inventory": len(store_prod_sales & store_prod_inv),
        "share_of_sales_pairs_in_inventory": len(store_prod_sales & store_prod_inv) / max(len(store_prod_sales), 1),
        "inventory_snapshot_as_of": data_end,
        "snapshot_note": "Historical stock as recorded in the file. It is NOT live inventory.",
    }

    # ---- panels ----
    for level, p in panels.items():
        rep["panels"][level] = {
            "series": int(p[cfg.LEVELS[level]].drop_duplicates().shape[0]),
            "rows": len(p),
            "mean_units_per_week": float(p["units"].mean()),
            "share_of_weeks_with_zero_units": float((p["units"] == 0).mean()),
        }
    sale_mask = (s["is_return"] == 0) & (s["qty"] > 0)
    wk = week_start_of(s["txn_date"])
    rep["panel_window"] = {
        "first_complete_week_start": first_week_start,
        "last_complete_week_start": last_week_start,
        "gross_units_excluded_incomplete_first_week": float(s.loc[sale_mask & (wk < first_week_start), "qty"].sum()),
        "gross_units_excluded_incomplete_last_week": float(s.loc[sale_mask & (wk > last_week_start), "qty"].sum()),
    }
    rep["last_complete_week_start"] = last_week_start
    rep["data_end"] = data_end
    return rep


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------


def prepare_all(data_dir: str = cfg.DATA_DIR) -> dict:
    os.makedirs(cfg.PREPARED_DIR, exist_ok=True)

    sales_path = find_csv(data_dir, cfg.SALES_FILE_PATTERN, "sales")
    inv_path = find_csv(data_dir, cfg.INVENTORY_FILE_PATTERN, "inventory")
    print(f"Sales file:     {sales_path}")
    print(f"Inventory file: {inv_path}")

    print("Loading sales ...")
    sales, sales_notes = load_sales(sales_path)
    print("Loading inventory ...")
    inventory, inv_notes = load_inventory(inv_path)
    print(f"  Inventory open-ended (year 9999) records detected: {int(inventory['open_ended'].sum()):,}")
    for label, n in [("sales", sales_notes["rows_dropped_unparseable_date"]),
                     ("inventory", inv_notes["rows_dropped_unparseable_date"])]:
        if n:
            print(f"  WARNING: {n:,} {label} rows had an unreadable date and were left out "
                  f"(see data_quality_report.json). Check the date columns in the {label} CSV.")

    data_end = infer_data_end(sales, inventory)
    inventory = close_open_ended(inventory, data_end)
    last_week = last_complete_week_start(data_end)
    data_start = min(sales["txn_date"].min(), inventory["start_date"].min())
    first_week = first_complete_week_start(data_start)
    print(f"Data runs {data_start.date()} to {data_end.date()}. "
          f"Weekly panels cover complete weeks {first_week.date()} to {last_week.date()}.")

    print("Building weekly closing-stock table ...")
    inv_week = build_inventory_week_close(inventory, first_week, last_week)

    panels = {}
    for level in cfg.LEVELS:
        print(f"Building weekly panel: {level} ...")
        panels[level] = build_weekly_panel(sales, inventory, level, first_week, last_week)

    print("Writing quality report ...")
    report = build_quality_report(sales, inventory, sales_notes, inv_notes, data_end, first_week,
                                  last_week, panels)

    print("Saving prepared files ...")
    sales.to_parquet(cfg.SALES_CLEAN_FILE, index=False)
    inventory.to_parquet(cfg.INVENTORY_CLEAN_FILE, index=False)
    inv_week.to_parquet(cfg.INVENTORY_WEEK_CLOSE_FILE, index=False)
    for level, p in panels.items():
        p.to_parquet(cfg.panel_file(level), index=False)

    meta = {
        "data_start": sales["txn_date"].min(),
        "data_end": data_end,
        "first_week_start": first_week,
        "last_complete_week_start": last_week,
        "inventory_snapshot_as_of": data_end,
        "horizon_weeks": cfg.HORIZON_WEEKS,
        "levels": list(cfg.LEVELS.keys()),
        "sales_file": os.path.basename(sales_path),
        "inventory_file": os.path.basename(inv_path),
    }
    with open(cfg.PREP_META_FILE, "w") as f:
        json.dump(_py(meta), f, indent=2)
    with open(cfg.DATA_QUALITY_FILE, "w") as f:
        json.dump(_py(report), f, indent=2)

    print("\nDONE. Summary:")
    print(f"  Sales rows:      {len(sales):,}")
    print(f"  Inventory rows:  {len(inventory):,}")
    print(f"  Returns kept:    {report['sales']['return_rows']:,} rows")
    print(f"  Negative stock kept (flagged): {report['inventory']['negative_on_hand_rows_kept']:,} rows")
    print(f"  Sales rows with known opening stock (previous-day record): "
          f"{report['compatibility']['sales_rows_with_known_opening_stock_prev_day']:.1%}")
    print(f"  Prepared files saved in: {cfg.PREPARED_DIR}")
    return meta


def main(argv=None):
    parser = argparse.ArgumentParser(description="Prepare the retail sales and inventory data.")
    parser.add_argument("--data-dir", default=cfg.DATA_DIR, help="Folder containing the two CSV files")
    args = parser.parse_args(argv)
    try:
        prepare_all(args.data_dir)
    except (FileNotFoundError, ValueError) as e:
        print(f"\nERROR: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()