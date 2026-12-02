"""
Inventory Demand Forecasting Platform
=======================================================
Run with: streamlit run app.py

Needs the files produced by the earlier phases (run these once, from this folder):
    python -m src.data_prep
    python -m src.train_model
    python -m src.inference_utils

Everything shown here comes from those files:
  - artifacts/forecasts/   4-week forecasts, stock tables (src/inference_utils.py)
  - artifacts/evaluation/  held-out accuracy results (src/train_model.py)
  - artifacts/models/      the trained model's feature importance

The inventory figures are a HISTORICAL snapshot (the last date in the supplied data), not live stock.
"""

import html
import inspect
import json
import math
import os

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src import config as cfg
from src import inference_utils as I

# -----------------------------------------------------------------------
# PAGE CONFIG
# -----------------------------------------------------------------------
st.set_page_config(
    page_title="Inventory Demand Forecasting Platform",
    page_icon="🧺",
    layout="wide",
    initial_sidebar_state="expanded",
)

INK = "#1E2A38"
MUTED_INK = "#5B6672"
CARD_BG = "#FFFFFF"
CARD_BORDER = "#E7E3DA"
PAGE_BG = "#FAF9F6"
ACCENT = "#2F6F5E"

STATUSES = I.STATUS_ORDER   # Critical, Warning, Healthy, Overstock, No demand, Unknown

ALERT_COLORS = {
    "Critical": "#C1443A",
    "Warning": "#D79A3B",
    "Healthy": "#2F8F5B",
    "Overstock": "#3E6FA8",
    "No demand": "#8B93A0",
    "Unknown": "#6B5B95",
}
ALERT_ICON = {
    "Critical": "🔴",
    "Warning": "🟠",
    "Healthy": "🟢",
    "Overstock": "🔵",
    "No demand": "⚪",
    "Unknown": "❓",
}
ALERT_PLAIN = {
    "Critical": "Order now",
    "Warning": "Order soon",
    "Healthy": "Well stocked",
    "Overstock": "Too much stock",
    "No demand": "No recent demand",
    "Unknown": "Stock unknown",
}
TREND_ARROW = {"up": "↑", "down": "↓", "flat": "→"}
TREND_COLOR = {"up": "#C1443A", "down": "#2F8F5B", "flat": "#8B93A0"}

MODEL_NAMES = {
    "xgboost": "XGBoost model",
    "naive_last_week": "Baseline: same as last week",
    "mean_last_4_weeks": "Baseline: average of last 4 weeks",
    "mean_last_13_weeks": "Baseline: average of last 13 weeks",
}

CUSTOM_CSS = f"""
<style>
.stock-card {{
    background: {CARD_BG};
    border: 1px solid {CARD_BORDER};
    border-radius: 14px;
    padding: 22px 26px;
    box-shadow: 0 1px 3px rgba(30,42,56,0.06);
}}
.stock-headline {{
    font-size: 1.35rem;
    font-weight: 700;
    color: {INK};
    margin-bottom: 2px;
}}
.stock-subline {{
    font-size: 0.95rem;
    color: {MUTED_INK};
    margin-bottom: 14px;
}}
.pill {{
    display: inline-block;
    padding: 5px 14px;
    border-radius: 999px;
    font-size: 13px;
    font-weight: 700;
    color: white;
    letter-spacing: 0.2px;
}}
.pill-soft {{
    display: inline-block;
    padding: 3px 10px;
    border-radius: 999px;
    font-size: 12px;
    font-weight: 600;
    background: #F0EEE8;
    color: {MUTED_INK};
}}
.stat-row {{
    display: flex;
    gap: 28px;
    margin-top: 16px;
    flex-wrap: wrap;
}}
.stat-block .stat-num {{
    font-size: 1.5rem;
    font-weight: 700;
    color: {INK};
}}
.stat-block .stat-label {{
    font-size: 0.82rem;
    color: {MUTED_INK};
}}
.action-item {{
    background: {CARD_BG};
    border: 1px solid {CARD_BORDER};
    border-left: 5px solid var(--accent);
    border-radius: 10px;
    padding: 14px 18px 6px 18px;
    margin-bottom: 10px;
}}
.action-item.done {{
    opacity: 0.5;
}}
.action-title {{
    font-weight: 700;
    color: {INK};
    font-size: 1.0rem;
}}
.action-sub {{
    color: {MUTED_INK};
    font-size: 0.88rem;
}}
.why-line {{
    color: {MUTED_INK};
    font-size: 0.85rem;
    font-style: italic;
    margin-top: 4px;
}}
.note-line {{
    color: #8A6A1F;
    font-size: 0.82rem;
    margin-top: 4px;
    margin-bottom: 8px;
}}
section[data-testid="stSidebar"] {{
    border-right: 1px solid {CARD_BORDER};
}}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# -----------------------------------------------------------------------
# SMALL HELPERS (work on old and new Streamlit versions)
# -----------------------------------------------------------------------
NEW_WIDTH_API = "width" in inspect.signature(st.plotly_chart).parameters


def show_chart(fig, content_width: bool = False, **kwargs):
    """st.plotly_chart without the deprecated use_container_width on new Streamlit versions."""
    if NEW_WIDTH_API:
        st.plotly_chart(fig, width="content" if content_width else "stretch", **kwargs)
    else:
        st.plotly_chart(fig, use_container_width=not content_width, **kwargs)


def show_table(df: pd.DataFrame, **kwargs):
    """st.dataframe that stretches to the page width on old and new Streamlit versions."""
    if NEW_WIDTH_API:
        try:
            st.dataframe(df, width="stretch", **kwargs)
            return
        except TypeError:
            pass
    st.dataframe(df, use_container_width=True, **kwargs)


def esc(value) -> str:
    return html.escape(str(value))


def fmt_date(ts) -> str:
    return pd.Timestamp(ts).strftime("%d %b %Y")


def fmt_num(x, digits: int = 0, missing: str = "n/a") -> str:
    if x is None or (isinstance(x, float) and np.isnan(x)) or pd.isna(x):
        return missing
    return f"{x:,.{digits}f}"


def fmt_weeks(x) -> str:
    if x is None or pd.isna(x):
        return "n/a"
    return "52+" if x > 52 else f"{x:.0f}"


def units_txt(qty) -> str:
    qty = int(qty)
    return f"{qty} unit" if qty == 1 else f"{qty} units"


# -----------------------------------------------------------------------
# LOAD FORECAST ARTIFACTS
# -----------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading forecasts ...")
def get_artifacts():
    return I.load_forecast_artifacts()


@st.cache_data(show_spinner=False)
def compute_recommendations(_art, lead, review, service, overstock):
    params = I.PlanningParams(lead_time_weeks=lead, review_period_weeks=review,
                              service_level=service, overstock_weeks=overstock)
    return I.recommendations(_art, params)


@st.cache_data(show_spinner=False)
def load_quality_report():
    if os.path.exists(cfg.DATA_QUALITY_FILE):
        with open(cfg.DATA_QUALITY_FILE) as f:
            return json.load(f)
    return None


try:
    art = get_artifacts()
except FileNotFoundError as e:
    st.title("🧺 Inventory Demand Forecasting Platform")
    st.error(
        "The forecast files have not been created yet.\n\n"
        "Open a terminal in this project folder and run these three commands, one after the other:\n\n"
        "`python -m src.data_prep`\n\n`python -m src.train_model`\n\n`python -m src.inference_utils`\n\n"
        f"Details: {e}"
    )
    st.stop()

META = art["meta"]
LEVEL = art["level"]
KEYS = art["keys"]
SNAPSHOT = META["inventory_snapshot_as_of"]
SNAPSHOT_LABEL = f"Historical inventory snapshot as of {fmt_date(SNAPSHOT)} (not live stock)"
GROUP_COLS = [k for k in KEYS if k != "store"]          # e.g. ["subcategory"]
MAX_DAYS = META["max_planning_days"]
MAX_TOTAL_WEEKS = math.floor(MAX_DAYS / 3.5) / 2.0      # longest lead time + review period, in weeks


def group_label(row) -> str:
    parts = [str(row[k]) for k in GROUP_COLS]
    name = " · ".join(parts) if parts else "All products"
    return f"{name} · Store {row['store']}" if "store" in KEYS else name


def item_key(row) -> str:
    return "__".join(str(row[k]) for k in KEYS)


# -----------------------------------------------------------------------
# SIDEBAR
# -----------------------------------------------------------------------
st.sidebar.markdown("## 🧺 Inventory Demand Forecasting")
st.sidebar.caption("Weekly demand forecasts and restocking guidance.")
st.sidebar.info(SNAPSHOT_LABEL)

with st.sidebar.expander("⚙️ Restocking preferences", expanded=True):
    st.caption("These are your assumptions. The data has no supplier lead times or purchase orders.")
    lead_time = st.slider("How many weeks does a supplier order take to arrive?",
                          0.5, MAX_TOTAL_WEEKS - 0.5, min(2.0, MAX_TOTAL_WEEKS - 0.5), 0.5)
    review_max = min(2.0, MAX_TOTAL_WEEKS - lead_time)
    if review_max > 0.5:
        review_period = st.slider("How many weeks between orders?", 0.5, review_max, min(1.0, review_max), 0.5)
    else:
        review_period = 0.5
        st.caption("Weeks between orders: 0.5 (the longest the forecast supports with this lead time).")
    service_pct = st.slider("Service level - chance of not running out (%)", 80, 99, 95)
    overstock_weeks = st.slider("Call it 'too much stock' above (weeks of cover)", 8, 52,
                                int(I.DEFAULT_OVERSTOCK_WEEKS))
    st.caption(f"Lead time + weeks between orders can be at most {MAX_TOTAL_WEEKS:g} weeks, "
               "because the forecast covers 4 weeks.")

try:
    recs = compute_recommendations(art, float(lead_time), float(review_period),
                                   service_pct / 100.0, float(overstock_weeks))
except ValueError as e:
    st.error(str(e))
    st.stop()

recs = recs.copy()
recs["status"] = recs["status"].astype(str)
recs["item_key"] = recs.apply(item_key, axis=1)
recs["group_label"] = recs.apply(group_label, axis=1)
recs["recent_weekly"] = recs["units_last_4w"] / 4.0

# Groups with no stock records can arrive without category/division; fill them from other rows of the same group.
if GROUP_COLS:
    for _c in ["category", "division"]:
        if _c in recs.columns and _c not in KEYS:
            _map = recs.dropna(subset=[_c]).drop_duplicates(GROUP_COLS[-1]).set_index(GROUP_COLS[-1])[_c]
            recs[_c] = recs[_c].fillna(recs[GROUP_COLS[-1]].map(_map))


def get_trend_direction(recent_weekly: float, forecast_weekly: float,
                        rel: float = 0.2, abs_min: float = 0.25) -> str:
    """Forecast weekly demand versus the average of the last 4 weeks of sales."""
    if pd.isna(recent_weekly) or pd.isna(forecast_weekly):
        return "flat"
    diff = forecast_weekly - recent_weekly
    limit = max(abs_min, rel * recent_weekly)
    if diff > limit:
        return "up"
    if diff < -limit:
        return "down"
    return "flat"


recs["trend"] = [get_trend_direction(a, b) for a, b in zip(recs["recent_weekly"], recs["avg_weekly_demand_series"])]


def format_order_line(row) -> str:
    """Plain-language instruction for a store manager (HTML, used inside the cards)."""
    status = row["status"]
    qty = int(row["suggested_order_units"])
    stock = row["stock_units"]
    if status == "Critical":
        if pd.notna(stock) and stock <= 0:
            return f"Order <b>{units_txt(qty)}</b> now - no stock is recorded on hand for items that sell."
        return (f"Order <b>{units_txt(qty)}</b> now - stock on hand ({fmt_num(stock)}) will not cover "
                f"the {lead_time:g}-week supplier lead time.")
    if status == "Warning":
        return (f"Order <b>{units_txt(qty)}</b> soon - stock is at or below the reorder point "
                f"({row['reorder_point']:.1f} units).")
    if status == "Overstock":
        return (f"No need to order - about {fmt_weeks(row['weeks_of_cover'])} weeks of stock; "
                "consider a promotion to move extra stock.")
    if status == "No demand":
        return "No sales in the last 13 weeks (or a near-zero forecast) - no order suggested."
    if status == "Unknown":
        return "No inventory record for this group - stock is unknown, so no order is suggested. Check the shelf."
    return "No action needed right now."


def explain_alert(row) -> str:
    """'Why this alert' one-liner: adds the forecast numbers behind the instruction above it."""
    status = row["status"]
    if status == "Unknown":
        return "Because none of the items in this group has an inventory record, so stock cannot be judged."
    if status == "Critical":
        base = (f"about {row['lead_time_demand']:.1f} units are expected to sell during the "
                f"{lead_time:g}-week lead time")
    elif status == "Warning":
        base = (f"expected sales over the lead time ({row['lead_time_demand']:.1f} units) plus safety stock "
                f"({row['safety_stock']:.1f}) is more than the stock on hand")
    elif status == "Overstock":
        base = f"only about {row['avg_weekly_demand']:.1f} units a week are expected to sell"
    elif status == "No demand":
        base = "nothing has sold in the last 13 weeks"
    else:
        base = "stock on hand covers the expected demand"
    text = "Because " + base
    if row["trend"] == "up" and status in ("Critical", "Warning", "Healthy"):
        text += ", and demand is forecast to rise"
    elif row["trend"] == "down" and status in ("Critical", "Warning"):
        text += ", although demand is forecast to ease"
    text += "."
    f1, s1 = row.get("f1", 0), row.get("s1", 0)
    if status != "No demand" and f1 and s1 >= f1:
        text += " Weekly sales for this group are lumpy, so treat the forecast as a rough guide."
    return text


def stock_health_gauge(weeks_left, status: str, max_weeks: float = 12):
    """A simple ring gauge showing weeks-of-stock-left at a glance."""
    known = weeks_left is not None and not pd.isna(weeks_left)
    capped = min(float(weeks_left), max_weeks) if known else 0.0
    pct = capped / max_weeks
    color = ALERT_COLORS.get(status, "#999")
    fig = go.Figure(go.Pie(
        values=[pct, 1 - pct] if known else [0.0, 1.0],
        hole=0.72,
        marker=dict(colors=[color, "#EFECE3"]),
        textinfo="none",
        sort=False,
        direction="clockwise",
        rotation=0,
    ))
    label = fmt_weeks(weeks_left) if known else "n/a"
    fig.update_layout(
        showlegend=False,
        margin=dict(t=0, b=0, l=0, r=0),
        height=180, width=180,
        annotations=[dict(
            text=f"<b>{label}</b><br><span style='font-size:11px;color:{MUTED_INK}'>weeks left</span>",
            x=0.5, y=0.5, showarrow=False, font=dict(size=22, color=INK),
        )],
    )
    return fig


# session state for "mark as ordered" checkboxes (resets when new forecasts are built)
forecast_key = str(META["origin_week"])
if "ordered_items" not in st.session_state or st.session_state.get("_forecast_key") != forecast_key:
    st.session_state.ordered_items = set()
    st.session_state._forecast_key = forecast_key

# -----------------------------------------------------------------------
# HEADER
# -----------------------------------------------------------------------
st.title("🧺 Inventory Demand Forecasting Platform")
fw0, fw1 = META["forecast_weeks"]
st.caption(
    f"Forecast for the 4 weeks starting {fmt_date(fw0)} (to the week starting {fmt_date(fw1)}). "
    f"📦 {SNAPSHOT_LABEL}."
)
if not META.get("model_beats_best_baseline", True):
    st.warning("On the held-out test weeks this model did not clearly beat a simple baseline. Treat forecasts with care.")

counts = recs["status"].value_counts().reindex(STATUSES).fillna(0).astype(int)
n_critical = int(counts["Critical"])
if n_critical > 0:
    st.markdown(
        f"### 🔴 {n_critical} product group{'s' if n_critical != 1 else ''} need"
        f"{'s' if n_critical == 1 else ''} ordering **now**"
    )
else:
    st.markdown("### 🟢 Nothing urgent right now")

kcols = st.columns(len(STATUSES))
for col, name in zip(kcols, STATUSES):
    col.metric(f"{ALERT_ICON[name]} {ALERT_PLAIN[name]}", int(counts[name]))

st.markdown("---")

tab_overview, tab_drilldown, tab_summary, tab_about = st.tabs(
    ["✅ What to restock", "🔍 Look up an item", "📤 Order summary", "ℹ️ About this forecast"]
)

# =========================================================================
# TAB 1: OVERVIEW
# =========================================================================
with tab_overview:
    st.markdown("#### Restock list")
    st.caption("Most urgent first. Each row is a store × product group; use the filters to narrow it down.")

    colf1, colf2, colf3, colf4 = st.columns([2, 1.3, 1.3, 1.4])
    with colf1:
        alert_filter = st.multiselect(
            "Show", options=STATUSES, default=["Critical", "Warning"],
            format_func=lambda x: f"{ALERT_ICON[x]} {ALERT_PLAIN[x]}",
        )
    with colf2:
        store_filter = st.multiselect("Store", options=sorted(recs["store"].dropna().unique().tolist()), default=[])
    with colf3:
        cat_col = "category" if "category" in recs.columns else ("division" if "division" in recs.columns else None)
        category_filter = st.multiselect(
            cat_col.capitalize() if cat_col else "Category",
            options=sorted(recs[cat_col].dropna().unique().tolist()) if cat_col else [], default=[],
        )
    with colf4:
        hide_ordered = st.checkbox("Hide groups already ordered", value=False)

    filtered = recs.copy()
    if alert_filter:
        filtered = filtered[filtered["status"].isin(alert_filter)]
    if store_filter:
        filtered = filtered[filtered["store"].isin(store_filter)]
    if category_filter and cat_col:
        filtered = filtered[filtered[cat_col].isin(category_filter)]
    if hide_ordered:
        filtered = filtered[~filtered["item_key"].isin(st.session_state.ordered_items)]

    filtered = filtered.assign(_rank=filtered["status"].map({s: i for i, s in enumerate(STATUSES)})) \
        .sort_values(["_rank", "suggested_order_units", "forecast_next_4w"], ascending=[True, False, False]) \
        .drop(columns="_rank")

    st.markdown(" ")

    if len(filtered) == 0:
        st.info("Nothing matches these filters. Try widening your selection above.")
    else:
        top_n = 12
        for _, row in filtered.head(top_n).iterrows():
            color = ALERT_COLORS.get(row["status"], "#999")
            weeks_txt = f"{fmt_weeks(row['weeks_of_cover'])} weeks" if pd.notna(row["weeks_of_cover"]) else "n/a weeks"
            stock_txt = f"{units_txt(row['stock_units'])} on hand" if pd.notna(row["stock_units"]) else "stock unknown"
            is_ordered = row["item_key"] in st.session_state.ordered_items
            trend_dir = row["trend"]
            sub_parts = [esc(row[c]) for c in ["category", "division"] if c in row.index and c not in KEYS]

            card_class = "action-item done" if is_ordered else "action-item"
            col_check, col_body = st.columns([0.35, 6.5])

            with col_check:
                st.write("")
                checked = st.checkbox(
                    "Ordered", key=f"chk_{row['item_key']}", value=is_ordered,
                    label_visibility="collapsed",
                )
                if checked and row["item_key"] not in st.session_state.ordered_items:
                    st.session_state.ordered_items.add(row["item_key"])
                    st.rerun()
                elif not checked and row["item_key"] in st.session_state.ordered_items:
                    st.session_state.ordered_items.discard(row["item_key"])
                    st.rerun()

            with col_body:
                note_html = f'<div class="note-line">⚠ {esc(row["data_note"])}</div>' if row["data_note"] else ""
                st.markdown(
                    f"""
                    <div class="{card_class}" style="--accent:{color}; border-left-color:{color};">
                        <span class="pill" style="background-color:{color}">
                            {ALERT_ICON[row['status']]} {ALERT_PLAIN[row['status']]}
                        </span>
                        <span class="pill-soft" style="margin-left:6px;">
                            <span style="color:{TREND_COLOR[trend_dir]};font-weight:800;">
                                {TREND_ARROW[trend_dir]}
                            </span> trend
                        </span>
                        &nbsp;
                        <br>
                        <span class="action-title">{esc(row['group_label'])}</span>
                        <br>
                        <span class="action-sub">
                            {' · '.join(sub_parts)} &nbsp;|&nbsp;
                            {stock_txt} &nbsp;|&nbsp;
                            {weeks_txt} of stock left &nbsp;|&nbsp;
                            {format_order_line(row)}
                        </span>
                        <div class="why-line">{esc(explain_alert(row))}</div>
                        {note_html}
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

        if len(filtered) > top_n:
            st.caption(
                f"Showing the {top_n} most urgent of {len(filtered)} matching groups. "
                "Download the full list below."
            )

    st.markdown(" ")
    base_cols = ["store"] + GROUP_COLS + [c for c in ["category", "division"] if c not in KEYS and c in filtered.columns]
    display_cols = base_cols + ["stock_units", "forecast_next_4w", "avg_weekly_demand_series", "weeks_of_cover",
                                "safety_stock", "reorder_point", "suggested_order_units", "status", "data_note"]
    show_df = filtered[display_cols].rename(columns={
        "store": "Store", "subcategory": "Subcategory", "category": "Category", "division": "Division",
        "stock_units": "Stock on hand (units, historical)",
        "forecast_next_4w": "Forecast next 4 weeks (units)",
        "avg_weekly_demand_series": "Forecast per week (units)",
        "weeks_of_cover": "Weeks of stock left",
        "safety_stock": "Safety stock (units)",
        "reorder_point": "Reorder point (units)",
        "suggested_order_units": "Suggested order qty",
        "status": "Status", "data_note": "Data note",
    })
    for c in ["Forecast next 4 weeks (units)", "Forecast per week (units)", "Weeks of stock left",
              "Safety stock (units)", "Reorder point (units)"]:
        show_df[c] = show_df[c].round(1)
    show_df["Status"] = show_df["Status"].map(lambda s: f"{ALERT_ICON.get(s, '')} {ALERT_PLAIN.get(s, s)}")
    show_df["Stock as of"] = fmt_date(SNAPSHOT)

    with st.expander(f"View full list as a table ({len(show_df)} groups)"):
        show_table(show_df, height=380)

    st.download_button(
        "⬇ Download full restock list (CSV)",
        data=show_df.to_csv(index=False).encode("utf-8"),
        file_name="restock_list.csv",
        mime="text/csv",
    )

    st.markdown("#### Stock status across all stores")
    col_dist, col_cat = st.columns(2)

    with col_dist:
        fig = go.Figure(go.Bar(
            x=[f"{ALERT_ICON[k]} {ALERT_PLAIN[k]}" for k in counts.index],
            y=counts.values,
            marker_color=[ALERT_COLORS[k] for k in counts.index],
            text=counts.values, textposition="outside",
        ))
        fig.update_layout(
            height=320, margin=dict(t=30, b=10), yaxis_title="Number of product groups",
            plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
            font=dict(color=INK), title="By status",
        )
        show_chart(fig)

    with col_cat:
        urgent = recs[recs["status"].isin(["Critical", "Warning"])]
        if cat_col and len(urgent):
            cat_counts = urgent.groupby(cat_col).size().sort_values(ascending=False)
            fig_cat = go.Figure(go.Bar(
                x=cat_counts.values, y=cat_counts.index,
                orientation="h", marker_color=ACCENT,
                text=cat_counts.values, textposition="outside",
            ))
            fig_cat.update_layout(
                height=320, margin=dict(t=30, b=10), xaxis_title="Product groups needing attention",
                plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
                font=dict(color=INK), title=f"By {cat_col} (order now + order soon)",
            )
            show_chart(fig_cat)
        else:
            st.info("No product groups need ordering with the current settings.")

    # ---- chain-wide view ----
    with st.expander("🌐 Chain-wide forecast by category and product"):
        cat_fc = art["chain"].get("chain_category")
        if cat_fc is not None and "category" in recs.columns:
            fc_cat = cat_fc.groupby("category", as_index=False)["forecast_units"].sum() \
                .rename(columns={"forecast_units": "Forecast next 4 weeks"})
            recent_cat = recs.groupby("category", as_index=False)["units_last_4w"].sum() \
                .rename(columns={"units_last_4w": "Sold in last 4 weeks"})
            chain_cat = recent_cat.merge(fc_cat, on="category", how="outer").fillna(0.0)
            chain_cat["Change"] = np.where(chain_cat["Sold in last 4 weeks"] > 0,
                                           chain_cat["Forecast next 4 weeks"] / chain_cat["Sold in last 4 weeks"] - 1, np.nan)
            chain_cat = chain_cat.sort_values("Forecast next 4 weeks", ascending=False)
            figc = go.Figure()
            figc.add_trace(go.Bar(name="Sold in last 4 weeks", x=chain_cat["category"],
                                  y=chain_cat["Sold in last 4 weeks"], marker_color="#9AA3AD"))
            figc.add_trace(go.Bar(name="Forecast next 4 weeks", x=chain_cat["category"],
                                  y=chain_cat["Forecast next 4 weeks"], marker_color=ACCENT))
            figc.update_layout(barmode="group", height=340, margin=dict(t=30, b=10), yaxis_title="Units (all stores)",
                               plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)", font=dict(color=INK),
                               legend=dict(orientation="h", yanchor="bottom", y=1.02))
            show_chart(figc)
            tbl = chain_cat.rename(columns={"category": "Category"}).copy()
            tbl["Sold in last 4 weeks"] = tbl["Sold in last 4 weeks"].round(0)
            tbl["Forecast next 4 weeks"] = tbl["Forecast next 4 weeks"].round(0)
            tbl["Change"] = (tbl["Change"] * 100).round(0).map(lambda v: "n/a" if pd.isna(v) else f"{v:+.0f}%")
            show_table(tbl, height=300)
            st.caption("Chain-wide totals are the sum of the store-level forecasts. "
                       "Rolled up to categories, this forecast was no better than 'same as last week' in the held-out test, "
                       "so use these totals as a rough guide.")
        else:
            st.info("No chain-wide category forecast available.")

        cp = art.get("chain_product")
        if cp is not None:
            st.markdown("**Top products across the chain (separate product-level model)**")
            top = cp.groupby(["product_no", "subcategory", "category"], as_index=False)["forecast_units"].sum() \
                .sort_values("forecast_units", ascending=False).head(15)
            recent_p = art["item_stock"].groupby("product_no", as_index=False)["units_13w"].sum()
            top = top.merge(recent_p, on="product_no", how="left")
            top["Average per 4 weeks, last 13 weeks"] = (top["units_13w"].fillna(0) / 13.0 * 4).round(1)
            top["Forecast next 4 weeks"] = top["forecast_units"].round(1)
            top = top.rename(columns={"product_no": "Product", "subcategory": "Subcategory", "category": "Category"})
            show_table(top[["Product", "Subcategory", "Category", "Average per 4 weeks, last 13 weeks",
                            "Forecast next 4 weeks"]], height=420)
            cp_res = art["evaluation"]["results_by_grain"]["chain_product"]
            cx = cp_res["own_level"]["xgboost"]["overall"]
            cb = cp_res["own_level"][cp_res["best_baseline"]]["overall"]
            st.caption(f"Held-out accuracy of this product model: WAPE {cx['wape']:.2f} versus {cb['wape']:.2f} for the best "
                       "simple baseline. Product-level weekly sales are very lumpy, so errors remain large.")

# =========================================================================
# TAB 2: DRILL-DOWN
# =========================================================================
with tab_drilldown:
    st.markdown("#### Look up a product group")

    stores = sorted(recs["store"].unique().tolist())
    c1, c2 = st.columns(2)
    with c1:
        sel_store = st.selectbox("Store", stores)
    with c2:
        sub = recs[recs["store"] == sel_store]
        if GROUP_COLS:
            gcol = GROUP_COLS[-1]
            sel_group = st.selectbox(gcol.capitalize(), sorted(sub[gcol].unique().tolist()))
            sel_rows = sub[sub[gcol] == sel_group]
        else:
            st.selectbox("Group", ["All products"])
            sel_rows = sub

    if len(sel_rows) == 0:
        st.info("No data for this selection.")
    else:
        row = sel_rows.iloc[0]
        color = ALERT_COLORS.get(row["status"], "#888")
        trend_dir = row["trend"]

        col_gauge, col_text = st.columns([1, 2.2])
        with col_gauge:
            show_chart(stock_health_gauge(row["weeks_of_cover"], row["status"]), content_width=True,
                       config={"displayModeBar": False})
        with col_text:
            note_html = f'<div class="note-line">⚠ {esc(row["data_note"])}</div>' if row["data_note"] else ""
            st.markdown(
                f"""
                <div class="stock-card">
                    <span class="pill" style="background-color:{color}">
                        {ALERT_ICON[row['status']]} {ALERT_PLAIN[row['status']]}
                    </span>
                    <span class="pill-soft" style="margin-left:6px;">
                        <span style="color:{TREND_COLOR[trend_dir]};font-weight:800;">
                            {TREND_ARROW[trend_dir]}
                        </span> {trend_dir} trend
                    </span>
                    <div class="stock-headline" style="margin-top:10px;">
                        {esc(row['group_label'])}
                    </div>
                    <div class="stock-subline">{format_order_line(row)}</div>
                    <div class="why-line" style="margin-bottom:10px;">{esc(explain_alert(row))}</div>
                    {note_html}
                    <div class="stat-row">
                        <div class="stat-block">
                            <div class="stat-num">{fmt_num(row['stock_units'])}</div>
                            <div class="stat-label">units on hand ({fmt_date(SNAPSHOT)}, historical)</div>
                        </div>
                        <div class="stat-block">
                            <div class="stat-num">{row['avg_weekly_demand_series']:.1f}</div>
                            <div class="stat-label">forecast units per week (typical error ±{row['s1']:.1f})</div>
                        </div>
                        <div class="stat-block">
                            <div class="stat-num">{row['reorder_point']:.1f}</div>
                            <div class="stat-label">reorder point (incl. {row['safety_stock']:.1f} safety stock)</div>
                        </div>
                        <div class="stat-block">
                            <div class="stat-num">{int(row['suggested_order_units'])}</div>
                            <div class="stat-label">units to order</div>
                        </div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.markdown(" ")
        st.markdown("##### Weekly sales & forecast")
        mask_p = pd.Series(True, index=art["panel"].index)
        mask_f = pd.Series(True, index=art["forecast"].index)
        for k in KEYS:
            mask_p &= art["panel"][k] == row[k]
            mask_f &= art["forecast"][k] == row[k]
        hist = art["panel"][mask_p].sort_values("week_start").tail(26)
        fut = art["forecast"][mask_f].sort_values("target_week")

        fig2 = go.Figure()
        fig2.add_trace(go.Scatter(
            x=hist["week_start"], y=hist["units"],
            name="Actual units sold", mode="lines", line=dict(color="#9AA3AD", width=1.5),
        ))
        if art.get("heldout") is not None:
            mask_h = (art["heldout"]["horizon"] == 1)
            for k in KEYS:
                mask_h &= art["heldout"][k] == row[k]
            ho = art["heldout"][mask_h].sort_values("target_week")
            if len(ho):
                fig2.add_trace(go.Scatter(
                    x=ho["target_week"], y=ho["pred_xgboost"],
                    name="1-week-ahead forecasts (held-out test weeks)", mode="lines+markers",
                    line=dict(color="#3E6FA8", width=1.5, dash="dash"),
                ))
        fig2.add_trace(go.Scatter(
            x=fut["target_week"], y=fut["forecast_units"],
            name="Forecast (next 4 weeks)", mode="lines+markers",
            line=dict(color=ACCENT, width=2.5),
            error_y=dict(type="data", array=fut["typical_error_units"], visible=True, color="#9CBFB3"),
        ))
        fig2.update_layout(
            height=420, yaxis=dict(title="Units per week"),
            legend=dict(orientation="h", yanchor="bottom", y=1.02),
            margin=dict(t=40), plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
            font=dict(color=INK),
        )
        show_chart(fig2)
        st.caption("Bars on the forecast show the typical forecast error (RMSE) seen on held-out test weeks. "
                   "Dashed line: forecasts the model made one week ahead for the test weeks, compared with what actually sold.")

        st.markdown("##### Items in this group")
        params_now = I.PlanningParams(float(lead_time), float(review_period), service_pct / 100.0, float(overstock_weeks))
        iv = I.item_view({k: row[k] for k in KEYS}, row, art["item_stock"], LEVEL, params_now)
        if len(iv) == 0:
            st.info("No items found for this group.")
        else:
            iv_show = iv.rename(columns={
                "product_no": "Product", "stock_state": "Stock state", "qty_on_hand": "Units on hand (recorded)",
                "stock_status": "Price status", "unit_price": "Unit price", "units_13w": "Units sold (13 wks)",
                "share_of_series_13w": "Share of group sales", "item_weekly_demand": "Weekly demand (allocated)",
                "item_weeks_of_cover": "Weeks of stock left", "item_alert": "Alert",
                "suggested_order_units": "Suggested order (allocated)",
                "store": "Store", "subcategory": "Subcategory", "category": "Category", "division": "Division",
            }).copy()
            iv_show["Unit price"] = iv_show["Unit price"].where(iv_show["Unit price"] > 0)
            iv_show["Share of group sales"] = (iv_show["Share of group sales"] * 100).round(0).astype(int).astype(str) + "%"
            for c in ["Weekly demand (allocated)", "Weeks of stock left"]:
                iv_show[c] = iv_show[c].round(1)
            show_table(iv_show, height=320)
            st.caption("Item figures are an allocation of the group forecast by each item's share of the last 13 weeks of sales, "
                       "not separate item forecasts. Items with no inventory record show 'No inventory record': "
                       "their stock is unknown (not zero) and no order is suggested for them.")

# =========================================================================
# TAB 3: ORDER SUMMARY
# =========================================================================
with tab_summary:
    st.markdown("#### Order summary")
    st.caption("A ready-to-send summary of what needs ordering, grouped by category and store.")

    to_order = recs[recs["status"].isin(["Critical", "Warning"]) & (recs["suggested_order_units"] > 0)].copy()
    sort_cols = [c for c in ["category", "division"] if c in to_order.columns][:1] + ["store"]
    to_order = to_order.sort_values(sort_cols + ["suggested_order_units"], ascending=[True] * len(sort_cols) + [False])

    if len(to_order) == 0:
        st.info("Nothing needs ordering with the current settings - nothing to summarize.")
    else:
        group_options = {}
        if "category" in to_order.columns:
            group_options["Category"] = "category"
        elif "division" in to_order.columns:
            group_options["Division"] = "division"
        group_options["Store"] = "store"
        group_label_choice = st.radio("Group summary by", list(group_options.keys()), horizontal=True)
        group_by = group_options[group_label_choice]

        lines = [
            "RESTOCK ORDER SUMMARY",
            f"Forecast: 4 weeks starting {fmt_date(fw0)}",
            f"Stock: {SNAPSHOT_LABEL}",
            f"Assumptions: supplier lead time {lead_time:g} wk, {review_period:g} wk between orders, "
            f"service level {service_pct}%",
            "Stock already on order is unknown and is NOT subtracted - check open orders before sending.",
            "",
        ]
        total_units = 0
        for group_val, group_df in to_order.groupby(group_by):
            lines.append(f"== {group_label_choice}: {group_val} ==")
            for _, r in group_df.iterrows():
                qty = int(r["suggested_order_units"])
                total_units += qty
                urgency = "URGENT" if r["status"] == "Critical" else "soon"
                lines.append(f"  - {r['group_label']}: order {units_txt(qty)} [{urgency}]")
            lines.append("")
        lines.append(f"TOTAL TO ORDER: {units_txt(total_units)}")
        summary_text = "\n".join(lines)

        st.text_area("Summary (copy or download below)", summary_text, height=380)

        col_dl1, col_dl2, col_dl3 = st.columns(3)
        with col_dl1:
            st.download_button(
                "⬇ Download summary (.txt)",
                data=summary_text.encode("utf-8"),
                file_name="order_summary.txt",
                mime="text/plain",
            )
        with col_dl2:
            export_cols = ["store"] + GROUP_COLS + [c for c in ["category", "division"] if c not in KEYS and c in to_order.columns] \
                + ["stock_units", "suggested_order_units", "status"]
            csv_export = to_order[export_cols].rename(columns={"suggested_order_units": "Order Qty", "stock_units": "Stock on hand (historical)"})
            csv_export["Stock as of"] = fmt_date(SNAPSHOT)
            st.download_button(
                "⬇ Download summary (.csv)",
                data=csv_export.to_csv(index=False).encode("utf-8"),
                file_name="order_summary.csv",
                mime="text/csv",
            )
        with col_dl3:
            params_now = I.PlanningParams(float(lead_time), float(review_period), service_pct / 100.0, float(overstock_weeks))
            parts = [I.item_view({k: r[k] for k in KEYS}, r, art["item_stock"], LEVEL, params_now) for _, r in to_order.iterrows()]
            item_orders = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
            if len(item_orders):
                item_orders = item_orders[item_orders["suggested_order_units"] > 0]
                item_orders = item_orders.rename(columns={"suggested_order_units": "Suggested order (allocated)"})
            st.download_button(
                "⬇ Download item-level split (.csv)",
                data=item_orders.to_csv(index=False).encode("utf-8"),
                file_name="order_item_split.csv",
                mime="text/csv",
            )
        st.caption("The item-level split divides each group's order across items with a stock record, "
                   "by their share of the last 13 weeks of sales.")

# =========================================================================
# TAB 4: ABOUT
# =========================================================================
with tab_about:
    report = art["evaluation"]
    design = report["evaluation_design"]
    chosen_res = report["results_by_grain"][LEVEL]
    own = chosen_res["own_level"]

    st.markdown("#### How this works")
    st.markdown(
        f"""
        The model looks at each store × product group's recent weekly sales, prices, returns and recorded
        stock, and forecasts units sold for each of the next 4 weeks. It then compares the forecast with the
        stock recorded on **{fmt_date(SNAPSHOT)}** to tell you what needs restocking.

        - **Order now** - stock will not cover the supplier lead time
        - **Order soon** - stock is at or below the reorder point
        - **Well stocked** - no action needed
        - **Too much stock** - more than {overstock_weeks} weeks of forecast demand on hand
        - **No recent demand** - nothing sold in the last 13 weeks, so no order is suggested
        - **Stock unknown** - no inventory record for the group, so stock is **not** assumed to be zero
        """
    )

    st.markdown("#### About the trend arrows")
    st.markdown(
        "The arrow compares the forecast per week with the average of the last 4 weeks of sales. "
        "↑ forecast above recent sales, ↓ below, → about the same."
    )

    st.markdown("#### Forecast accuracy (held-out test weeks only)")
    st.write(
        f"The model was tested the way it is used: at each of {len(design['fold_origins'])} forecast dates "
        f"({', '.join(fmt_date(d) for d in design['fold_origins'])}) it was trained only on data known by then and "
        f"forecast 1-4 weeks ahead. The forecasts were compared with what really sold in the weeks "
        f"**{fmt_date(design['test_target_weeks'][0])} to {fmt_date(design['test_target_weeks'][1])}**."
    )
    rows = []
    for key in ["xgboost", "naive_last_week", "mean_last_4_weeks", "mean_last_13_weeks"]:
        o = own[key]["overall"]
        rows.append({"Method": MODEL_NAMES[key], "MAE (units/week)": round(o["mae"], 3), "RMSE (units/week)": round(o["rmse"], 3),
                     "WAPE": round(o["wape"], 3), "Bias": f"{o['bias_pct']:+.1%}", "MASE": round(o["mase"], 3)})
    st.dataframe(pd.DataFrame(rows), hide_index=True)
    st.caption(f"Grain: {LEVEL.replace('_', ' × ')}. {own['xgboost']['overall']['n_rows']:,} held-out forecasts. "
               "WAPE = total absolute error ÷ total units sold (lower is better). Bias > 0 means over-forecasting. "
               "MASE < 1 means better than the in-sample 'same as last week' forecast.")

    hrows = []
    best = chosen_res["best_baseline"]
    for h in ["1", "2", "3", "4"]:
        hx, hb = own["xgboost"]["by_horizon"][h], own[best]["by_horizon"][h]
        hrows.append({"Weeks ahead": int(h), "Model WAPE": round(hx["wape"], 3), f"{MODEL_NAMES[best]} WAPE": round(hb["wape"], 3),
                      "Model bias": f"{hx['bias_pct']:+.1%}", "Held-out forecasts": hx["n_rows"]})
    st.dataframe(pd.DataFrame(hrows), hide_index=True)

    fm = report["final_model"]
    st.caption(f"The model in use was then retrained on all data (forecast targets {fmt_date(fm['train_target_weeks'][0])} to "
               f"{fmt_date(fm['train_target_weeks'][1])}, {fm['train_rows']:,} rows), so it has no test score of its own; "
               "the table above describes the same procedure on the test weeks.")
    st.info("Weekly demand for a single store and product group is hard to forecast. Read the typical-error bars on the "
            "item page, and treat suggested orders as a starting point, not an instruction.")

    with st.expander("Technical details: grain choice, feature importance, feature test"):
        sel = report["grain_selection"]
        st.markdown(f"**Grain kept: {LEVEL.replace('_', ' × ')}.** {sel['reason']}")
        gr = []
        for lv in cfg.COMPARISON_LEVELS + ["chain_product"]:
            r = report["results_by_grain"][lv]
            x = r["own_level"]["xgboost"]["overall"]
            b = r["own_level"][r["best_baseline"]]["overall"]
            gr.append({"Grain": lv.replace("_", " × "), "Model WAPE": round(x["wape"], 3),
                       "Best baseline WAPE": round(b["wape"], 3), "Model MAE": round(x["mae"], 3), "Model RMSE": round(x["rmse"], 3)})
        st.dataframe(pd.DataFrame(gr), hide_index=True)
        if report.get("ablation"):
            st.markdown("**Which information helps (same test; for information only, the feature set was not tuned on it):**")
            ab = pd.DataFrame([{"Feature set": k.replace("_", " "), "WAPE": round(v["wape"], 3), "MAE": round(v["mae"], 3),
                                "RMSE": round(v["rmse"], 3), "MASE": round(v["mase"], 3)} for k, v in report["ablation"].items()])
            st.dataframe(ab, hide_index=True)
            st.caption("The calendar group (week of year, month) is not used: the data starts in June 2025, so the forecast "
                       "weeks fall on calendar positions the model has never seen.")
        imp = art.get("importance")
        if imp is not None and len(imp):
            st.markdown("**What the forecast pays attention to** (share of the model's total gain; this is not an accuracy measure):")
            top_imp = imp.head(12).sort_values("importance_share")
            fig3 = px.bar(top_imp, x="importance_share", y="feature", orientation="h", color_discrete_sequence=[ACCENT])
            fig3.update_layout(height=380, margin=dict(t=10), plot_bgcolor="rgba(0,0,0,0)",
                               paper_bgcolor="rgba(0,0,0,0)", font=dict(color=INK))
            show_chart(fig3)

    st.markdown("#### How the order quantities are calculated")
    with st.expander("Show the formulas"):
        st.markdown(
            f"""
            Your settings now: lead time **{lead_time:g} weeks**, **{review_period:g} weeks** between orders,
            service level **{service_pct}%**.

            - **Demand over the lead time** = forecast units for the days between the stock date and the end of the lead time
              (only the part of week 1 after {fmt_date(SNAPSHOT)} is counted)
            - **Safety stock** = z × typical forecast error over the lead time. z comes from the service level; the typical error
              comes from this model's held-out test errors by forecast size and weeks ahead (weekly errors assumed independent)
            - **Reorder point** = demand over the lead time + safety stock
            - **Order-up-to level** = demand over (lead time + weeks between orders) + safety stock over that period
            - **Suggested order** = order-up-to level − stock on hand, only when stock is at or below the reorder point
            - **Weeks of stock left** = stock on hand ÷ forecast units per week
            - Only items **with** an inventory record are counted, on both the stock side and the demand side
            """
        )

    st.markdown("#### Assumptions and limits")
    for text in META["assumptions"]:
        st.markdown(f"- {text}")
    inc = int(recs["stock_data_incomplete"].sum())
    unk = int((recs["status"] == "Unknown").sum())
    st.markdown(
        f"- In this data, **{inc:,} of {len(recs):,}** product groups have recently sold items with no inventory record, "
        f"and **{unk:,}** groups have no stock record at all. Stock-out risk is therefore likely understated."
    )
    st.markdown(
        "- The supplied data covers under one year (about 46 weeks), so yearly seasonality cannot be learned or tested."
    )

    st.markdown("#### Not available in the supplied data (so not used or shown)")
    st.markdown(
        "Weather, epidemic flags, competitor prices, planned promotions or discount rates, regions, purchase orders, "
        "supplier lead times, stock on order, and live inventory."
    )

    quality = load_quality_report()
    if quality:
        with st.expander("Data facts from the supplied files"):
            s_, i_ = quality["sales"], quality["inventory"]
            st.markdown(
                f"- Sales: {s_['rows']:,} rows, {fmt_date(s_['date_min'])} to {fmt_date(s_['date_max'])}; "
                f"{s_['return_rows']:,} return rows kept (tracked separately, never netted into demand)\n"
                f"- Inventory: {i_['rows']:,} records; {i_['negative_on_hand_rows_kept']:,} negative-stock records kept and flagged; "
                f"{i_['open_ended_records']:,} open-ended records closed at {fmt_date(i_['open_ended_closed_at'])}\n"
                f"- Sales rows with a known previous-day opening stock record: "
                f"{quality['compatibility']['sales_rows_with_known_opening_stock_prev_day']:.1%}"
            )