"""
Shared configuration for the Inventory Demand Forecasting Platform.

Every other module imports its constants from here so that column names,
file locations, grain definitions and assumptions stay consistent.
"""

import os

# ---------------------------------------------------------------------------
# Paths (all relative to the project root, i.e. the folder that contains app.py)
# ---------------------------------------------------------------------------
DATA_DIR = "data"                                   # put the two raw CSV files here
ARTIFACT_DIR = "artifacts"                          # everything generated goes here
PREPARED_DIR = os.path.join(ARTIFACT_DIR, "prepared")

# The raw files are found by pattern, so both "retail_sales_ml_apl.csv" and
# "retail_sales_ml_apl_1.csv" work.
SALES_FILE_PATTERN = "retail_sales_ml_apl*.csv"
INVENTORY_FILE_PATTERN = "retail_inventory_ml_apl*.csv"

# Names of the generated (prepared) files
SALES_CLEAN_FILE = os.path.join(PREPARED_DIR, "sales_clean.parquet")
INVENTORY_CLEAN_FILE = os.path.join(PREPARED_DIR, "inventory_clean.parquet")
INVENTORY_WEEK_CLOSE_FILE = os.path.join(PREPARED_DIR, "inventory_week_close.parquet")
PREP_META_FILE = os.path.join(PREPARED_DIR, "prep_meta.json")
DATA_QUALITY_FILE = os.path.join(PREPARED_DIR, "data_quality_report.json")


def panel_file(level: str) -> str:
    """Path of the weekly demand panel for one forecasting grain."""
    return os.path.join(PREPARED_DIR, f"panel_{level}.parquet")


# ---------------------------------------------------------------------------
# Raw column names -> clean snake_case names
# ---------------------------------------------------------------------------
SALES_COLUMN_MAP = {
    "Transaction Date": "txn_date",
    "Sales Type": "sales_type",
    "Is Return": "is_return",
    "Reason of Return": "return_reason",
    "Supplier": "supplier",
    "Product No": "product_no",
    "Product Description": "product_description",
    "Product Division": "division",
    "Product Category": "category",
    "Product Subcategory": "subcategory",
    "Product Segment": "segment",
    "Store": "store",
    "Sales Channel": "sales_channel",
    "Qty Sold": "qty",
    "Sales Amount": "sales_amount",
    "Cogs": "cogs",
    "Number of Transactions": "n_transactions",
}

INVENTORY_COLUMN_MAP = {
    "Start Date": "start_date",
    "End Date": "end_date",
    "Stock Status": "stock_status",
    "Supplier": "supplier",
    "Product No": "product_no",
    "Product Description": "product_description",
    "Product Division": "division",
    "Product Category": "category",
    "Product Subcategory": "subcategory",
    "Product Segment": "segment",
    "Store": "store",
    "Store Type": "store_type",
    "Sales Channel": "sales_channel",
    "Qty on hand": "qty_on_hand",
    "Stocks Selling Amount": "stock_selling_amount",
    "Cost of Stocks": "cost_of_stocks",
    "Stock Unit Selling Price": "unit_price",
    "Stock Unit Cost Price": "unit_cost",
}

# In the inventory file an End Date of 9999-12-31 means "still valid".
OPEN_ENDED_DATE_TEXT = "9999-12-31"

# Price status used when a sale / stock record is NOT at full price.
FULL_PRICE_LABEL = "Full Price"
CLEARANCE_LABEL = "Clearance"

# ---------------------------------------------------------------------------
# Forecasting grains ("levels")
# ---------------------------------------------------------------------------
# level name -> columns that identify one time series
LEVELS = {
    "store_subcategory": ["store", "subcategory"],   # primary grain (approved plan)
    "store_category": ["store", "category"],         # comparison grain
    "store_division": ["store", "division"],         # comparison grain
    "chain_subcategory": ["subcategory"],            # chain-wide insight
    "chain_category": ["category"],                  # chain-wide insight
    "chain_product": ["product_no"],                 # chain-wide product insight
}
PRIMARY_LEVEL = "store_subcategory"
COMPARISON_LEVELS = ["store_subcategory", "store_category", "store_division"]
CHAIN_LEVELS = ["chain_subcategory", "chain_category", "chain_product"]

# ---------------------------------------------------------------------------
# Time / horizon settings
# ---------------------------------------------------------------------------
HORIZON_WEEKS = 4            # forecast weeks 1..4 ahead
WEEK_START_DAY = 0           # 0 = weeks start on Monday

# ---------------------------------------------------------------------------
# Feature engineering settings (shared by training and inference)
# ---------------------------------------------------------------------------
LAG_WEEKS = [0, 1, 2, 3, 7]          # lag_0 = the origin week itself (already complete)
ROLL_WINDOWS = [4, 8, 13]            # weeks
STD_WINDOWS = [4, 8]
NONZERO_WINDOW = 8
PRICE_WINDOW = 4
RETURN_WINDOW = 8

CATEGORICAL_COLUMNS = ["store", "subcategory", "category", "division"]

# ---------------------------------------------------------------------------
# Inventory-recommendation assumptions (used in later phases).
# The data contains NO purchase-order or lead-time information, so these are
# explicit, user-adjustable assumptions, not facts derived from the data.
# ---------------------------------------------------------------------------
DEFAULT_LEAD_TIME_WEEKS = 2
DEFAULT_REVIEW_PERIOD_WEEKS = 1
DEFAULT_SERVICE_LEVEL = 0.95