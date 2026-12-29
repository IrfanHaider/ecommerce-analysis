"""
E-commerce Customer Analysis — Step 1: Data Cleaning
=====================================================
Input  : data/raw/<your_file>.csv
Output : data/clean/orders_clean.csv

Requirements:
    pip install pandas numpy
"""

import pandas as pd
import numpy as np
from pathlib import Path

# ── CHANGE THIS TO YOUR CSV FILENAME ──────────────────────────────────────
CSV_FILENAME = "online_retail_II.csv"
# ──────────────────────────────────────────────────────────────────────────

RAW   = Path(f"data/raw/{CSV_FILENAME}")
CLEAN = Path("data/clean/orders_clean.csv")
CLEAN.parent.mkdir(parents=True, exist_ok=True)

log = []
def note(msg): print(msg); log.append(msg)

# ══════════════════════════════════════════════════════════════════════════
# STEP 1 — LOAD
# ══════════════════════════════════════════════════════════════════════════
note("── STEP 1: LOAD ──────────────────────────────────────────────")
df = pd.read_csv(
    RAW,
    dtype={"Customer ID": str},
    encoding="utf-8",
    on_bad_lines="skip"
)
note(f"Shape : {df.shape[0]:,} rows × {df.shape[1]} columns")
note(f"Columns : {df.columns.tolist()}")
raw_rows = len(df)

# ══════════════════════════════════════════════════════════════════════════
# STEP 2 — COLUMN NAMES  (strip, lowercase, spaces → underscore)
# ══════════════════════════════════════════════════════════════════════════
note("\n── STEP 2: COLUMN NAMES ──────────────────────────────────────")
df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_")
note(f"Cleaned columns : {df.columns.tolist()}")

# ══════════════════════════════════════════════════════════════════════════
# STEP 3 — DUPLICATES
# ══════════════════════════════════════════════════════════════════════════
note("\n── STEP 3: DUPLICATES ────────────────────────────────────────")
dupes = df.duplicated().sum()
note(f"Duplicate rows found : {dupes:,} → removed")
df.drop_duplicates(inplace=True)

# ══════════════════════════════════════════════════════════════════════════
# STEP 4 — REMOVE CANCELLED ORDERS  (invoice starts with 'C')
# ══════════════════════════════════════════════════════════════════════════
note("\n── STEP 4: CANCELLED ORDERS ──────────────────────────────────")
cancelled = df["invoice"].astype(str).str.startswith("C")
note(f"Cancelled rows : {cancelled.sum():,} → removed")
df = df[~cancelled].copy()

# ══════════════════════════════════════════════════════════════════════════
# STEP 5 — REMOVE NEGATIVE / ZERO QUANTITY
# ══════════════════════════════════════════════════════════════════════════
note("\n── STEP 5: QUANTITY ──────────────────────────────────────────")
bad = df["quantity"] <= 0
note(f"Rows with quantity ≤ 0 : {bad.sum():,} → removed")
df = df[df["quantity"] > 0].copy()

# ══════════════════════════════════════════════════════════════════════════
# STEP 6 — REMOVE ZERO / NEGATIVE PRICE
# ══════════════════════════════════════════════════════════════════════════
note("\n── STEP 6: PRICE ─────────────────────────────────────────────")
bad = df["price"] <= 0
note(f"Rows with price ≤ 0 : {bad.sum():,} → removed")
df = df[df["price"] > 0].copy()

# ══════════════════════════════════════════════════════════════════════════
# STEP 7 — MISSING CUSTOMER ID
# ══════════════════════════════════════════════════════════════════════════
note("\n── STEP 7: MISSING CUSTOMER ID ───────────────────────────────")
missing = df["customer_id"].isna().sum()
pct     = missing / len(df) * 100
note(f"Missing customer_id : {missing:,} ({pct:.1f}%) → removed")
df = df[df["customer_id"].notna()].copy()

# ══════════════════════════════════════════════════════════════════════════
# STEP 8 — PARSE INVOICE DATE
# ══════════════════════════════════════════════════════════════════════════
note("\n── STEP 8: DATES ─────────────────────────────────────────────")
df["invoicedate"] = pd.to_datetime(df["invoicedate"], errors="coerce")
nulls = df["invoicedate"].isna().sum()
note(f"Unparseable dates : {nulls} → removed")
df = df[df["invoicedate"].notna()].copy()

df["year"]        = df["invoicedate"].dt.year
df["month"]       = df["invoicedate"].dt.month
df["month_name"]  = df["invoicedate"].dt.strftime("%b")
df["day_of_week"] = df["invoicedate"].dt.day_name()
df["hour"]        = df["invoicedate"].dt.hour

# ══════════════════════════════════════════════════════════════════════════
# STEP 9 — STANDARDISE COUNTRY
# ══════════════════════════════════════════════════════════════════════════
note("\n── STEP 9: COUNTRY ───────────────────────────────────────────")
note(f"Unique countries before : {df['country'].nunique()}")
df["country"] = df["country"].str.strip().str.title()
df["country"] = df["country"].replace({
    "Eire":               "Ireland",
    "Rsa":                "South Africa",
    "Usa":                "United States",
    "Unspecified":        "Unknown",
    "European Community": "Unknown",
})
note(f"Unique countries after  : {df['country'].nunique()}")

# ══════════════════════════════════════════════════════════════════════════
# STEP 10 — CLEAN DESCRIPTION
# ══════════════════════════════════════════════════════════════════════════
note("\n── STEP 10: DESCRIPTION ──────────────────────────────────────")
df["description"] = df["description"].astype(str).str.strip().str.title()
noise = ["Nan","?","??","???","Check","Manual","Postage",
         "Dotcom Postage","Bank Charges","Amazon Fee"]
before = len(df)
df = df[~df["description"].isin(noise)].copy()
note(f"Removed {before - len(df):,} non-product rows")

# ══════════════════════════════════════════════════════════════════════════
# STEP 11 — ADD TOTAL PRICE COLUMN
# ══════════════════════════════════════════════════════════════════════════
note("\n── STEP 11: TOTAL PRICE ──────────────────────────────────────")
df["total_price"] = (df["quantity"] * df["price"]).round(2)
note(f"total_price range : £{df['total_price'].min():.2f} – £{df['total_price'].max():,.2f}")

# ══════════════════════════════════════════════════════════════════════════
# STEP 12 — FINAL SUMMARY
# ══════════════════════════════════════════════════════════════════════════
note("\n── STEP 12: SUMMARY ──────────────────────────────────────────")
note(f"Raw rows         : {raw_rows:,}")
note(f"Clean rows       : {len(df):,}")
note(f"Rows removed     : {raw_rows - len(df):,} ({(raw_rows-len(df))/raw_rows*100:.1f}%)")
note(f"Unique customers : {df['customer_id'].nunique():,}")
note(f"Unique products  : {df['stockcode'].nunique():,}")
note(f"Date range       : {df['invoicedate'].min().date()} → {df['invoicedate'].max().date()}")
note(f"Countries        : {df['country'].nunique()}")
note(f"Total revenue    : £{df['total_price'].sum():,.2f}")

df.to_csv(CLEAN, index=False)
note(f"\n✅  Saved → {CLEAN}")

print(f"\n📋 Full log has {len(log)} entries — access via the 'log' list")
