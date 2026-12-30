"""
Upload orders_clean.csv to Neon PostgreSQL
==========================================
Run: python upload_to_neon.py

Requirements:
    pip install pandas sqlalchemy psycopg2-binary
"""

import pandas as pd
from sqlalchemy import create_engine, text
from pathlib import Path

CLEAN = Path("data/clean/orders_clean.csv")

# Connection string — drop channel_binding (not supported by psycopg2)
RAW_URL = (
    "postgresql://neondb_owner:npg_LHuRYh1cor9e"
    "@ep-square-haze-bkzzdctu-pooler.c-2.ap-southeast-2.aws.neon.tech"
    "/neondb?sslmode=require"
)
DB_URL = RAW_URL.replace("postgresql://", "postgresql+psycopg2://", 1)

print("── Connecting to Neon ────────────────────────────────────────")
engine = create_engine(DB_URL, connect_args={"connect_timeout": 30})

with engine.connect() as conn:
    conn.execute(text("SELECT 1"))
print("  ✅ Connected")

print("\n── Loading CSV ───────────────────────────────────────────────")
df = pd.read_csv(CLEAN, parse_dates=["invoicedate"])
print(f"  Rows : {len(df):,}  |  Columns : {df.shape[1]}")

print("\n── Uploading → orders_clean ──────────────────────────────────")
df.to_sql(
    name="orders_clean",
    con=engine,
    if_exists="replace",
    index=False,
    chunksize=1000,
    method="multi",
)

with engine.connect() as conn:
    count = conn.execute(text("SELECT COUNT(*) FROM orders_clean")).scalar()
print(f"  ✅ Uploaded  — {count:,} rows in Neon")