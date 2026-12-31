"""
Upload rfm_segments.csv to Neon PostgreSQL
==========================================
Run: python upload_rfm_to_neon.py

Requirements:
    pip install pandas sqlalchemy psycopg2-binary
"""

import pandas as pd
from sqlalchemy import create_engine, text
from pathlib import Path

RFM_PATH = Path("data/clean/rfm_segments.csv")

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
rfm = pd.read_csv(RFM_PATH)
print(f"  Rows : {len(rfm):,}  |  Columns : {rfm.shape[1]}")

print("\n── Uploading → rfm_segments ──────────────────────────────────")
rfm.to_sql(
    name="rfm_segments",
    con=engine,
    if_exists="replace",
    index=False,
    chunksize=500,
    method="multi",
)

with engine.connect() as conn:
    count = conn.execute(text("SELECT COUNT(*) FROM rfm_segments")).scalar()
print(f"  ✅ Uploaded — {count:,} rows in Neon")
