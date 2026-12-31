"""
Revenue Forecasting with Prophet
=================================
Predicts next 6 months of revenue using historical monthly data.

Run: python scripts/04_forecast.py

Outputs:
  data/clean/forecast.csv       — forecast + confidence intervals
  data/clean/forecast_plot.png  — chart of actual vs predicted
"""

import pandas as pd
import numpy as np
from pathlib import Path
from prophet import Prophet
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings("ignore")

# ══════════════════════════════════════════════════════════════
# STEP 1 — LOAD DATA
# ══════════════════════════════════════════════════════════════
print("\n── STEP 1: LOAD DATA ─────────────────────────────────────────")
df = pd.read_csv("data/clean/orders_clean.csv", parse_dates=["invoicedate"])
print(f"  Rows loaded : {len(df):,}")

# ══════════════════════════════════════════════════════════════
# STEP 2 — AGGREGATE TO MONTHLY REVENUE
# ══════════════════════════════════════════════════════════════
print("\n── STEP 2: MONTHLY REVENUE ───────────────────────────────────")
monthly = (
    df.groupby(df["invoicedate"].dt.to_period("M"))["total_price"]
    .sum()
    .reset_index()
)
monthly.columns = ["ds", "y"]
monthly["ds"] = monthly["ds"].dt.to_timestamp()
print(f"  Months      : {len(monthly)}")
print(f"  Date range  : {monthly['ds'].min().date()} → {monthly['ds'].max().date()}")
print(f"  Avg revenue : £{monthly['y'].mean():,.0f}/month")

# ══════════════════════════════════════════════════════════════
# STEP 3 — TRAIN PROPHET MODEL
# ══════════════════════════════════════════════════════════════
print("\n── STEP 3: TRAIN MODEL ───────────────────────────────────────")
model = Prophet(
    yearly_seasonality=True,
    weekly_seasonality=False,
    daily_seasonality=False,
    seasonality_mode="multiplicative",
    interval_width=0.95,
)
model.fit(monthly)
print("  ✅ Model trained")

# ══════════════════════════════════════════════════════════════
# STEP 4 — FORECAST NEXT 6 MONTHS
# ══════════════════════════════════════════════════════════════
print("\n── STEP 4: FORECAST ──────────────────────────────────────────")
future = model.make_future_dataframe(periods=6, freq="ME")
forecast = model.predict(future)

# Show forecast for the next 6 months only
future_only = forecast[forecast["ds"] > monthly["ds"].max()][
    ["ds", "yhat", "yhat_lower", "yhat_upper"]
].copy()
future_only.columns = ["month", "forecast", "lower_bound", "upper_bound"]
future_only["month"] = future_only["month"].dt.strftime("%Y-%m")
future_only["forecast"]    = future_only["forecast"].round(0).astype(int)
future_only["lower_bound"] = future_only["lower_bound"].round(0).astype(int)
future_only["upper_bound"] = future_only["upper_bound"].round(0).astype(int)

print("\n  6-Month Revenue Forecast:")
print(f"  {'Month':<12} {'Forecast':>12} {'Low':>12} {'High':>12}")
print(f"  {'-'*50}")
for _, row in future_only.iterrows():
    print(f"  {row['month']:<12} £{row['forecast']:>10,} £{row['lower_bound']:>10,} £{row['upper_bound']:>10,}")

# ══════════════════════════════════════════════════════════════
# STEP 5 — SAVE FORECAST
# ══════════════════════════════════════════════════════════════
print("\n── STEP 5: SAVE ──────────────────────────────────────────────")
out_path = Path("data/clean/forecast.csv")
forecast[["ds", "yhat", "yhat_lower", "yhat_upper"]].to_csv(out_path, index=False)
print(f"  ✅ Forecast saved → {out_path}")

# ══════════════════════════════════════════════════════════════
# STEP 6 — PLOT
# ══════════════════════════════════════════════════════════════
print("\n── STEP 6: PLOT ──────────────────────────────────────────────")
fig, ax = plt.subplots(figsize=(14, 6))

# Actual revenue
ax.plot(monthly["ds"], monthly["y"], color="#2C3E50", linewidth=2, label="Actual Revenue", zorder=3)

# Forecast line
ax.plot(forecast["ds"], forecast["yhat"], color="#E74C3C", linewidth=2,
        linestyle="--", label="Forecast", zorder=3)

# Confidence interval
ax.fill_between(forecast["ds"], forecast["yhat_lower"], forecast["yhat_upper"],
                alpha=0.2, color="#E74C3C", label="95% Confidence Interval")

# Vertical line separating actual vs forecast
split_date = monthly["ds"].max()
ax.axvline(x=split_date, color="grey", linestyle=":", linewidth=1.5, label="Forecast Start")

ax.set_title("Monthly Revenue — Actual vs Forecast (Next 6 Months)", fontsize=14, fontweight="bold")
ax.set_xlabel("Month")
ax.set_ylabel("Revenue (£)")
ax.legend()
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"£{x:,.0f}"))
plt.tight_layout()

plot_path = Path("data/clean/forecast_plot.png")
plt.savefig(plot_path, dpi=150, bbox_inches="tight")
print(f"  ✅ Plot saved → {plot_path}")
plt.show()

print("\n📊 Done! Forecast complete.")
