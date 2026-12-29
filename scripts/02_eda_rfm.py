"""
E-commerce Customer Analysis — Step 2: EDA + RFM
=================================================
Input  : data/clean/orders_clean.csv
Output : data/clean/rfm_segments.csv
         data/clean/plots/

Requirements:
    pip install pandas numpy matplotlib seaborn
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

CLEAN = Path("data/clean/orders_clean.csv")
RFM   = Path("data/clean/rfm_segments.csv")
PLOTS = Path("data/clean/plots")
PLOTS.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid", palette="muted")

df = pd.read_csv(CLEAN, parse_dates=["invoicedate"])
print(f"Loaded : {len(df):,} rows")


# ══════════════════════════════════════════════════════════════════════════
# EDA 1 — MONTHLY REVENUE TREND
# ══════════════════════════════════════════════════════════════════════════
print("\n── EDA 1: Monthly Revenue ────────────────────────────────────")
monthly = (
    df.groupby(df["invoicedate"].dt.to_period("M"))["total_price"]
    .sum().reset_index()
)
monthly["invoicedate"] = monthly["invoicedate"].astype(str)

fig, ax = plt.subplots(figsize=(12, 4))
ax.plot(monthly["invoicedate"], monthly["total_price"],
        marker="o", linewidth=2, color="#636EFA")
ax.fill_between(range(len(monthly)), monthly["total_price"],
                alpha=0.15, color="#636EFA")
ax.set_xticklabels(monthly["invoicedate"], rotation=45, ha="right")
ax.set_title("Monthly Revenue Trend")
ax.set_ylabel("Revenue (£)")
plt.tight_layout()
fig.savefig(PLOTS / "monthly_revenue.png", dpi=120)
plt.close()
peak = monthly.loc[monthly["total_price"].idxmax()]
print(f"  Peak : {peak['invoicedate']}  £{peak['total_price']:,.0f}")


# ══════════════════════════════════════════════════════════════════════════
# EDA 2 — TOP 10 PRODUCTS BY REVENUE
# ══════════════════════════════════════════════════════════════════════════
print("\n── EDA 2: Top Products ───────────────────────────────────────")
top_p = (
    df.groupby("description")["total_price"]
    .sum().sort_values(ascending=False).head(10).reset_index()
)
fig, ax = plt.subplots(figsize=(9, 5))
sns.barplot(data=top_p, x="total_price", y="description", ax=ax, color="#61afef")
ax.set_title("Top 10 Products by Revenue")
ax.set_xlabel("Revenue (£)")
ax.set_ylabel("")
plt.tight_layout()
fig.savefig(PLOTS / "top_products.png", dpi=120)
plt.close()
print(top_p.head(5).to_string(index=False))


# ══════════════════════════════════════════════════════════════════════════
# EDA 3 — REVENUE BY COUNTRY
# ══════════════════════════════════════════════════════════════════════════
print("\n── EDA 3: Revenue by Country ─────────────────────────────────")
top_c = (
    df.groupby("country")["total_price"]
    .sum().sort_values(ascending=False).head(10).reset_index()
)
fig, ax = plt.subplots(figsize=(9, 5))
sns.barplot(data=top_c, x="total_price", y="country", ax=ax, color="#98c379")
ax.set_title("Top 10 Countries by Revenue")
ax.set_xlabel("Revenue (£)")
ax.set_ylabel("")
plt.tight_layout()
fig.savefig(PLOTS / "revenue_by_country.png", dpi=120)
plt.close()


# ══════════════════════════════════════════════════════════════════════════
# EDA 4 — ORDERS BY DAY & HOUR
# ══════════════════════════════════════════════════════════════════════════
print("\n── EDA 4: Orders by Day & Hour ───────────────────────────────")
day_order = ["Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday"]
dow  = df.groupby("day_of_week")["invoice"].nunique().reindex(day_order)
hour = df.groupby("hour")["invoice"].nunique()

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
dow.plot(kind="bar", ax=ax1, color="#e06c75")
ax1.set_title("Orders by Day of Week")
ax1.set_xlabel("")
ax1.tick_params(axis="x", rotation=30)
hour.plot(kind="bar", ax=ax2, color="#c678dd")
ax2.set_title("Orders by Hour")
ax2.set_xlabel("Hour")
plt.tight_layout()
fig.savefig(PLOTS / "orders_by_time.png", dpi=120)
plt.close()


# ══════════════════════════════════════════════════════════════════════════
# EDA 5 — ORDER VALUE DISTRIBUTION
# ══════════════════════════════════════════════════════════════════════════
print("\n── EDA 5: Order Value ────────────────────────────────────────")
order_val = df.groupby("invoice")["total_price"].sum()
print(f"  Avg    : £{order_val.mean():.2f}")
print(f"  Median : £{order_val.median():.2f}")
print(f"  Max    : £{order_val.max():,.2f}")

fig, ax = plt.subplots(figsize=(9, 4))
order_val[order_val < order_val.quantile(0.95)].hist(bins=60, ax=ax, color="#56b6c2")
ax.set_title("Order Value Distribution (below 95th pct)")
ax.set_xlabel("Order Value (£)")
ax.set_ylabel("Count")
plt.tight_layout()
fig.savefig(PLOTS / "order_value_dist.png", dpi=120)
plt.close()


# ══════════════════════════════════════════════════════════════════════════
# RFM ANALYSIS
# ══════════════════════════════════════════════════════════════════════════
print("\n── RFM ANALYSIS ──────────────────────────────────────────────")
snapshot = df["invoicedate"].max() + pd.Timedelta(days=1)
print(f"Snapshot date : {snapshot.date()}")

rfm = (
    df.groupby("customer_id")
    .agg(
        last_purchase=("invoicedate", "max"),
        frequency    =("invoice",     "nunique"),
        monetary     =("total_price", "sum"),
    )
    .reset_index()
)
rfm["recency"]  = (snapshot - rfm["last_purchase"]).dt.days
rfm["monetary"] = rfm["monetary"].round(2)
rfm.drop(columns="last_purchase", inplace=True)

print(f"Customers : {len(rfm):,}")
print(rfm[["recency","frequency","monetary"]].describe().round(1))

# ── Scores 1–5 ─────────────────────────────────────────────────────────
rfm["r_score"] = pd.qcut(rfm["recency"],
                          q=5, labels=[5,4,3,2,1]).astype(int)
rfm["f_score"] = pd.qcut(rfm["frequency"].rank(method="first"),
                          q=5, labels=[1,2,3,4,5]).astype(int)
rfm["m_score"] = pd.qcut(rfm["monetary"].rank(method="first"),
                          q=5, labels=[1,2,3,4,5]).astype(int)
rfm["rfm_total"] = rfm["r_score"] + rfm["f_score"] + rfm["m_score"]

# ── Segments ────────────────────────────────────────────────────────────
def segment(row):
    r, f, m = row["r_score"], row["f_score"], row["m_score"]
    if r >= 4 and f >= 4 and m >= 4:   return "Champions"
    elif r >= 3 and f >= 3:             return "Loyal Customers"
    elif r >= 4 and f <= 2:             return "New Customers"
    elif r >= 3 and f >= 2 and m >= 3:  return "Potential Loyalists"
    elif r == 3 and f <= 2:             return "Promising"
    elif r <= 2 and f >= 3 and m >= 3:  return "At Risk"
    elif r <= 2 and f >= 4:             return "Can't Lose Them"
    elif r <= 2 and f <= 2 and m <= 2:  return "Lost"
    else:                               return "Needs Attention"

rfm["segment"] = rfm.apply(segment, axis=1)

print("\nSegment summary:")
print(
    rfm.groupby("segment")
    .agg(customers=("customer_id","count"),
         avg_recency=("recency","mean"),
         avg_frequency=("frequency","mean"),
         avg_monetary=("monetary","mean"))
    .round(1)
    .sort_values("customers", ascending=False)
    .to_string()
)

# ── Segment plots ────────────────────────────────────────────────────────
colors = ["#61afef","#98c379","#e06c75","#c678dd",
          "#56b6c2","#e5c07b","#be5046","#abb2bf","#5c6370"]
seg_counts = rfm["segment"].value_counts()

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
seg_counts.plot(kind="barh", ax=ax1, color=colors[:len(seg_counts)])
ax1.set_title("Customers by Segment")
ax1.set_xlabel("Customers")
rfm.groupby("segment")["monetary"].mean().sort_values().plot(
    kind="barh", ax=ax2, color=colors[:len(seg_counts)]
)
ax2.set_title("Avg Revenue by Segment (£)")
ax2.set_xlabel("Avg Revenue (£)")
plt.tight_layout()
fig.savefig(PLOTS / "rfm_segments.png", dpi=120)
plt.close()

# ── RFM distributions ────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(14, 4))
for ax, col, color, title in zip(
    axes,
    ["recency","frequency","monetary"],
    ["#e06c75","#61afef","#98c379"],
    ["Recency (days)","Frequency (orders)","Monetary (£)"],
):
    data = rfm[col]
    if col == "monetary":
        data = data[data < data.quantile(0.95)]
    ax.hist(data, bins=40, color=color, edgecolor="white", linewidth=0.3)
    ax.set_title(title)
    ax.set_ylabel("Customers")
plt.suptitle("RFM Distributions", y=1.02, fontsize=13)
plt.tight_layout()
fig.savefig(PLOTS / "rfm_distributions.png", dpi=120)
plt.close()

rfm.to_csv(RFM, index=False)
print(f"\n✅  RFM saved  → {RFM}")
print(f"✅  Plots saved → {PLOTS}/")
