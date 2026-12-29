"""
E-commerce Customer Analysis — Streamlit Dashboard
====================================================
Run: streamlit run dashboard/app.py

Reads from:
  data/clean/orders_clean.csv
  data/clean/rfm_segments.csv
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px

st.set_page_config(
    page_title="E-commerce Analysis",
    page_icon="🛒",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Load data ───────────────────────────────────────────────────────────────
@st.cache_data
def load_data():
    orders = pd.read_csv("data/clean/orders_clean.csv", parse_dates=["invoicedate"])
    rfm    = pd.read_csv("data/clean/rfm_segments.csv")
    return orders, rfm

orders, rfm = load_data()

# ── Sidebar filters ─────────────────────────────────────────────────────────
st.sidebar.title("🔎 Filters")

years = sorted(orders["year"].dropna().unique().astype(int).tolist())
selected_year = st.sidebar.selectbox("Year", ["All"] + years)

countries = sorted(orders["country"].dropna().unique().tolist())
selected_country = st.sidebar.multiselect("Country", countries, default=[])

segments = sorted(rfm["segment"].unique().tolist())
selected_segments = st.sidebar.multiselect("Customer Segment", segments, default=[])

# Apply filters
o = orders.copy()
if selected_year != "All":
    o = o[o["year"] == int(selected_year)]
if selected_country:
    o = o[o["country"].isin(selected_country)]

r = rfm.copy()
if selected_segments:
    r = r[r["segment"].isin(selected_segments)]


# ══════════════════════════════════════════════════════════════════════════
# HEADER
# ══════════════════════════════════════════════════════════════════════════
st.title("🛒 E-commerce Customer Analysis")
st.caption("Dataset: Online Retail II (UCI)  |  EDA + RFM Segmentation")
st.markdown("---")

# ── KPIs ────────────────────────────────────────────────────────────────────
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Total Revenue",    f"£{o['total_price'].sum():,.0f}")
c2.metric("Total Orders",     f"{o['invoice'].nunique():,}")
c3.metric("Unique Customers", f"{o['customer_id'].nunique():,}")
c4.metric("Unique Products",  f"{o['stockcode'].nunique():,}")
c5.metric("Avg Order Value",  f"£{o.groupby('invoice')['total_price'].sum().mean():,.2f}")

st.markdown("---")


# ══════════════════════════════════════════════════════════════════════════
# ROW 1 — Monthly Revenue  |  Revenue by Country
# ══════════════════════════════════════════════════════════════════════════
col1, col2 = st.columns(2)

with col1:
    st.subheader("📈 Monthly Revenue Trend")
    monthly = (
        o.groupby(o["invoicedate"].dt.to_period("M"))["total_price"]
        .sum().reset_index()
    )
    monthly["invoicedate"] = monthly["invoicedate"].astype(str)
    fig = px.line(
        monthly, x="invoicedate", y="total_price", markers=True,
        labels={"invoicedate": "", "total_price": "Revenue (£)"},
        color_discrete_sequence=["#636EFA"],
    )
    fig.update_layout(margin=dict(t=20, b=10))
    st.plotly_chart(fig, use_container_width=True)

with col2:
    st.subheader("🌍 Top 10 Countries by Revenue")
    top_c = (
        o.groupby("country")["total_price"]
        .sum().sort_values(ascending=False).head(10).reset_index()
    )
    fig = px.bar(
        top_c, x="total_price", y="country", orientation="h",
        color="total_price", color_continuous_scale="Blues",
        labels={"total_price": "Revenue (£)", "country": ""},
    )
    fig.update_layout(margin=dict(t=20, b=10),
                      yaxis=dict(autorange="reversed"),
                      coloraxis_showscale=False)
    st.plotly_chart(fig, use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════
# ROW 2 — Top Products  |  Orders by Hour
# ══════════════════════════════════════════════════════════════════════════
col3, col4 = st.columns(2)

with col3:
    st.subheader("🏆 Top 10 Products by Revenue")
    top_p = (
        o.groupby("description")["total_price"]
        .sum().sort_values(ascending=False).head(10).reset_index()
    )
    fig = px.bar(
        top_p, x="total_price", y="description", orientation="h",
        color_discrete_sequence=["#61afef"],
        labels={"total_price": "Revenue (£)", "description": ""},
    )
    fig.update_layout(margin=dict(t=20, b=10), yaxis=dict(autorange="reversed"))
    st.plotly_chart(fig, use_container_width=True)

with col4:
    st.subheader("🕐 Orders by Hour of Day")
    hour_df = (
        o.groupby("hour")["invoice"]
        .nunique().reset_index().rename(columns={"invoice": "orders"})
    )
    fig = px.bar(
        hour_df, x="hour", y="orders",
        color_discrete_sequence=["#c678dd"],
        labels={"hour": "Hour", "orders": "Orders"},
    )
    fig.update_layout(margin=dict(t=20, b=10))
    st.plotly_chart(fig, use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════
# ROW 3 — RFM Segments
# ══════════════════════════════════════════════════════════════════════════
st.markdown("---")
st.subheader("👥 Customer Segmentation (RFM)")

col5, col6 = st.columns(2)

with col5:
    seg_counts = r["segment"].value_counts().reset_index()
    seg_counts.columns = ["segment", "customers"]
    fig = px.pie(
        seg_counts, names="segment", values="customers",
        hole=0.4,
        color_discrete_sequence=px.colors.qualitative.Pastel,
        title="Customer Count by Segment",
    )
    fig.update_layout(margin=dict(t=40, b=10))
    st.plotly_chart(fig, use_container_width=True)

with col6:
    seg_rev = (
        r.groupby("segment")["monetary"]
        .mean().sort_values(ascending=False).reset_index()
    )
    fig = px.bar(
        seg_rev, x="monetary", y="segment", orientation="h",
        color="monetary", color_continuous_scale="Greens",
        labels={"monetary": "Avg Revenue (£)", "segment": ""},
        title="Avg Revenue per Customer by Segment",
    )
    fig.update_layout(margin=dict(t=40, b=10),
                      yaxis=dict(autorange="reversed"),
                      coloraxis_showscale=False)
    st.plotly_chart(fig, use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════
# ROW 4 — RFM Distributions
# ══════════════════════════════════════════════════════════════════════════
col7, col8, col9 = st.columns(3)

with col7:
    fig = px.histogram(r, x="recency", nbins=40,
                       color_discrete_sequence=["#e06c75"],
                       title="Recency (days since last purchase)",
                       labels={"recency": "Days"})
    fig.update_layout(margin=dict(t=40, b=10))
    st.plotly_chart(fig, use_container_width=True)

with col8:
    fig = px.histogram(r, x="frequency", nbins=40,
                       color_discrete_sequence=["#61afef"],
                       title="Frequency (number of orders)",
                       labels={"frequency": "Orders"})
    fig.update_layout(margin=dict(t=40, b=10))
    st.plotly_chart(fig, use_container_width=True)

with col9:
    r_clip = r[r["monetary"] < r["monetary"].quantile(0.95)]
    fig = px.histogram(r_clip, x="monetary", nbins=40,
                       color_discrete_sequence=["#98c379"],
                       title="Monetary — Total Spend (£)",
                       labels={"monetary": "Spend (£)"})
    fig.update_layout(margin=dict(t=40, b=10))
    st.plotly_chart(fig, use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════
# ROW 5 — Segment Summary Table
# ══════════════════════════════════════════════════════════════════════════
st.subheader("📋 Segment Summary Table")
seg_table = (
    r.groupby("segment")
    .agg(
        Customers     =("customer_id", "count"),
        Avg_Recency   =("recency",     "mean"),
        Avg_Orders    =("frequency",   "mean"),
        Avg_Revenue   =("monetary",    "mean"),
        Total_Revenue =("monetary",    "sum"),
    )
    .round(1)
    .sort_values("Customers", ascending=False)
    .reset_index()
)
seg_table.columns = ["Segment", "Customers", "Avg Recency (days)",
                     "Avg Orders", "Avg Revenue (£)", "Total Revenue (£)"]
st.dataframe(seg_table, use_container_width=True, hide_index=True)

st.markdown("---")
st.caption("Built with Streamlit · Dataset: Online Retail II (UCI) · RFM Segmentation")
