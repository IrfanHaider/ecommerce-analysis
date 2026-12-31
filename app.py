"""
E-commerce Customer Analysis — Streamlit Dashboard
====================================================
Entry point for Streamlit Cloud deployment.
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from pathlib import Path

st.set_page_config(
    page_title="E-commerce Analysis",
    page_icon="🛒",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Load data (with demo fallback for cloud deployment) ─────────────────────
@st.cache_data
def load_data():
    orders_path = Path("data/clean/orders_clean.csv")
    rfm_path    = Path("data/clean/rfm_segments.csv")
    churn_path  = Path("data/clean/churn_predictions.csv")

    if orders_path.exists() and rfm_path.exists():
        orders = pd.read_csv(orders_path, parse_dates=["invoicedate"])
        rfm    = pd.read_csv(rfm_path)
        churn  = pd.read_csv(churn_path) if churn_path.exists() else None
        return orders, rfm, churn, False

    # ── Demo data for cloud deployment ──────────────────────────────────────
    np.random.seed(42)
    n = 5000
    countries = ["United Kingdom","Germany","France","Netherlands","Spain",
                 "Belgium","Sweden","Australia","Switzerland","Ireland"]
    segments  = ["Champions","Loyal Customers","New Customers","At Risk",
                 "Potential Loyalists","Promising","Lost","Needs Attention","Can't Lose Them"]
    products  = [
        "White Hanging Heart T-Light Holder","Regency Cakestand 3 Tier",
        "Jumbo Bag Red Retrospot","Party Bunting",
        "Assorted Colour Bird Ornament","Popcorn Holder",
        "Set Of 6 Soldiers Skittles","Cream Cupid Hearts Coat Hanger",
        "Pack Of 72 Retrospot Cake Cases","60 Teatime Fairy Cake Cases",
    ]

    dates  = pd.date_range("2010-01-01", "2011-12-31", periods=n)
    orders = pd.DataFrame({
        "invoice":     [f"INV{i:05d}" for i in range(n)],
        "invoicedate": dates,
        "customer_id": np.random.choice([f"C{i:04d}" for i in range(500)], n),
        "description": np.random.choice(products, n),
        "stockcode":   np.random.choice([f"S{i:04d}" for i in range(100)], n),
        "quantity":    np.random.randint(1, 20, n),
        "price":       np.round(np.random.uniform(0.5, 25.0, n), 2),
        "country":     np.random.choice(countries, n, p=[0.6,0.08,0.07,0.05,0.04,0.03,0.03,0.03,0.03,0.04]),
    })
    orders["total_price"] = (orders["quantity"] * orders["price"]).round(2)
    orders["year"]        = orders["invoicedate"].dt.year
    orders["month"]       = orders["invoicedate"].dt.month
    orders["day_of_week"] = orders["invoicedate"].dt.day_name()
    orders["hour"]        = np.random.choice(range(8, 20), n)

    snapshot = orders["invoicedate"].max() + pd.Timedelta(days=1)
    rfm = (
        orders.groupby("customer_id")
        .agg(last=("invoicedate","max"), frequency=("invoice","nunique"), monetary=("total_price","sum"))
        .reset_index()
    )
    rfm["recency"]  = (snapshot - rfm["last"]).dt.days
    rfm["monetary"] = rfm["monetary"].round(2)
    rfm.drop(columns="last", inplace=True)
    rfm["r_score"]   = pd.qcut(rfm["recency"],   q=5, labels=[5,4,3,2,1]).astype(int)
    rfm["f_score"]   = pd.qcut(rfm["frequency"].rank(method="first"), q=5, labels=[1,2,3,4,5]).astype(int)
    rfm["m_score"]   = pd.qcut(rfm["monetary"].rank(method="first"),  q=5, labels=[1,2,3,4,5]).astype(int)

    def seg(row):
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

    rfm["segment"] = rfm.apply(seg, axis=1)
    rfm["churn_probability"] = np.random.beta(2, 5, len(rfm)).round(3)
    rfm["churn_risk"] = pd.cut(
        rfm["churn_probability"],
        bins=[0, 0.3, 0.6, 1.0],
        labels=["Low Risk", "Medium Risk", "High Risk"]
    )
    return orders, rfm, None, True

orders, rfm, churn, is_demo = load_data()

# ── Sidebar ─────────────────────────────────────────────────────────────────
st.sidebar.title("🔎 Filters")
if is_demo:
    st.sidebar.info("⚠️ Showing demo data. Run the cleaning scripts locally to use real data.")

years = sorted(orders["year"].dropna().unique().astype(int).tolist())
selected_year = st.sidebar.selectbox("Year", ["All"] + years)

countries = sorted(orders["country"].dropna().unique().tolist())
selected_country = st.sidebar.multiselect("Country", countries, default=[])

segments = sorted(rfm["segment"].unique().tolist())
selected_segments = st.sidebar.multiselect("Customer Segment", segments, default=[])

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
if is_demo:
    st.warning("Demo mode — showing randomly generated sample data for illustration purposes.")
st.markdown("---")

# ── KPIs ─────────────────────────────────────────────────────────────────────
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
    fig = px.line(monthly, x="invoicedate", y="total_price", markers=True,
                  labels={"invoicedate": "", "total_price": "Revenue (£)"},
                  color_discrete_sequence=["#636EFA"])
    fig.update_layout(margin=dict(t=20, b=10))
    st.plotly_chart(fig, use_container_width=True)

with col2:
    st.subheader("🌍 Top 10 Countries by Revenue")
    top_c = (
        o.groupby("country")["total_price"]
        .sum().sort_values(ascending=False).head(10).reset_index()
    )
    fig = px.bar(top_c, x="total_price", y="country", orientation="h",
                 color="total_price", color_continuous_scale="Blues",
                 labels={"total_price": "Revenue (£)", "country": ""})
    fig.update_layout(margin=dict(t=20, b=10), yaxis=dict(autorange="reversed"),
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
    fig = px.bar(top_p, x="total_price", y="description", orientation="h",
                 color_discrete_sequence=["#61afef"],
                 labels={"total_price": "Revenue (£)", "description": ""})
    fig.update_layout(margin=dict(t=20, b=10), yaxis=dict(autorange="reversed"))
    st.plotly_chart(fig, use_container_width=True)

with col4:
    st.subheader("🕐 Orders by Hour of Day")
    hour_df = (
        o.groupby("hour")["invoice"]
        .nunique().reset_index().rename(columns={"invoice": "orders"})
    )
    fig = px.bar(hour_df, x="hour", y="orders",
                 color_discrete_sequence=["#c678dd"],
                 labels={"hour": "Hour", "orders": "Orders"})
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
    fig = px.pie(seg_counts, names="segment", values="customers", hole=0.4,
                 color_discrete_sequence=px.colors.qualitative.Pastel,
                 title="Customer Count by Segment")
    fig.update_layout(margin=dict(t=40, b=10))
    st.plotly_chart(fig, use_container_width=True)

with col6:
    seg_rev = (
        r.groupby("segment")["monetary"]
        .mean().sort_values(ascending=False).reset_index()
    )
    fig = px.bar(seg_rev, x="monetary", y="segment", orientation="h",
                 color="monetary", color_continuous_scale="Greens",
                 labels={"monetary": "Avg Revenue (£)", "segment": ""},
                 title="Avg Revenue per Customer by Segment")
    fig.update_layout(margin=dict(t=40, b=10), yaxis=dict(autorange="reversed"),
                      coloraxis_showscale=False)
    st.plotly_chart(fig, use_container_width=True)

# ══════════════════════════════════════════════════════════════════════════
# ROW 4 — RFM Distributions
# ══════════════════════════════════════════════════════════════════════════
col7, col8, col9 = st.columns(3)

with col7:
    fig = px.histogram(r, x="recency", nbins=40, color_discrete_sequence=["#e06c75"],
                       title="Recency (days)", labels={"recency": "Days"})
    fig.update_layout(margin=dict(t=40, b=10))
    st.plotly_chart(fig, use_container_width=True)

with col8:
    fig = px.histogram(r, x="frequency", nbins=40, color_discrete_sequence=["#61afef"],
                       title="Frequency (orders)", labels={"frequency": "Orders"})
    fig.update_layout(margin=dict(t=40, b=10))
    st.plotly_chart(fig, use_container_width=True)

with col9:
    r_clip = r[r["monetary"] < r["monetary"].quantile(0.95)]
    fig = px.histogram(r_clip, x="monetary", nbins=40, color_discrete_sequence=["#98c379"],
                       title="Monetary Spend (£)", labels={"monetary": "Spend (£)"})
    fig.update_layout(margin=dict(t=40, b=10))
    st.plotly_chart(fig, use_container_width=True)

# ══════════════════════════════════════════════════════════════════════════
# ROW 5 — Segment Summary Table
# ══════════════════════════════════════════════════════════════════════════
st.subheader("📋 Segment Summary Table")
seg_table = (
    r.groupby("segment")
    .agg(Customers=("customer_id","count"), Avg_Recency=("recency","mean"),
         Avg_Orders=("frequency","mean"), Avg_Revenue=("monetary","mean"),
         Total_Revenue=("monetary","sum"))
    .round(1).sort_values("Customers", ascending=False).reset_index()
)
seg_table.columns = ["Segment","Customers","Avg Recency (days)",
                     "Avg Orders","Avg Revenue (£)","Total Revenue (£)"]
st.dataframe(seg_table, use_container_width=True, hide_index=True)

# ══════════════════════════════════════════════════════════════════════════
# ROW 6 — CHURN PREDICTION (ML Model)
# ══════════════════════════════════════════════════════════════════════════
st.markdown("---")
st.subheader("🤖 Churn Prediction (Machine Learning)")
st.caption("Random Forest model trained on RFM features · Churn = customer hasn't purchased recently (r_score ≤ 2)")

churn_data = churn if churn is not None else rfm

if "churn_risk" in churn_data.columns:
    col_a, col_b, col_c = st.columns(3)
    high  = (churn_data["churn_risk"] == "High Risk").sum()
    med   = (churn_data["churn_risk"] == "Medium Risk").sum()
    low   = (churn_data["churn_risk"] == "Low Risk").sum()
    col_a.metric("🔴 High Risk",   f"{high:,}",  f"{high/len(churn_data)*100:.1f}%")
    col_b.metric("🟡 Medium Risk", f"{med:,}",   f"{med/len(churn_data)*100:.1f}%")
    col_c.metric("🟢 Low Risk",    f"{low:,}",   f"{low/len(churn_data)*100:.1f}%")

    col_d, col_e = st.columns(2)

    with col_d:
        risk_counts = churn_data["churn_risk"].value_counts().reset_index()
        risk_counts.columns = ["risk", "customers"]
        fig = px.pie(risk_counts, names="risk", values="customers", hole=0.4,
                     color="risk",
                     color_discrete_map={
                         "High Risk":   "#e06c75",
                         "Medium Risk": "#e5c07b",
                         "Low Risk":    "#98c379",
                     },
                     title="Customer Churn Risk Distribution")
        fig.update_layout(margin=dict(t=40, b=10))
        st.plotly_chart(fig, use_container_width=True)

    with col_e:
        if "churn_probability" in churn_data.columns:
            fig = px.histogram(churn_data, x="churn_probability", nbins=40,
                               color_discrete_sequence=["#636EFA"],
                               title="Churn Probability Distribution",
                               labels={"churn_probability": "Churn Probability"})
            fig.add_vline(x=0.5, line_dash="dash", line_color="red",
                          annotation_text="Threshold (0.5)")
            fig.update_layout(margin=dict(t=40, b=10))
            st.plotly_chart(fig, use_container_width=True)

    # Churn risk by segment
    st.subheader("🔴 Churn Risk by Customer Segment")
    if "segment" in churn_data.columns:
        seg_churn = (
            churn_data.groupby("segment")["churn_probability"]
            .mean().mul(100).round(1).sort_values(ascending=False).reset_index()
            .rename(columns={"churn_probability": "avg_churn_prob_pct"})
        )
        fig = px.bar(seg_churn, x="avg_churn_prob_pct", y="segment", orientation="h",
                     color="avg_churn_prob_pct", color_continuous_scale="Reds",
                     labels={"avg_churn_prob_pct": "Avg Churn Probability (%)", "segment": ""},
                     title="Average Churn Probability by Segment")
        fig.update_layout(margin=dict(t=40, b=10), yaxis=dict(autorange="reversed"),
                          coloraxis_showscale=False)
        st.plotly_chart(fig, use_container_width=True)

    # High risk customer table
    st.subheader("⚠️ High Risk Customers — Top 20")
    high_risk = (
        churn_data[churn_data["churn_risk"] == "High Risk"]
        .sort_values("churn_probability", ascending=False)
        .head(20)[["customer_id","recency","frequency","monetary",
                   "segment","churn_probability","churn_risk"]]
        .rename(columns={
            "customer_id":        "Customer ID",
            "recency":            "Recency (days)",
            "frequency":          "Orders",
            "monetary":           "Total Spend (£)",
            "segment":            "Segment",
            "churn_probability":  "Churn Probability",
            "churn_risk":         "Risk Level",
        })
    )
    st.dataframe(high_risk, use_container_width=True, hide_index=True)
else:
    st.info("Run `python scripts/03_churn_model.py` locally to generate churn predictions.")

st.markdown("---")

# ══════════════════════════════════════════════════════════════════════════
# ROW 7 — REVENUE FORECAST
# ══════════════════════════════════════════════════════════════════════════
st.subheader("📅 Revenue Forecast (Next 6 Months)")
st.caption("Prophet time series model trained on monthly revenue data · 95% confidence interval shown")

forecast_path = Path("data/clean/forecast.csv")
if forecast_path.exists():
    forecast_df = pd.read_csv(forecast_path, parse_dates=["ds"])
    monthly_actual = (
        orders.groupby(orders["invoicedate"].dt.to_period("M"))["total_price"]
        .sum().reset_index()
    )
    monthly_actual["invoicedate"] = monthly_actual["invoicedate"].dt.to_timestamp()
    monthly_actual.columns = ["ds", "actual"]

    split_date = monthly_actual["ds"].max()
    future_fc  = forecast_df[forecast_df["ds"] > split_date].copy()

    col_f1, col_f2 = st.columns([2, 1])

    with col_f1:
        fig = px.line(monthly_actual, x="ds", y="actual",
                      labels={"ds": "Month", "actual": "Revenue (£)"},
                      title="Actual vs Forecast Revenue")
        fig.data[0].name = "Actual"
        fig.data[0].line.color = "#2C3E50"

        fig.add_scatter(x=forecast_df["ds"], y=forecast_df["yhat"],
                        mode="lines", name="Forecast",
                        line=dict(color="#E74C3C", dash="dash"))
        fig.add_scatter(x=forecast_df["ds"], y=forecast_df["yhat_upper"],
                        mode="lines", name="Upper Bound",
                        line=dict(width=0), showlegend=False)
        fig.add_scatter(x=forecast_df["ds"], y=forecast_df["yhat_lower"],
                        mode="lines", name="95% CI",
                        fill="tonexty", fillcolor="rgba(231,76,60,0.15)",
                        line=dict(width=0))
        fig.add_vline(x=split_date, line_dash="dot", line_color="grey",
                      annotation_text="Forecast Start")
        fig.update_layout(margin=dict(t=40, b=10))
        st.plotly_chart(fig, use_container_width=True)

    with col_f2:
        st.markdown("**6-Month Forecast**")
        tbl = future_fc[["ds", "yhat", "yhat_lower", "yhat_upper"]].copy()
        tbl.columns = ["Month", "Forecast (£)", "Low (£)", "High (£)"]
        tbl["Month"]       = tbl["Month"].dt.strftime("%b %Y")
        tbl["Forecast (£)"] = tbl["Forecast (£)"].round(0).astype(int).apply(lambda x: f"£{x:,}")
        tbl["Low (£)"]     = tbl["Low (£)"].round(0).astype(int).apply(lambda x: f"£{x:,}")
        tbl["High (£)"]    = tbl["High (£)"].round(0).astype(int).apply(lambda x: f"£{x:,}")
        st.dataframe(tbl, use_container_width=True, hide_index=True)
else:
    st.info("Run `python scripts/04_forecast.py` locally to generate the revenue forecast.")

st.markdown("---")
st.caption("Built with Streamlit · Dataset: Online Retail II (UCI) · RFM Segmentation · ML Churn Prediction · Prophet Forecasting")
