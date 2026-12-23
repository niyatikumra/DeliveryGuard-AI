import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

sys.path.insert(0, str(BASE_DIR))

import streamlit as st
import plotly.express as px
import pandas as pd

from dashboard.data_loader import load_deliveries


st.set_page_config(
    page_title="DeliveryGuard AI",
    page_icon="🛡️",
    layout="wide"
)


st.title("🛡️ DeliveryGuard AI")

st.caption(
    "AI-Powered Delivery Risk Assessment "
    "and Verification Dashboard"
)

st.divider()


with st.sidebar:

    st.header("Control Panel")

    st.success("Simulation Mode")

    st.write("Data source: PostgreSQL")

    st.button(
        "🔄 Refresh Dashboard",
        use_container_width=True
    )

    st.divider()

    st.subheader("About")

    st.write(
        "DeliveryGuard AI identifies potentially "
        "suspicious delivery events and requests "
        "customer confirmation."
    )

    st.caption(
        "Independent prototype. "
        "No real orders or payments."
    )


try:

    df = load_deliveries()

except Exception:

    st.error(
        "Database connection failed. "
        "Please check PostgreSQL and configuration."
    )

    st.stop()


if df.empty:

    st.warning("No delivery records available.")

    st.stop()


total_orders = len(df)

high_risk = int(
    (df["risk_level"] == "High").sum()
)

verified = int(
    (df["status"] == "VERIFIED").sum()
)

disputed = int(
    (df["status"] == "DISPUTED").sum()
)

pending = int(
    df["status"].isin([
        "PENDING",
        "PROCESSING",
        "AWAITING_CONFIRMATION"
    ]).sum()
)


st.subheader("Delivery Overview")

c1, c2, c3, c4, c5 = st.columns(5)

c1.metric("Total Orders", total_orders)

c2.metric("High Risk", high_risk)

c3.metric("Verified", verified)

c4.metric("Disputed", disputed)

c5.metric("Pending", pending)


st.divider()

st.subheader("Risk Analytics")

left, right = st.columns(2)


with left:

    risk_counts = (
        df["risk_level"]
        .value_counts()
        .reset_index()
    )

    risk_counts.columns = [
        "Risk Level", "Orders"
    ]

    fig = px.pie(
        risk_counts,
        names="Risk Level",
        values="Orders",
        hole=0.55,
        title="Risk Level Distribution",
        color="Risk Level",
        color_discrete_map={
            "Low": "#22c55e",
            "Medium": "#f59e0b",
            "High": "#ef4444",
            "Uncertain": "#8b5cf6"
        }
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )


with right:

    status_counts = (
        df["status"]
        .value_counts()
        .reset_index()
    )

    status_counts.columns = [
        "Status", "Orders"
    ]

    fig = px.bar(
        status_counts,
        x="Status",
        y="Orders",
        color="Status",
        title="Verification Outcomes",
        color_discrete_map={
            "VERIFIED": "#22c55e",
            "DISPUTED": "#ef4444",
            "PENDING": "#f59e0b",
            "NOT_VERIFIED": "#64748b"
        }
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )


st.divider()

st.subheader("Delivery Evidence Analysis")

fig = px.scatter(
    df,
    x="gps_mismatch_m",
    y="dwell_time_sec",
    color="risk_level",
    hover_data=[
        "order_id",
        "risk_score",
        "status"
    ],
    title="GPS Mismatch vs Dwell Time",
    labels={
        "gps_mismatch_m": "GPS Mismatch (meters)",
        "dwell_time_sec": "Dwell Time (seconds)",
        "risk_level": "Risk Level"
    },
    color_discrete_map={
        "Low": "#22c55e",
        "Medium": "#f59e0b",
        "High": "#ef4444",
        "Uncertain": "#8b5cf6"
    }
)

st.plotly_chart(
    fig,
    use_container_width=True
)


st.divider()

st.subheader("Delivery Records")

f1, f2 = st.columns(2)

with f1:

    selected_risks = st.multiselect(
        "Filter by Risk Level",
        options=sorted(
            df["risk_level"].dropna().unique()
        )
    )

with f2:

    selected_statuses = st.multiselect(
        "Filter by Verification Status",
        options=sorted(
            df["status"].dropna().unique()
        )
    )


filtered_df = df.copy()


if selected_risks:

    filtered_df = filtered_df[
        filtered_df["risk_level"].isin(
            selected_risks
        )
    ]


if selected_statuses:

    filtered_df = filtered_df[
        filtered_df["status"].isin(
            selected_statuses
        )
    ]


display_columns = [
    "order_id",
    "risk_score",
    "risk_level",
    "customer_response",
    "status",
    "final_action",
    "created_at"
]


st.dataframe(
    filtered_df[display_columns].sort_values(
        "created_at",
        ascending=False
    ),
    use_container_width=True,
    hide_index=True
)


st.download_button(
    label="📥 Download Delivery Report",
    data=filtered_df[display_columns]
        .to_csv(index=False)
        .encode("utf-8"),
    file_name="deliveryguard_report.csv",
    mime="text/csv"
)


st.divider()

st.caption(
    "DeliveryGuard AI | Independent AI Simulation | "
    "Random Forest + FastAPI + LangGraph + PostgreSQL"
)