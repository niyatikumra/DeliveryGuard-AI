from pathlib import Path

import streamlit as st
import pandas as pd


BASE_DIR = Path(__file__).resolve().parents[2]

DOCS_DIR = BASE_DIR / "docs"


st.set_page_config(
    page_title="ML Performance",
    page_icon="📊",
    layout="wide"
)


st.title("📊 Machine Learning Performance")

st.caption(
    "DeliveryGuard AI - Model Evaluation"
)

st.info(
    "Evaluation performed on held-out "
    "synthetic delivery verification data. "
    "Results do not represent real-world "
    "fraud detection performance."
)


st.subheader("Final Model")

c1, c2, c3 = st.columns(3)

c1.metric("Model", "Random Forest")
c2.metric("Decision Threshold", "0.65")
c3.metric("Test Samples", "2,000")


st.divider()

st.subheader("Held-out Test Metrics")

metrics_path = DOCS_DIR / "final_test_metrics.csv"

if metrics_path.exists():

    metrics = pd.read_csv(metrics_path)

    st.dataframe(
        metrics,
        hide_index=True,
        use_container_width=True
    )

else:

    st.warning("Evaluation metrics file not found.")


def show_chart(filename, title):

    path = DOCS_DIR / filename

    st.subheader(title)

    if path.exists():

        st.image(
            str(path),
            use_container_width=True
        )

    else:

        st.warning(f"File not found: {filename}")


st.divider()

left, right = st.columns(2)

with left:

    show_chart(
        "final_confusion_matrix.png",
        "Confusion Matrix"
    )

with right:

    show_chart(
        "feature_importance.png",
        "Feature Importance"
    )


st.divider()

show_chart(
    "model_comparison.png",
    "Model Comparison"
)

show_chart(
    "threshold_optimization.png",
    "Threshold Optimization"
)

show_chart(
    "gps_stress_test.png",
    "GPS Robustness Testing"
)


st.divider()

st.subheader("Model Limitations")

st.markdown("""
- Fraud labels and verification signals are synthetic.
- Model scores are not calibrated probabilities.
- GPS uncertainty can increase false positives.
- High-risk predictions require additional verification.
- No automatic rider penalties or customer refunds.
- Real-world validation is required before deployment.
""")


st.caption(
    "DeliveryGuard AI | Independent AI Prototype"
)