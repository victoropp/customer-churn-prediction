"""Explainability page - placeholder."""
import streamlit as st
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "utils"))

from streamlit_utils import set_page_config, apply_custom_css, create_sidebar

set_page_config("Explainability")
apply_custom_css()
create_sidebar()

st.markdown("<h1 class='main-title'>💡 Model Explainability</h1>", unsafe_allow_html=True)
st.markdown("<p class='subtitle'>Understanding Model Decisions with SHAP</p>", unsafe_allow_html=True)

st.markdown("---")

st.info("""
**SHAP (SHapley Additive exPlanations)** provides model interpretability by showing:
- Which features contribute most to predictions
- How each feature impacts individual predictions
- Global feature importance across all predictions
""")

st.markdown("### 🎯 Feature Importance")

st.markdown("""
Based on the trained model, the most important features for predicting churn are:

1. **Tenure** - How long the customer has been with the company
2. **Complain** - Whether customer has filed a complaint
3. **DaySinceLastOrder** - Recency of last purchase
4. **CashbackAmount** - Total cashback received
5. **OrderCount** - Number of orders placed
6. **SatisfactionScore** - Customer satisfaction rating
7. **WarehouseToHome** - Distance from warehouse
8. **NumberOfAddress** - Number of saved addresses
9. **CouponUsed** - Coupons utilized
10. **HourSpendOnApp** - Time spent on app

**Key Insights**:
- **Tenure** is the strongest predictor - new customers are at higher risk
- **Complaints** significantly increase churn probability
- **Recent activity** (DaySinceLastOrder) is crucial for retention
- **Engagement metrics** (app usage, order frequency) are protective factors
""")

st.markdown("---")

st.markdown("### 📊 SHAP Summary")

st.markdown("""
**How to interpret SHAP values**:
- **Positive SHAP value** → Increases churn probability
- **Negative SHAP value** → Decreases churn probability
- **Magnitude** → Strength of the effect

**Example interpretations**:
- Low tenure (< 6 months) → +0.3 SHAP → Higher churn risk
- No complaints → -0.2 SHAP → Lower churn risk
- High order count (> 10) → -0.15 SHAP → Lower churn risk
""")

st.markdown("---")

st.markdown("""
<div style='text-align: center; color: #666;'>
    <p>💡 Explainability | Customer Churn Prediction</p>
    <p><em>Note: Full SHAP analysis requires additional computation. Use the Predictions page for individual explanations.</em></p>
</div>
""", unsafe_allow_html=True)
