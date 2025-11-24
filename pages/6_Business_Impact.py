"""Business Impact page."""
import streamlit as st
import sys
from pathlib import Path
import json

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).parent.parent / "utils"))

from streamlit_utils import set_page_config, apply_custom_css, create_sidebar
import config

set_page_config("Business Impact")
apply_custom_css()
create_sidebar()

st.markdown("<h1 class='main-title'>💼 Business Impact</h1>", unsafe_allow_html=True)
st.markdown("<p class='subtitle'>ROI Calculator & Retention Strategies</p>", unsafe_allow_html=True)

st.markdown("---")

# ROI Calculator
st.markdown("### 💰 ROI Calculator")

col1, col2 = st.columns(2)

with col1:
    total_customers = st.number_input("Total Customers", min_value=100, max_value=1000000, value=5000, step=100)
    avg_clv = st.number_input("Average Customer Lifetime Value ($)", min_value=100, max_value=10000, value=1000, step=100)
    churn_rate = st.slider("Current Churn Rate (%)", min_value=5, max_value=50, value=17, step=1) / 100

with col2:
    retention_cost = st.number_input("Retention Campaign Cost per Customer ($)", min_value=10, max_value=500, value=100, step=10)
    retention_success_rate = st.slider("Retention Success Rate (%)", min_value=10, max_value=90, value=50, step=5) / 100
    model_recall = st.slider("Model Recall (%)", min_value=50, max_value=100, value=99, step=1) / 100

# Calculate impact
churners = int(total_customers * churn_rate)
churners_caught = int(churners * model_recall)
customers_saved = int(churners_caught * retention_success_rate)
revenue_saved = customers_saved * avg_clv
campaign_cost = churners_caught * retention_cost
net_benefit = revenue_saved - campaign_cost
roi = (net_benefit / campaign_cost * 100) if campaign_cost > 0 else 0

st.markdown("---")

st.markdown("### 📊 Impact Analysis")

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric("Churners Caught", f"{churners_caught:,}", help="Customers identified as at-risk")

with col2:
    st.metric("Customers Saved", f"{customers_saved:,}", help="Estimated retained customers")

with col3:
    st.metric("Revenue Saved", f"${revenue_saved:,}", help="Revenue from prevented churn")

with col4:
    st.metric("Net Benefit", f"${net_benefit:,}", delta=f"{roi:.0f}% ROI", help="Profit after campaign costs")

st.markdown("---")

# Retention strategies
st.markdown("### 🎯 Retention Strategies")

col1, col2 = st.columns(2)

with col1:
    st.markdown("""
    #### High-Risk Customers (>70% churn probability)
    - **Immediate Action**: Personal outreach within 24 hours
    - **Incentive**: 15-20% exclusive discount
    - **Support**: Dedicated account manager
    - **Priority**: Fast-track customer service
    - **Survey**: Understand pain points
    """)

with col2:
    st.markdown("""
    #### Medium-Risk Customers (30-70% churn probability)
    - **Engagement**: Personalized email campaigns
    - **Rewards**: Loyalty points or cashback
    - **Recommendations**: AI-powered product suggestions
    - **Monitoring**: Track engagement metrics
    - **Feedback**: Request reviews and testimonials
    """)

st.markdown("---")

# Customer segmentation
st.markdown("### 👥 Customer Segmentation")

st.markdown("""
**Segment-Based Strategies:**

1. **High-Value At-Risk** (High CLV + High Churn Risk)
   - Maximum retention effort
   - VIP treatment and exclusive perks
   - Personal relationship management

2. **New Customers At-Risk** (Low Tenure + High Churn Risk)
   - Onboarding optimization
   - Welcome offers and tutorials
   - Early engagement campaigns

3. **Dissatisfied Customers** (Low Satisfaction + High Churn Risk)
   - Immediate service recovery
   - Complaint resolution priority
   - Compensation or goodwill gestures

4. **Low-Engagement Customers** (Low Activity + High Churn Risk)
   - Re-engagement campaigns
   - Product education content
   - Special promotions to drive activity
""")

st.markdown("---")

st.markdown("""
<div style='text-align: center; color: #666;'>
    <p>💼 Business Impact | Customer Churn Prediction</p>
</div>
""", unsafe_allow_html=True)
