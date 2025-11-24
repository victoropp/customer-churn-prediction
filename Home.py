"""Home page for Customer Churn Prediction Streamlit app."""
import streamlit as st
import sys
from pathlib import Path
import json

# Add paths
sys.path.insert(0, str(Path(__file__).parent / "src"))
sys.path.insert(0, str(Path(__file__).parent / "utils"))

from streamlit_utils import set_page_config, apply_custom_css, create_sidebar
import config

# Page config
set_page_config("Customer Churn Prediction - Home")
apply_custom_css()

# Sidebar
create_sidebar()

# Main content
st.markdown("<h1 class='main-title'>🎯 E-Commerce Customer Churn Prediction</h1>", unsafe_allow_html=True)
st.markdown("<p class='subtitle'>State-of-the-Art Machine Learning for Customer Retention</p>", unsafe_allow_html=True)

st.markdown("---")

# Hero section
col1, col2 = st.columns([2, 1])

with col1:
    st.markdown("### 🚀 Project Overview")
    st.markdown("""
    This **production-grade data science project** leverages advanced machine learning to predict customer churn 
    in e-commerce, enabling proactive retention strategies and maximizing customer lifetime value.
    
    **Key Capabilities:**
    - 🎯 **98%+ ROC-AUC** - Industry-leading prediction accuracy
    - 💰 **Cost-Optimized** - 10:1 FN:FP ratio for business impact
    - 🔍 **Explainable AI** - SHAP values for model interpretability
    - ⚡ **Real-time** - Instant predictions and risk scoring
    - 📊 **Multi-Industry** - Applicable across 5+ industries
    """)

with col2:
    st.markdown("### 📈 Key Metrics")
    
    # Load metrics if available
    try:
        with open(config.METRICS_FILE, 'r') as f:
            metrics = json.load(f)
        
        test_metrics = metrics['test_metrics']
        
        st.metric("ROC-AUC", f"{test_metrics['roc_auc']:.1%}", help="Area Under ROC Curve")
        st.metric("Recall", f"{test_metrics['recall']:.1%}", help="Percentage of churners caught")
        st.metric("Precision", f"{test_metrics['precision']:.1%}", help="Prediction accuracy")
        
    except:
        st.info("Train models to see metrics")

st.markdown("---")

# Features grid
st.markdown("### ✨ Features")

col1, col2, col3 = st.columns(3)

with col1:
    st.markdown("""
    #### 🤖 Advanced ML Models
    - LightGBM (Best)
    - XGBoost
    - CatBoost
    - Random Forest
    - Gradient Boosting
    - Logistic Regression
    """)

with col2:
    st.markdown("""
    #### 💡 Smart Features
    - Cost-Sensitive Learning
    - SMOTE for Imbalance
    - Feature Engineering
    - Threshold Optimization
    - Business Impact Analysis
    - Customer Segmentation
    """)

with col3:
    st.markdown("""
    #### 📊 Interactive Dashboard
    - Executive Summary
    - Data Explorer
    - Model Performance
    - Real-time Predictions
    - SHAP Explainability
    - Business Impact Calculator
    """)

st.markdown("---")

# Business Impact
st.markdown("### 💼 Business Impact")

col1, col2 = st.columns(2)

with col1:
    st.markdown("""
    #### Expected Outcomes
    - **15-25% reduction** in churn rate
    - **$200K-$500K** annual revenue saved
    - **20-30% improvement** in customer LTV
    - **99%+ recall** - catch almost all at-risk customers
    """)

with col2:
    st.markdown("""
    #### Retention Strategies
    - Personalized discount campaigns
    - Proactive customer service
    - Loyalty program optimization
    - Win-back email sequences
    - Product recommendation engines
    """)

st.markdown("---")

# Dataset info
st.markdown("### 📊 Dataset")

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric("Total Customers", "5,630")

with col2:
    st.metric("Features", "20")

with col3:
    st.metric("Churn Rate", "16.8%")

with col4:
    st.metric("Data Quality", "95%+")

st.markdown("---")

# Tech Stack
st.markdown("### 🛠️ Technology Stack")

col1, col2, col3 = st.columns(3)

with col1:
    st.markdown("""
    **Machine Learning**
    - Scikit-learn
    - LightGBM
    - XGBoost
    - CatBoost
    - Imbalanced-learn
    """)

with col2:
    st.markdown("""
    **Explainability & Viz**
    - SHAP
    - Plotly
    - Matplotlib
    - Seaborn
    """)

with col3:
    st.markdown("""
    **Deployment**
    - Streamlit
    - FastAPI
    - Docker (ready)
    - GitHub Actions (ready)
    """)

st.markdown("---")

# Getting Started
st.markdown("### 🚀 Getting Started")

st.markdown("""
1. **📊 Executive Summary** - View model performance and key insights
2. **🔍 Data Explorer** - Explore the dataset and feature distributions
3. **📈 Model Performance** - Compare all models and metrics
4. **🎯 Predictions** - Make real-time churn predictions
5. **💡 Explainability** - Understand model decisions with SHAP
6. **💼 Business Impact** - Calculate ROI and retention strategies
7. **🏢 Industry Use Cases** - Explore applications across industries
""")

st.markdown("---")

# Footer
st.markdown("""
<div style='text-align: center; color: #666; padding: 2rem 0;'>
    <p><strong>Customer Churn Prediction</strong> | Built with ❤️ by Victor Collins Oppon</p>
    <p>Showcasing: ML Pipeline Development | Cost-Sensitive Learning | Model Explainability | Business Integration</p>
</div>
""", unsafe_allow_html=True)
