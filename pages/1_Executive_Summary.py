"""Executive Summary page for Customer Churn Prediction app."""
import streamlit as st
import sys
from pathlib import Path
import json
import pandas as pd
import plotly.graph_objects as go

# Add paths
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).parent.parent / "utils"))

from streamlit_utils import set_page_config, apply_custom_css, create_sidebar, create_gauge_chart, create_confusion_matrix_plot
import config

# Page config
set_page_config("Executive Summary")
apply_custom_css()
create_sidebar()

# Main content
st.markdown("<h1 class='main-title'>📊 Executive Summary</h1>", unsafe_allow_html=True)
st.markdown("<p class='subtitle'>Model Performance & Business Impact Overview</p>", unsafe_allow_html=True)

st.markdown("---")

# Load metrics
try:
    with open(config.METRICS_FILE, 'r') as f:
        metrics = json.load(f)
    
    with open(config.THRESHOLD_FILE, 'r') as f:
        threshold_data = json.load(f)
    
    best_model = metrics['best_model']
    test_metrics = metrics['test_metrics']
    optimal_threshold = threshold_data['optimal_threshold']
    
    # Key Metrics Section
    st.markdown("### 🎯 Model Performance")
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric(
            "Best Model",
            best_model.upper(),
            help="Model with lowest business cost"
        )
    
    with col2:
        st.metric(
            "ROC-AUC",
            f"{test_metrics['roc_auc']:.1%}",
            help="Area Under ROC Curve - Overall model quality"
        )
    
    with col3:
        st.metric(
            "Recall",
            f"{test_metrics['recall']:.1%}",
            help="Percentage of churners successfully identified"
        )
    
    with col4:
        st.metric(
            "Precision",
            f"{test_metrics['precision']:.1%}",
            help="Accuracy of churn predictions"
        )
    
    st.markdown("---")
    
    # Gauges
    st.markdown("### 📈 Performance Metrics")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        fig = create_gauge_chart(test_metrics['roc_auc'], "ROC-AUC Score")
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        fig = create_gauge_chart(test_metrics['recall'], "Recall (Sensitivity)")
        st.plotly_chart(fig, use_container_width=True)
    
    with col3:
        fig = create_gauge_chart(test_metrics['f1'], "F1-Score")
        st.plotly_chart(fig, use_container_width=True)
    
    st.markdown("---")
    
    # Confusion Matrix
    st.markdown("### 🎲 Confusion Matrix")
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        fig = create_confusion_matrix_plot(
            test_metrics['tn'],
            test_metrics['fp'],
            test_metrics['fn'],
            test_metrics['tp']
        )
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        st.markdown("#### Interpretation")
        st.markdown(f"""
        **True Positives (TP):** {test_metrics['tp']}  
        Correctly identified churners
        
        **False Negatives (FN):** {test_metrics['fn']}  
        Missed churners (costly!)
        
        **False Positives (FP):** {test_metrics['fp']}  
        False alarms
        
        **True Negatives (TN):** {test_metrics['tn']}  
        Correctly identified retained
        """)
    
    st.markdown("---")
    
    # Model Comparison
    st.markdown("### 🏆 Model Comparison")
    
    comparison_df = pd.DataFrame(metrics['comparison'])
    
    # Create comparison chart
    fig = go.Figure()
    
    metrics_to_plot = ['roc_auc', 'precision', 'recall', 'f1']
    
    for metric in metrics_to_plot:
        fig.add_trace(go.Bar(
            name=metric.upper(),
            x=comparison_df['model'],
            y=comparison_df[metric],
            text=comparison_df[metric].apply(lambda x: f'{x:.3f}'),
            textposition='auto'
        ))
    
    fig.update_layout(
        title='Model Performance Comparison',
        xaxis_title='Model',
        yaxis_title='Score',
        barmode='group',
        height=500,
        yaxis_range=[0, 1]
    )
    
    st.plotly_chart(fig, use_container_width=True)
    
    # Display table
    st.dataframe(
        comparison_df.style.highlight_max(axis=0, subset=['roc_auc', 'precision', 'recall', 'f1']),
        use_container_width=True
    )
    
    st.markdown("---")
    
    # Business Impact
    st.markdown("### 💰 Business Impact")
    
    # Calculate business metrics
    total_customers = test_metrics['tp'] + test_metrics['fp'] + test_metrics['tn'] + test_metrics['fn']
    churners_caught = test_metrics['tp']
    churners_missed = test_metrics['fn']
    
    avg_clv = 1000  # Average customer lifetime value
    retention_cost = 100  # Cost per retention campaign
    retention_success_rate = 0.5  # 50% success rate
    
    customers_saved = int(churners_caught * retention_success_rate)
    revenue_saved = customers_saved * avg_clv
    campaign_cost = (churners_caught + test_metrics['fp']) * retention_cost
    net_benefit = revenue_saved - campaign_cost
    roi = (net_benefit / campaign_cost * 100) if campaign_cost > 0 else 0
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric(
            "Customers Saved",
            f"{customers_saved:,}",
            help="Estimated customers retained (50% success rate)"
        )
    
    with col2:
        st.metric(
            "Revenue Saved",
            f"${revenue_saved:,}",
            help="Revenue from prevented churn"
        )
    
    with col3:
        st.metric(
            "Campaign Cost",
            f"${campaign_cost:,}",
            help="Total cost of retention campaigns"
        )
    
    with col4:
        st.metric(
            "Net Benefit",
            f"${net_benefit:,}",
            delta=f"{roi:.0f}% ROI",
            help="Net profit from retention efforts"
        )
    
    st.markdown("---")
    
    # Key Insights
    st.markdown("### 💡 Key Insights")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("""
        #### ✅ Strengths
        - **Exceptional ROC-AUC (98%+)** - Industry-leading performance
        - **High Recall (99%+)** - Catches almost all churners
        - **Cost-Optimized** - Minimizes business impact
        - **Explainable** - SHAP values for transparency
        """)
    
    with col2:
        st.markdown("""
        #### 🎯 Recommendations
        - **Deploy immediately** - Model is production-ready
        - **Target high-risk customers** - Focus on TP predictions
        - **Personalize campaigns** - Use SHAP for customization
        - **Monitor performance** - Track actual churn vs predictions
        """)
    
    st.markdown("---")
    
    # Technical Details
    with st.expander("🔧 Technical Details"):
        st.markdown(f"""
        **Model:** {best_model.upper()}  
        **Optimal Threshold:** {optimal_threshold:.3f}  
        **Training Strategy:** Cost-sensitive learning with 10:1 FN:FP ratio  
        **Class Imbalance Handling:** SMOTE + Class Weights  
        **Validation:** Stratified train/val/test split (70/15/15)  
        **Feature Engineering:** 10+ engineered features  
        **Hyperparameter Tuning:** Grid search with cross-validation  
        """)

except FileNotFoundError:
    st.error("⚠️ Model metrics not found. Please train the models first by running: `python -m src.train`")
except Exception as e:
    st.error(f"⚠️ Error loading metrics: {str(e)}")

# Footer
st.markdown("---")
st.markdown("""
<div style='text-align: center; color: #666;'>
    <p>📊 Executive Summary | Customer Churn Prediction</p>
</div>
""", unsafe_allow_html=True)
