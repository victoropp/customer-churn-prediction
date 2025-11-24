"""Model Performance page."""
import streamlit as st
import sys
from pathlib import Path
import json
import pandas as pd
import plotly.graph_objects as go

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).parent.parent / "utils"))

from streamlit_utils import set_page_config, apply_custom_css, create_sidebar
import config

set_page_config("Model Performance")
apply_custom_css()
create_sidebar()

st.markdown("<h1 class='main-title'>📈 Model Performance</h1>", unsafe_allow_html=True)
st.markdown("<p class='subtitle'>Comprehensive Model Evaluation & Comparison</p>", unsafe_allow_html=True)

try:
    with open(config.METRICS_FILE, 'r') as f:
        metrics = json.load(f)
    
    st.markdown("### 🏆 Model Comparison")
    
    comparison_df = pd.DataFrame(metrics['comparison'])
    st.dataframe(comparison_df.style.highlight_max(axis=0), use_container_width=True)
    
    st.markdown("---")
    
    # Performance charts
    st.markdown("### 📊 Performance Metrics")
    
    fig = go.Figure()
    
    for metric in ['roc_auc', 'precision', 'recall', 'f1']:
        fig.add_trace(go.Bar(
            name=metric.upper(),
            x=comparison_df['model'],
            y=comparison_df[metric],
            text=comparison_df[metric].apply(lambda x: f'{x:.3f}'),
            textposition='auto'
        ))
    
    fig.update_layout(
        title='Model Performance Comparison',
        barmode='group',
        height=500,
        yaxis_range=[0, 1]
    )
    
    st.plotly_chart(fig, use_container_width=True)
    
    st.markdown("---")
    
    # Best model details
    st.markdown("### ⭐ Best Model Details")
    
    best_model = metrics['best_model']
    test_metrics = metrics['test_metrics']
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Model", best_model.upper())
    with col2:
        st.metric("ROC-AUC", f"{test_metrics['roc_auc']:.1%}")
    with col3:
        st.metric("Recall", f"{test_metrics['recall']:.1%}")
    with col4:
        st.metric("Precision", f"{test_metrics['precision']:.1%}")
    
    st.markdown("---")
    
    # Cost optimization results
    if 'optimal_threshold' in metrics['all_models'].get(best_model, {}):
        st.markdown("### 💰 Cost Optimization")
        
        model_metrics = metrics['all_models'][best_model]
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("#### Default Threshold (0.5)")
            st.metric("Cost per Customer", f"${model_metrics.get('cost', 0):.4f}")
            st.metric("Recall", f"{model_metrics['recall']:.1%}")
        
        with col2:
            st.markdown(f"#### Optimal Threshold ({model_metrics['optimal_threshold']:.3f})")
            st.metric("Cost per Customer", f"${model_metrics['optimal_cost']:.4f}")
            st.metric("Recall", f"{model_metrics['optimal_recall']:.1%}")
            st.metric("Cost Reduction", f"{model_metrics.get('cost_reduction_pct', 0):.1f}%", delta="Improvement")
    
except Exception as e:
    st.error(f"Error loading metrics: {str(e)}")
