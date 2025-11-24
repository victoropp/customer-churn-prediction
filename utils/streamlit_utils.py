"""Streamlit utilities for customer churn prediction app."""
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
from pathlib import Path


def set_page_config(page_title: str = "Customer Churn Prediction"):
    """Set page configuration."""
    st.set_page_config(
        page_title=page_title,
        page_icon="📊",
        layout="wide",
        initial_sidebar_state="expanded"
    )


def apply_custom_css():
    """Apply custom CSS styling."""
    st.markdown("""
        <style>
        /* Main title styling */
        .main-title {
            font-size: 2.5rem;
            font-weight: 700;
            color: #1f77b4;
            margin-bottom: 0.5rem;
        }
        
        /* Subtitle styling */
        .subtitle {
            font-size: 1.2rem;
            color: #666;
            margin-bottom: 2rem;
        }
        
        /* Metric card styling */
        .metric-card {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            padding: 1.5rem;
            border-radius: 10px;
            color: white;
            box-shadow: 0 4px 6px rgba(0,0,0,0.1);
        }
        
        /* Info box styling */
        .info-box {
            background-color: #f0f2f6;
            padding: 1.5rem;
            border-radius: 10px;
            border-left: 4px solid #1f77b4;
            margin: 1rem 0;
        }
        
        /* Success box */
        .success-box {
            background-color: #d4edda;
            padding: 1.5rem;
            border-radius: 10px;
            border-left: 4px solid #28a745;
            margin: 1rem 0;
        }
        
        /* Warning box */
        .warning-box {
            background-color: #fff3cd;
            padding: 1.5rem;
            border-radius: 10px;
            border-left: 4px solid #ffc107;
            margin: 1rem 0;
        }
        
        /* Hide Streamlit branding */
        #MainMenu {visibility: hidden;}
        footer {visibility: hidden;}
        
        /* Sidebar styling */
        .css-1d391kg {
            background-color: #f8f9fa;
        }
        </style>
    """, unsafe_allow_html=True)


def create_sidebar():
    """Create sidebar with navigation and info."""
    with st.sidebar:
        st.markdown("### 🎯 Customer Churn Prediction")
        st.markdown("---")
        
        st.markdown("#### 📊 Project Info")
        st.info("""
        **State-of-the-art ML project** for predicting and preventing customer churn in e-commerce.
        
        - 6 ML Models
        - Cost-Sensitive Learning
        - 98%+ ROC-AUC
        - Real-time Predictions
        """)
        
        st.markdown("---")
        st.markdown("#### 🛠️ Tech Stack")
        tech_stack = [
            "Python",
            "Scikit-learn",
            "LightGBM / XGBoost / CatBoost",
            "SHAP",
            "Streamlit",
            "Plotly"
        ]
        for tech in tech_stack:
            st.markdown(f"- {tech}")
        
        st.markdown("---")
        st.markdown("#### 👨‍💻 Author")
        st.markdown("**Victor Collins Oppon**")
        st.markdown("*Data Scientist*")
        
        st.markdown("---")
        st.markdown("#### 📚 Navigation")
        st.markdown("""
        Use the pages above to explore:
        - Executive Summary
        - Data Explorer
        - Model Performance
        - Predictions
        - Explainability
        - Business Impact
        - Industry Use Cases
        """)


def display_metric_card(title: str, value: str, delta: str = None, icon: str = "📊"):
    """Display a metric card."""
    delta_html = f"<p style='color: #28a745; font-size: 0.9rem; margin: 0;'>{delta}</p>" if delta else ""
    
    st.markdown(f"""
        <div class="metric-card">
            <p style='font-size: 0.9rem; margin: 0; opacity: 0.9;'>{icon} {title}</p>
            <h2 style='margin: 0.5rem 0; font-size: 2rem;'>{value}</h2>
            {delta_html}
        </div>
    """, unsafe_allow_html=True)


def create_gauge_chart(value: float, title: str, max_value: float = 1.0):
    """Create a gauge chart for metrics."""
    fig = go.Figure(go.Indicator(
        mode="gauge+number+delta",
        value=value,
        domain={'x': [0, 1], 'y': [0, 1]},
        title={'text': title, 'font': {'size': 20}},
        gauge={
            'axis': {'range': [None, max_value], 'tickwidth': 1, 'tickcolor': "darkblue"},
            'bar': {'color': "darkblue"},
            'bgcolor': "white",
            'borderwidth': 2,
            'bordercolor': "gray",
            'steps': [
                {'range': [0, max_value*0.5], 'color': '#ffcccc'},
                {'range': [max_value*0.5, max_value*0.75], 'color': '#ffffcc'},
                {'range': [max_value*0.75, max_value], 'color': '#ccffcc'}
            ],
            'threshold': {
                'line': {'color': "red", 'width': 4},
                'thickness': 0.75,
                'value': max_value*0.9
            }
        }
    ))
    
    fig.update_layout(height=300, margin=dict(l=20, r=20, t=50, b=20))
    return fig


def create_confusion_matrix_plot(tn, fp, fn, tp):
    """Create interactive confusion matrix."""
    z = [[tn, fp], [fn, tp]]
    
    fig = go.Figure(data=go.Heatmap(
        z=z,
        x=['Predicted Retained', 'Predicted Churned'],
        y=['Actual Retained', 'Actual Churned'],
        text=z,
        texttemplate='%{text}',
        textfont={"size": 20},
        colorscale='Blues',
        showscale=False
    ))
    
    fig.update_layout(
        title='Confusion Matrix',
        xaxis_title='Predicted',
        yaxis_title='Actual',
        height=400
    )
    
    return fig


def format_number(num: float, prefix: str = "", suffix: str = "", decimals: int = 2) -> str:
    """Format number with prefix and suffix."""
    if num >= 1_000_000:
        return f"{prefix}{num/1_000_000:.{decimals}f}M{suffix}"
    elif num >= 1_000:
        return f"{prefix}{num/1_000:.{decimals}f}K{suffix}"
    else:
        return f"{prefix}{num:.{decimals}f}{suffix}"


def create_metric_comparison_chart(models_data, metric_name):
    """Create bar chart comparing models on a specific metric."""
    fig = go.Figure(data=[
        go.Bar(
            x=[m['model'] for m in models_data],
            y=[m[metric_name] for m in models_data],
            text=[f"{m[metric_name]:.3f}" for m in models_data],
            textposition='auto',
            marker_color='steelblue'
        )
    ])
    
    fig.update_layout(
        title=f'{metric_name.upper()} Comparison',
        xaxis_title='Model',
        yaxis_title=metric_name.upper(),
        height=400,
        yaxis_range=[0, 1]
    )
    
    return fig
