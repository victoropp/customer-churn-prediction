"""Data Explorer page - simplified version."""
import streamlit as st
import sys
from pathlib import Path
import pandas as pd
import plotly.express as px

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).parent.parent / "utils"))

from streamlit_utils import set_page_config, apply_custom_css, create_sidebar
import config
from data_loader import load_splits

set_page_config("Data Explorer")
apply_custom_css()
create_sidebar()

st.markdown("<h1 class='main-title'>🔍 Data Explorer</h1>", unsafe_allow_html=True)
st.markdown("<p class='subtitle'>Exploratory Data Analysis</p>", unsafe_allow_html=True)

try:
    train, val, test = load_splits()
    df = pd.concat([train, val, test], ignore_index=True)
    
    st.markdown("### 📊 Dataset Overview")
    
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Total Customers", f"{len(df):,}")
    with col2:
        st.metric("Features", len(df.columns) - 2)
    with col3:
        churn_rate = df['Churn'].mean()
        st.metric("Churn Rate", f"{churn_rate:.1%}")
    with col4:
        missing_pct = (df.isnull().sum().sum() / (len(df) * len(df.columns))) * 100
        st.metric("Missing Data", f"{missing_pct:.1f}%")
    
    st.markdown("---")
    
    # Data preview
    st.markdown("### 📋 Data Preview")
    st.dataframe(df.head(20), use_container_width=True)
    
    st.markdown("---")
    
    # Feature distributions
    st.markdown("### 📈 Feature Distributions")
    
    numeric_cols = df.select_dtypes(include=['float64', 'int64']).columns.tolist()
    numeric_cols = [col for col in numeric_cols if col not in ['CustomerID', 'Churn']]
    
    selected_feature = st.selectbox("Select Feature", numeric_cols)
    
    fig = px.histogram(df, x=selected_feature, color='Churn', 
                      title=f'{selected_feature} Distribution by Churn Status',
                      barmode='overlay', opacity=0.7)
    st.plotly_chart(fig, use_container_width=True)
    
    st.markdown("---")
    
    # Correlation with churn
    st.markdown("### 🔗 Correlation with Churn")
    
    numeric_df = df[numeric_cols + ['Churn']]
    correlations = numeric_df.corr()['Churn'].drop('Churn').sort_values(ascending=False)
    
    fig = px.bar(x=correlations.values, y=correlations.index, 
                orientation='h', title='Feature Correlation with Churn')
    st.plotly_chart(fig, use_container_width=True)
    
except Exception as e:
    st.error(f"Error loading data: {str(e)}")
