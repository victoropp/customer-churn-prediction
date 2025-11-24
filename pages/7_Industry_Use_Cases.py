"""Industry Use Cases page."""
import streamlit as st
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "utils"))

from streamlit_utils import set_page_config, apply_custom_css, create_sidebar

set_page_config("Industry Use Cases")
apply_custom_css()
create_sidebar()

st.markdown("<h1 class='main-title'>🏢 Industry Use Cases</h1>", unsafe_allow_html=True)
st.markdown("<p class='subtitle'>Multi-Industry Applications & Success Stories</p>", unsafe_allow_html=True)

st.markdown("---")

# E-Commerce
st.markdown("### 🛍️ E-Commerce")

col1, col2 = st.columns([2, 1])

with col1:
    st.markdown("""
    **Use Case**: Personalized Retention Campaigns
    
    **Implementation**:
    - Identify high-risk customers before they churn
    - Trigger automated retention workflows
    - Personalize discount offers based on customer value
    - A/B test different retention strategies
    
    **Key Features**:
    - Real-time churn risk scoring
    - Customer segmentation by value and risk
    - Automated email/SMS campaigns
    - Product recommendation integration
    """)

with col2:
    st.metric("Expected Impact", "20-30%", delta="Retention Increase")
    st.metric("ROI", "250-400%")
    st.metric("Payback Period", "2-3 months")

st.markdown("---")

# SaaS
st.markdown("### 💻 SaaS / Subscription Services")

col1, col2 = st.columns([2, 1])

with col1:
    st.markdown("""
    **Use Case**: Subscription Churn Prevention
    
    **Implementation**:
    - Predict cancellations before renewal date
    - Proactive customer success outreach
    - Usage-based intervention triggers
    - Feature adoption campaigns
    
    **Key Features**:
    - Usage pattern analysis
    - Engagement scoring
    - Automated health checks
    - Upgrade/downgrade recommendations
    """)

with col2:
    st.metric("Expected Impact", "15-25%", delta="Churn Reduction")
    st.metric("ROI", "300-500%")
    st.metric("MRR Saved", "$50K-$200K")

st.markdown("---")

# Telecom
st.markdown("### 📱 Telecommunications")

col1, col2 = st.columns([2, 1])

with col1:
    st.markdown("""
    **Use Case**: Contract Renewal Optimization
    
    **Implementation**:
    - Identify customers likely to switch providers
    - Targeted upgrade and bundle offers
    - Network quality issue resolution
    - Competitive retention pricing
    
    **Key Features**:
    - Contract end-date triggers
    - Competitor offer monitoring
    - Service quality correlation
    - Family plan optimization
    """)

with col2:
    st.metric("Expected Impact", "10-20%", delta="Retention Improvement")
    st.metric("ROI", "200-350%")
    st.metric("Annual Savings", "$500K-$2M")

st.markdown("---")

# Banking
st.markdown("### 🏦 Banking & Financial Services")

col1, col2 = st.columns([2, 1])

with col1:
    st.markdown("""
    **Use Case**: Account Closure Prediction
    
    **Implementation**:
    - Early warning system for account closures
    - Personalized financial product offers
    - Relationship manager interventions
    - Fee waiver strategies for high-value customers
    
    **Key Features**:
    - Transaction pattern analysis
    - Product usage monitoring
    - Competitive rate tracking
    - Life event detection
    """)

with col2:
    st.metric("Expected Impact", "10-20%", delta="Retention Increase")
    st.metric("ROI", "150-300%")
    st.metric("Customer LTV", "+25-40%")

st.markdown("---")

# Streaming
st.markdown("### 🎬 Streaming & Media")

col1, col2 = st.columns([2, 1])

with col1:
    st.markdown("""
    **Use Case**: Content Engagement Strategies
    
    **Implementation**:
    - Predict subscription cancellations
    - Personalized content recommendations
    - Viewing habit analysis
    - Win-back campaigns for lapsed subscribers
    
    **Key Features**:
    - Watch time tracking
    - Content preference modeling
    - Binge-watching patterns
    - New release notifications
    """)

with col2:
    st.metric("Expected Impact", "25-35%", delta="Subscriber Retention")
    st.metric("ROI", "400-600%")
    st.metric("LTV Increase", "+30-50%")

st.markdown("---")

# Implementation Guide
st.markdown("### 🚀 Implementation Guide")

tab1, tab2, tab3 = st.tabs(["Phase 1: Setup", "Phase 2: Integration", "Phase 3: Optimization"])

with tab1:
    st.markdown("""
    **Phase 1: Data Collection & Model Training (2-4 weeks)**
    
    1. **Data Preparation**
       - Collect historical customer data
       - Define churn criteria for your business
       - Clean and validate data quality
    
    2. **Model Training**
       - Train models on your data
       - Validate performance metrics
       - Optimize threshold for your cost structure
    
    3. **Testing**
       - Run predictions on holdout set
       - Calculate expected ROI
       - Get stakeholder buy-in
    """)

with tab2:
    st.markdown("""
    **Phase 2: System Integration (3-6 weeks)**
    
    1. **API Deployment**
       - Deploy model as REST API
       - Integrate with CRM system
       - Set up real-time scoring
    
    2. **Workflow Automation**
       - Configure retention campaign triggers
       - Set up email/SMS automation
       - Create customer service alerts
    
    3. **Dashboard Setup**
       - Deploy Streamlit dashboard
       - Train team on interpretation
       - Establish monitoring protocols
    """)

with tab3:
    st.markdown("""
    **Phase 3: Continuous Optimization (Ongoing)**
    
    1. **Performance Monitoring**
       - Track actual vs predicted churn
       - Monitor campaign effectiveness
       - Calculate realized ROI
    
    2. **Model Retraining**
       - Retrain monthly with new data
       - A/B test model versions
       - Adjust thresholds as needed
    
    3. **Strategy Refinement**
       - Optimize retention offers
       - Personalize campaigns further
       - Expand to new customer segments
    """)

st.markdown("---")

st.markdown("""
<div style='text-align: center; color: #666;'>
    <p>🏢 Industry Use Cases | Customer Churn Prediction</p>
</div>
""", unsafe_allow_html=True)
