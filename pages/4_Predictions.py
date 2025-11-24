"""Predictions page for Customer Churn Prediction app."""
import streamlit as st
import sys
from pathlib import Path
import pandas as pd
import numpy as np

# Add paths
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).parent.parent / "utils"))

from streamlit_utils import set_page_config, apply_custom_css, create_sidebar
import config
from modeling import load_model
import json

# Page config
set_page_config("Predictions")
apply_custom_css()
create_sidebar()

# Main content
st.markdown("<h1 class='main-title'>🎯 Churn Predictions</h1>", unsafe_allow_html=True)
st.markdown("<p class='subtitle'>Real-time Customer Churn Risk Assessment</p>", unsafe_allow_html=True)

st.markdown("---")

# Load model
try:
    model = load_model(config.BEST_MODEL_FILE)
    with open(config.THRESHOLD_FILE, 'r') as f:
        threshold_data = json.load(f)
    optimal_threshold = threshold_data['optimal_threshold']
    
    st.success(f"✅ Model loaded successfully! Using optimal threshold: {optimal_threshold:.3f}")
    
    st.markdown("---")
    
    # Prediction Interface
    st.markdown("### 📝 Customer Information")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        tenure = st.number_input("Tenure (months)", min_value=0, max_value=100, value=12, help="How long customer has been with company")
        city_tier = st.selectbox("City Tier", [1, 2, 3], help="City classification")
        warehouse_to_home = st.number_input("Warehouse to Home (km)", min_value=0, max_value=200, value=15, help="Distance from warehouse")
        preferred_login_device = st.selectbox("Preferred Login Device", ["Mobile Phone", "Computer", "Phone"], help="Primary device used")
        preferred_payment_mode = st.selectbox("Preferred Payment Mode", ["Debit Card", "Credit Card", "E wallet", "COD", "UPI"], help="Payment method")
    
    with col2:
        gender = st.selectbox("Gender", ["Male", "Female"], help="Customer gender")
        hour_spend_on_app = st.number_input("Hours Spent on App", min_value=0.0, max_value=10.0, value=3.0, step=0.1, help="Average hours per session")
        number_of_device_registered = st.number_input("Number of Devices Registered", min_value=1, max_value=10, value=3, help="Devices linked to account")
        prefered_order_cat = st.selectbox("Preferred Order Category", ["Laptop & Accessory", "Mobile Phone", "Fashion", "Grocery", "Others"], help="Most ordered category")
        satisfaction_score = st.slider("Satisfaction Score", min_value=1, max_value=5, value=3, help="Customer satisfaction rating")
    
    with col3:
        marital_status = st.selectbox("Marital Status", ["Single", "Married", "Divorced"], help="Marital status")
        number_of_address = st.number_input("Number of Addresses", min_value=1, max_value=20, value=2, help="Saved delivery addresses")
        complain = st.selectbox("Has Complaint?", [0, 1], format_func=lambda x: "Yes" if x == 1 else "No", help="Filed complaint in last month")
        order_amount_hike = st.number_input("Order Amount Hike (%)", min_value=0, max_value=50, value=15, help="Percentage increase in order value")
        coupon_used = st.number_input("Coupons Used", min_value=0, max_value=20, value=3, help="Coupons used in last month")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        order_count = st.number_input("Order Count", min_value=1, max_value=20, value=5, help="Orders in last month")
    
    with col2:
        days_since_last_order = st.number_input("Days Since Last Order", min_value=0, max_value=50, value=3, help="Days since last purchase")
    
    with col3:
        cashback_amount = st.number_input("Cashback Amount ($)", min_value=0.0, max_value=500.0, value=150.0, step=10.0, help="Total cashback received")
    
    st.markdown("---")
    
    # Predict button
    if st.button("🔮 Predict Churn Risk", type="primary", use_container_width=True):
        # Create input DataFrame
        input_data = pd.DataFrame({
            'CustomerID': [99999],  # Dummy ID
            'Tenure': [tenure],
            'CityTier': [city_tier],
            'WarehouseToHome': [warehouse_to_home],
            'PreferredLoginDevice': [preferred_login_device],
            'PreferredPaymentMode': [preferred_payment_mode],
            'Gender': [gender],
            'HourSpendOnApp': [hour_spend_on_app],
            'NumberOfDeviceRegistered': [number_of_device_registered],
            'PreferedOrderCat': [prefered_order_cat],
            'SatisfactionScore': [satisfaction_score],
            'MaritalStatus': [marital_status],
            'NumberOfAddress': [number_of_address],
            'Complain': [complain],
            'OrderAmountHikeFromlastYear': [order_amount_hike],
            'CouponUsed': [coupon_used],
            'OrderCount': [order_count],
            'DaySinceLastOrder': [days_since_last_order],
            'CashbackAmount': [cashback_amount]
        })
        
        # Make prediction
        try:
            churn_proba = model.predict_proba(input_data.drop('CustomerID', axis=1))[0, 1]
            churn_pred = 1 if churn_proba >= optimal_threshold else 0
            
            st.markdown("---")
            st.markdown("### 📊 Prediction Results")
            
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.metric("Churn Probability", f"{churn_proba:.1%}")
            
            with col2:
                risk_level = "🔴 HIGH RISK" if churn_proba >= 0.7 else "🟡 MEDIUM RISK" if churn_proba >= 0.3 else "🟢 LOW RISK"
                st.metric("Risk Level", risk_level)
            
            with col3:
                prediction = "⚠️ WILL CHURN" if churn_pred == 1 else "✅ WILL STAY"
                st.metric("Prediction", prediction)
            
            # Progress bar
            st.progress(churn_proba)
            
            # Recommendations
            st.markdown("---")
            st.markdown("### 💡 Recommended Actions")
            
            if churn_proba >= 0.7:
                st.error("""
                **🚨 URGENT ACTION REQUIRED**
                - Immediate personalized outreach
                - Offer exclusive retention discount (15-20%)
                - Assign dedicated account manager
                - Priority customer service
                - Survey to understand pain points
                """)
            elif churn_proba >= 0.3:
                st.warning("""
                **⚠️ PROACTIVE ENGAGEMENT RECOMMENDED**
                - Send personalized product recommendations
                - Offer loyalty rewards or cashback
                - Engage through email/SMS campaigns
                - Monitor engagement closely
                """)
            else:
                st.success("""
                **✅ CUSTOMER IS HEALTHY**
                - Continue standard engagement
                - Upsell/cross-sell opportunities
                - Invite to loyalty program
                - Request feedback/reviews
                """)
            
        except Exception as e:
            st.error(f"⚠️ Prediction error: {str(e)}")
    
    st.markdown("---")
    
    # Batch Predictions
    with st.expander("📁 Batch Predictions (Upload CSV)"):
        st.markdown("""
        Upload a CSV file with customer data to get predictions for multiple customers.
        
        **Required columns:** Tenure, CityTier, WarehouseToHome, PreferredLoginDevice, PreferredPaymentMode, 
        Gender, HourSpendOnApp, NumberOfDeviceRegistered, PreferedOrderCat, SatisfactionScore, 
        MaritalStatus, NumberOfAddress, Complain, OrderAmountHikeFromlastYear, CouponUsed, 
        OrderCount, DaySinceLastOrder, CashbackAmount
        """)
        
        uploaded_file = st.file_uploader("Choose a CSV file", type="csv")
        
        if uploaded_file is not None:
            try:
                df = pd.read_csv(uploaded_file)
                st.write(f"Loaded {len(df)} customers")
                
                if st.button("Generate Predictions"):
                    # Add dummy CustomerID if not present
                    if 'CustomerID' not in df.columns:
                        df['CustomerID'] = range(1, len(df) + 1)
                    
                    # Make predictions
                    X = df.drop('CustomerID', axis=1, errors='ignore')
                    probas = model.predict_proba(X)[:, 1]
                    preds = (probas >= optimal_threshold).astype(int)
                    
                    # Add to dataframe
                    df['ChurnProbability'] = probas
                    df['ChurnPrediction'] = preds
                    df['RiskLevel'] = pd.cut(probas, bins=[0, 0.3, 0.7, 1.0], labels=['Low', 'Medium', 'High'])
                    
                    st.success(f"✅ Predictions generated for {len(df)} customers!")
                    
                    # Display results
                    st.dataframe(df[['CustomerID', 'ChurnProbability', 'ChurnPrediction', 'RiskLevel']].head(20))
                    
                    # Download button
                    csv = df.to_csv(index=False)
                    st.download_button(
                        label="📥 Download Predictions CSV",
                        data=csv,
                        file_name="churn_predictions.csv",
                        mime="text/csv"
                    )
                    
                    # Summary stats
                    col1, col2, col3 = st.columns(3)
                    with col1:
                        st.metric("Total Customers", len(df))
                    with col2:
                        st.metric("Predicted Churners", (preds == 1).sum())
                    with col3:
                        st.metric("Avg Churn Probability", f"{probas.mean():.1%}")
                    
            except Exception as e:
                st.error(f"⚠️ Error processing file: {str(e)}")

except FileNotFoundError:
    st.error("⚠️ Model not found. Please train the model first by running: `python -m src.train`")
except Exception as e:
    st.error(f"⚠️ Error loading model: {str(e)}")

# Footer
st.markdown("---")
st.markdown("""
<div style='text-align: center; color: #666;'>
    <p>🎯 Predictions | Customer Churn Prediction</p>
</div>
""", unsafe_allow_html=True)
