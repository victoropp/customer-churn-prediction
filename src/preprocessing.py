"""Preprocessing pipeline for customer churn prediction."""
import pandas as pd
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import StandardScaler, RobustScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
import config


class FeatureEngineer(BaseEstimator, TransformerMixin):
    """Create engineered features for churn prediction."""
    
    def fit(self, X, y=None):
        return self
    
    def transform(self, X):
        X = X.copy()
        
        # Engagement score (composite metric)
        X['EngagementScore'] = (
            X['HourSpendOnApp'].fillna(0) * 0.4 +
            X['NumberOfDeviceRegistered'] * 0.3 +
            X['OrderCount'].fillna(0) * 0.3
        )
        
        # Recency risk (normalized days since last order)
        X['RecencyRisk'] = X['DaySinceLastOrder'].fillna(0) / (X['Tenure'].fillna(1) + 1)
        
        # Average order value
        X['AvgOrderValue'] = X['CashbackAmount'] / (X['OrderCount'].fillna(1) + 0.01)
        
        # Coupon usage rate
        X['CouponUsageRate'] = X['CouponUsed'].fillna(0) / (X['OrderCount'].fillna(1) + 0.01)
        
        # Cashback ratio
        X['CashbackRatio'] = X['CashbackAmount'] / (X['CashbackAmount'].max() + 1)
        
        # Complaint impact (interaction with satisfaction)
        X['ComplaintImpact'] = X['Complain'] * (5 - X['SatisfactionScore'])
        
        # Tenure segments
        X['TenureSegment'] = pd.cut(
            X['Tenure'].fillna(0),
            bins=[-1, 3, 12, 24, 100],
            labels=['New', 'Growing', 'Established', 'Loyal']
        )
        
        # Order frequency (orders per month)
        X['OrderFrequency'] = X['OrderCount'].fillna(0) / (X['Tenure'].fillna(1) + 1)
        
        # High value customer flag
        X['HighValueCustomer'] = (X['CashbackAmount'] > X['CashbackAmount'].quantile(0.75)).astype(int)
        
        # Low satisfaction flag
        X['LowSatisfaction'] = (X['SatisfactionScore'] <= 2).astype(int)
        
        return X


def create_preprocessing_pipeline(use_smote: bool = True) -> Pipeline:
    """
    Create preprocessing pipeline for customer churn data.
    
    Args:
        use_smote: Whether to apply SMOTE for handling class imbalance
        
    Returns:
        Scikit-learn pipeline
    """
    # Numeric features (original + engineered)
    numeric_features = config.NUMERIC_FEATURES + [
        'EngagementScore', 'RecencyRisk', 'AvgOrderValue', 
        'CouponUsageRate', 'CashbackRatio', 'ComplaintImpact',
        'OrderFrequency', 'HighValueCustomer', 'LowSatisfaction'
    ]
    
    # Categorical features (original + engineered)
    categorical_features = config.CATEGORICAL_FEATURES + ['TenureSegment']
    
    # Binary features
    binary_features = config.BINARY_FEATURES
    
    # Ordinal features
    ordinal_features = list(config.ORDINAL_FEATURES.keys())
    
    # Numeric pipeline: impute with median, then scale
    numeric_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', RobustScaler())  # Better for outliers
    ])
    
    # Categorical pipeline: impute with most frequent, then one-hot encode
    categorical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('onehot', OneHotEncoder(drop='first', sparse_output=False, handle_unknown='ignore'))
    ])
    
    # Binary pipeline: just impute with most frequent
    binary_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='most_frequent'))
    ])
    
    # Ordinal pipeline: impute with median
    ordinal_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median'))
    ])
    
    # Combine all transformers
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, numeric_features),
            ('cat', categorical_transformer, categorical_features),
            ('bin', binary_transformer, binary_features),
            ('ord', ordinal_transformer, ordinal_features)
        ],
        remainder='drop'
    )
    
    # Create full pipeline
    if use_smote:
        pipeline = ImbPipeline(steps=[
            ('feature_engineer', FeatureEngineer()),
            ('preprocessor', preprocessor),
            ('smote', SMOTE(random_state=config.RANDOM_STATE, k_neighbors=5))
        ])
    else:
        pipeline = Pipeline(steps=[
            ('feature_engineer', FeatureEngineer()),
            ('preprocessor', preprocessor)
        ])
    
    return pipeline


def get_feature_names(pipeline: Pipeline, X: pd.DataFrame) -> list:
    """
    Get feature names after preprocessing.
    
    Args:
        pipeline: Fitted preprocessing pipeline
        X: Input DataFrame
        
    Returns:
        List of feature names
    """
    # Apply feature engineering
    X_eng = pipeline.named_steps['feature_engineer'].transform(X)
    
    # Get preprocessor
    preprocessor = pipeline.named_steps['preprocessor']
    
    feature_names = []
    
    # Numeric features
    numeric_features = config.NUMERIC_FEATURES + [
        'EngagementScore', 'RecencyRisk', 'AvgOrderValue', 
        'CouponUsageRate', 'CashbackRatio', 'ComplaintImpact',
        'OrderFrequency', 'HighValueCustomer', 'LowSatisfaction'
    ]
    feature_names.extend(numeric_features)
    
    # Categorical features (one-hot encoded)
    categorical_features = config.CATEGORICAL_FEATURES + ['TenureSegment']
    cat_transformer = preprocessor.named_transformers_['cat']
    if hasattr(cat_transformer.named_steps['onehot'], 'get_feature_names_out'):
        cat_names = cat_transformer.named_steps['onehot'].get_feature_names_out(categorical_features)
        feature_names.extend(cat_names)
    
    # Binary features
    feature_names.extend(config.BINARY_FEATURES)
    
    # Ordinal features
    feature_names.extend(list(config.ORDINAL_FEATURES.keys()))
    
    return feature_names


if __name__ == "__main__":
    # Test preprocessing pipeline
    from data_loader import load_splits, get_feature_target_split
    
    train, val, test = load_splits()
    X_train, y_train = get_feature_target_split(train)
    
    # Create and fit pipeline
    pipeline = create_preprocessing_pipeline(use_smote=True)
    X_train_processed = pipeline.fit_transform(X_train, y_train)
    
    print(f"\nOriginal shape: {X_train.shape}")
    print(f"Processed shape: {X_train_processed.shape}")
    print(f"Class distribution after SMOTE: {np.bincount(y_train)}")
    
    print("\nPreprocessing pipeline test complete!")
