"""Model training and evaluation for customer churn prediction."""
import numpy as np
import pandas as pd
from sklearn.metrics import (
    roc_auc_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_curve, precision_recall_curve
)
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from lightgbm import LGBMClassifier
from xgboost import XGBClassifier
from catboost import CatBoostClassifier
from imblearn.pipeline import Pipeline as ImbPipeline
from typing import Dict, Tuple, Any
import joblib
import json
import config
from preprocessing import create_preprocessing_pipeline


def get_model(model_name: str, use_class_weights: bool = True) -> Any:
    """
    Get model instance by name.
    
    Args:
        model_name: Name of the model
        use_class_weights: Whether to use class weights for imbalanced data
        
    Returns:
        Model instance
    """
    model_config = config.MODELS_CONFIG.get(model_name, {}).copy()
    
    if model_name == "lightgbm":
        if use_class_weights:
            model_config['class_weight'] = 'balanced'
        return LGBMClassifier(**model_config)
    
    elif model_name == "xgboost":
        if use_class_weights:
            # XGBoost uses scale_pos_weight instead of class_weight
            # Will be set during training based on class distribution
            pass
        return XGBClassifier(**model_config)
    
    elif model_name == "catboost":
        if use_class_weights:
            model_config['auto_class_weights'] = 'Balanced'
        return CatBoostClassifier(**model_config)
    
    elif model_name == "random_forest":
        if use_class_weights:
            model_config['class_weight'] = 'balanced'
        return RandomForestClassifier(**model_config)
    
    elif model_name == "gradient_boosting":
        # Gradient Boosting doesn't have class_weight parameter
        return GradientBoostingClassifier(**model_config)
    
    elif model_name == "logistic_regression":
        if use_class_weights:
            model_config['class_weight'] = 'balanced'
        return LogisticRegression(**model_config)
    
    else:
        raise ValueError(f"Unknown model: {model_name}")


def create_model_pipeline(model_name: str, use_smote: bool = True, use_class_weights: bool = True) -> ImbPipeline:
    """
    Create full pipeline with preprocessing and model.
    
    Args:
        model_name: Name of the model
        use_smote: Whether to use SMOTE
        use_class_weights: Whether to use class weights
        
    Returns:
        Pipeline with preprocessing and model
    """
    preprocessor = create_preprocessing_pipeline(use_smote=use_smote)
    model = get_model(model_name, use_class_weights=use_class_weights)
    
    # Create pipeline
    pipeline = ImbPipeline(steps=[
        ('feature_engineer', preprocessor.named_steps['feature_engineer']),
        ('preprocessor', preprocessor.named_steps['preprocessor']),
    ])
    
    if use_smote:
        pipeline.steps.append(('smote', preprocessor.named_steps['smote']))
    
    pipeline.steps.append(('model', model))
    
    return pipeline


def train_model(
    pipeline: ImbPipeline,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame = None,
    y_val: pd.Series = None
) -> ImbPipeline:
    """
    Train model pipeline.
    
    Args:
        pipeline: Model pipeline
        X_train: Training features
        y_train: Training target
        X_val: Validation features (optional, for early stopping)
        y_val: Validation target (optional, for early stopping)
        
    Returns:
        Fitted pipeline
    """
    model = pipeline.named_steps['model']
    model_name = type(model).__name__
    
    print(f"\nTraining {model_name}...")
    
    # Special handling for XGBoost with early stopping
    if isinstance(model, XGBClassifier) and X_val is not None:
        # Fit preprocessing steps first
        pipeline_without_model = ImbPipeline(steps=pipeline.steps[:-1])
        X_train_processed = pipeline_without_model.fit_transform(X_train, y_train)
        X_val_processed = pipeline_without_model.transform(X_val)
        
        # Calculate scale_pos_weight for XGBoost
        scale_pos_weight = (y_train == 0).sum() / (y_train == 1).sum()
        model.set_params(scale_pos_weight=scale_pos_weight)
        
        # Train with early stopping
        model.fit(
            X_train_processed, y_train,
            eval_set=[(X_val_processed, y_val)],
            verbose=False
        )
        
        # Reconstruct full pipeline
        pipeline.steps[-1] = ('model', model)
    
    # Special handling for LightGBM with early stopping
    elif isinstance(model, LGBMClassifier) and X_val is not None:
        pipeline_without_model = ImbPipeline(steps=pipeline.steps[:-1])
        X_train_processed = pipeline_without_model.fit_transform(X_train, y_train)
        X_val_processed = pipeline_without_model.transform(X_val)
        
        model.fit(
            X_train_processed, y_train,
            eval_set=[(X_val_processed, y_val)],
            callbacks=[
                # LGBMClassifier uses callbacks for early stopping
            ]
        )
        
        pipeline.steps[-1] = ('model', model)
    
    # Standard training for other models
    else:
        pipeline.fit(X_train, y_train)
    
    print(f"{model_name} training complete!")
    
    return pipeline


def evaluate_model(
    pipeline: ImbPipeline,
    X: pd.DataFrame,
    y: pd.Series,
    threshold: float = 0.5
) -> Dict[str, float]:
    """
    Evaluate model performance.
    
    Args:
        pipeline: Fitted model pipeline
        X: Features
        y: True labels
        threshold: Classification threshold
        
    Returns:
        Dictionary of metrics
    """
    # Get predictions
    y_proba = pipeline.predict_proba(X)[:, 1]
    y_pred = (y_proba >= threshold).astype(int)
    
    # Calculate metrics
    metrics = {
        'roc_auc': roc_auc_score(y, y_proba),
        'precision': precision_score(y, y_pred, zero_division=0),
        'recall': recall_score(y, y_pred, zero_division=0),
        'f1': f1_score(y, y_pred, zero_division=0),
        'threshold': threshold
    }
    
    # Confusion matrix
    tn, fp, fn, tp = confusion_matrix(y, y_pred).ravel()
    metrics.update({
        'tn': int(tn),
        'fp': int(fp),
        'fn': int(fn),
        'tp': int(tp)
    })
    
    return metrics


def compare_models(
    models_dict: Dict[str, ImbPipeline],
    X_val: pd.DataFrame,
    y_val: pd.Series,
    threshold: float = 0.5
) -> pd.DataFrame:
    """
    Compare multiple models.
    
    Args:
        models_dict: Dictionary of {model_name: fitted_pipeline}
        X_val: Validation features
        y_val: Validation labels
        threshold: Classification threshold
        
    Returns:
        DataFrame with comparison metrics
    """
    results = []
    
    for model_name, pipeline in models_dict.items():
        metrics = evaluate_model(pipeline, X_val, y_val, threshold)
        metrics['model'] = model_name
        results.append(metrics)
    
    df_results = pd.DataFrame(results)
    df_results = df_results.sort_values('roc_auc', ascending=False)
    
    return df_results


def save_model(pipeline: ImbPipeline, filepath: str) -> None:
    """
    Save model pipeline to disk.
    
    Args:
        pipeline: Fitted pipeline
        filepath: Path to save model
    """
    joblib.dump(pipeline, filepath)
    print(f"Model saved to {filepath}")


def load_model(filepath: str) -> ImbPipeline:
    """
    Load model pipeline from disk.
    
    Args:
        filepath: Path to model file
        
    Returns:
        Loaded pipeline
    """
    pipeline = joblib.load(filepath)
    print(f"Model loaded from {filepath}")
    return pipeline


def save_metrics(metrics: Dict, filepath: str) -> None:
    """
    Save metrics to JSON file.
    
    Args:
        metrics: Dictionary of metrics
        filepath: Path to save metrics
    """
    # Convert numpy types to Python types for JSON serialization
    metrics_serializable = {}
    for key, value in metrics.items():
        if isinstance(value, (np.integer, np.floating)):
            metrics_serializable[key] = float(value)
        elif isinstance(value, dict):
            metrics_serializable[key] = {k: float(v) if isinstance(v, (np.integer, np.floating)) else v 
                                        for k, v in value.items()}
        else:
            metrics_serializable[key] = value
    
    with open(filepath, 'w') as f:
        json.dump(metrics_serializable, f, indent=2)
    
    print(f"Metrics saved to {filepath}")


def load_metrics(filepath: str) -> Dict:
    """
    Load metrics from JSON file.
    
    Args:
        filepath: Path to metrics file
        
    Returns:
        Dictionary of metrics
    """
    with open(filepath, 'r') as f:
        metrics = json.load(f)
    
    return metrics


if __name__ == "__main__":
    # Test model training
    from data_loader import load_splits, get_feature_target_split
    
    train, val, test = load_splits()
    X_train, y_train = get_feature_target_split(train)
    X_val, y_val = get_feature_target_split(val)
    
    # Train a simple model
    pipeline = create_model_pipeline("logistic_regression", use_smote=True)
    pipeline = train_model(pipeline, X_train, y_train, X_val, y_val)
    
    # Evaluate
    metrics = evaluate_model(pipeline, X_val, y_val)
    print(f"\nValidation Metrics:")
    for key, value in metrics.items():
        print(f"  {key}: {value}")
    
    print("\nModel training test complete!")
