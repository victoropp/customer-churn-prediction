"""Training script for customer churn prediction models."""
import sys
import argparse
import pandas as pd
import numpy as np
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

import config
from data_loader import load_raw_data, create_train_val_test_splits, save_splits, load_splits, get_feature_target_split
from modeling import (
    create_model_pipeline, train_model, evaluate_model, 
    compare_models, save_model, save_metrics
)
from cost_optimizer import CostOptimizer


def train_all_models(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    use_smote: bool = True,
    use_class_weights: bool = True
) -> dict:
    """
    Train all models and return fitted pipelines.
    
    Args:
        X_train: Training features
        y_train: Training target
        X_val: Validation features
        y_val: Validation target
        use_smote: Whether to use SMOTE
        use_class_weights: Whether to use class weights
        
    Returns:
        Dictionary of {model_name: fitted_pipeline}
    """
    model_names = [
        "lightgbm",
        "xgboost",
        "catboost",
        "random_forest",
        "gradient_boosting",
        "logistic_regression"
    ]
    
    trained_models = {}
    
    print(f"\n{'='*60}")
    print(f"TRAINING ALL MODELS")
    print(f"{'='*60}")
    print(f"Training set: {len(X_train)} samples")
    print(f"Validation set: {len(X_val)} samples")
    print(f"Use SMOTE: {use_smote}")
    print(f"Use class weights: {use_class_weights}")
    print(f"{'='*60}\n")
    
    for model_name in model_names:
        try:
            print(f"\n--- Training {model_name.upper()} ---")
            pipeline = create_model_pipeline(model_name, use_smote, use_class_weights)
            pipeline = train_model(pipeline, X_train, y_train, X_val, y_val)
            trained_models[model_name] = pipeline
            print(f"✓ {model_name.upper()} completed successfully")
        except Exception as e:
            print(f"✗ {model_name.upper()} failed: {str(e)}")
            continue
    
    print(f"\n{'='*60}")
    print(f"Training complete! {len(trained_models)}/{len(model_names)} models trained successfully")
    print(f"{'='*60}\n")
    
    return trained_models


def main(args):
    """Main training function."""
    
    # Create directories
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    config.SPLITS_DIR.mkdir(parents=True, exist_ok=True)
    
    # Load or create data splits
    if config.TRAIN_FILE.exists():
        print("Loading existing data splits...")
        train, val, test = load_splits()
    else:
        print("Creating new data splits...")
        df = load_raw_data()
        train, val, test = create_train_val_test_splits(df)
        save_splits(train, val, test)
    
    # Get features and target
    X_train, y_train = get_feature_target_split(train)
    X_val, y_val = get_feature_target_split(val)
    X_test, y_test = get_feature_target_split(test)
    
    # Train all models
    trained_models = train_all_models(
        X_train, y_train, X_val, y_val,
        use_smote=args.use_smote,
        use_class_weights=args.use_class_weights
    )
    
    if not trained_models:
        print("ERROR: No models were trained successfully!")
        return
    
    # Evaluate all models on validation set
    print(f"\n{'='*60}")
    print(f"EVALUATING MODELS ON VALIDATION SET")
    print(f"{'='*60}\n")
    
    all_metrics = {}
    
    for model_name, pipeline in trained_models.items():
        print(f"\nEvaluating {model_name.upper()}...")
        
        # Get predictions
        y_val_proba = pipeline.predict_proba(X_val)[:, 1]
        
        # Evaluate with default threshold
        metrics = evaluate_model(pipeline, X_val, y_val, threshold=0.5)
        
        # Store probabilities for cost optimization
        metrics['y_proba'] = y_val_proba.tolist()
        
        all_metrics[model_name] = metrics
        
        print(f"  ROC-AUC: {metrics['roc_auc']:.4f}")
        print(f"  Precision: {metrics['precision']:.4f}")
        print(f"  Recall: {metrics['recall']:.4f}")
        print(f"  F1-Score: {metrics['f1']:.4f}")
    
    # Create comparison DataFrame
    comparison_df = pd.DataFrame([
        {
            'model': name,
            'roc_auc': metrics['roc_auc'],
            'precision': metrics['precision'],
            'recall': metrics['recall'],
            'f1': metrics['f1']
        }
        for name, metrics in all_metrics.items()
    ]).sort_values('roc_auc', ascending=False)
    
    print(f"\n{'='*60}")
    print(f"MODEL COMPARISON (sorted by ROC-AUC)")
    print(f"{'='*60}")
    print(comparison_df.to_string(index=False))
    print(f"{'='*60}\n")
    
    # Cost optimization (if enabled)
    if args.use_cost_optimization:
        print(f"\n{'='*60}")
        print(f"COST OPTIMIZATION")
        print(f"{'='*60}\n")
        
        optimizer = CostOptimizer(fn_cost=args.fn_cost, fp_cost=args.fp_cost)
        
        # Optimize threshold for each model
        for model_name, pipeline in trained_models.items():
            print(f"\n--- Optimizing {model_name.upper()} ---")
            
            y_val_proba = pipeline.predict_proba(X_val)[:, 1]
            
            # Find optimal threshold
            optimal_threshold, optimal_metrics = optimizer.find_optimal_threshold(
                y_val.values, y_val_proba
            )
            
            # Store optimal threshold and cost
            all_metrics[model_name]['optimal_threshold'] = optimal_threshold
            all_metrics[model_name]['optimal_cost'] = optimal_metrics['cost']
            all_metrics[model_name]['optimal_precision'] = optimal_metrics['precision']
            all_metrics[model_name]['optimal_recall'] = optimal_metrics['recall']
            all_metrics[model_name]['optimal_f1'] = optimal_metrics['f1']
            
            # Compare with default threshold
            comparison = optimizer.compare_with_default(y_val.values, y_val_proba)
            all_metrics[model_name]['cost_reduction_pct'] = comparison['cost_reduction_pct']
        
        # Select best model based on lowest cost
        best_model_name = min(all_metrics.keys(), key=lambda k: all_metrics[k]['optimal_cost'])
        best_threshold = all_metrics[best_model_name]['optimal_threshold']
        
        print(f"\n{'='*60}")
        print(f"BEST MODEL SELECTION (based on lowest business cost)")
        print(f"{'='*60}")
        print(f"Best Model: {best_model_name.upper()}")
        print(f"Optimal Threshold: {best_threshold:.3f}")
        print(f"Optimal Cost: ${all_metrics[best_model_name]['optimal_cost']:.4f} per customer")
        print(f"{'='*60}\n")
    
    else:
        # Select best model based on ROC-AUC
        best_model_name = max(all_metrics.keys(), key=lambda k: all_metrics[k]['roc_auc'])
        best_threshold = 0.5
        
        print(f"\n{'='*60}")
        print(f"BEST MODEL SELECTION (based on ROC-AUC)")
        print(f"{'='*60}")
        print(f"Best Model: {best_model_name.upper()}")
        print(f"ROC-AUC: {all_metrics[best_model_name]['roc_auc']:.4f}")
        print(f"{'='*60}\n")
    
    # Save best model
    best_pipeline = trained_models[best_model_name]
    save_model(best_pipeline, config.BEST_MODEL_FILE)
    
    # Evaluate best model on test set
    print(f"\n{'='*60}")
    print(f"FINAL EVALUATION ON TEST SET")
    print(f"{'='*60}\n")
    
    test_metrics = evaluate_model(best_pipeline, X_test, y_test, threshold=best_threshold)
    
    print(f"Model: {best_model_name.upper()}")
    print(f"Threshold: {best_threshold:.3f}")
    print(f"ROC-AUC: {test_metrics['roc_auc']:.4f}")
    print(f"Precision: {test_metrics['precision']:.4f}")
    print(f"Recall: {test_metrics['recall']:.4f}")
    print(f"F1-Score: {test_metrics['f1']:.4f}")
    print(f"\nConfusion Matrix:")
    print(f"  TP: {test_metrics['tp']:4d} | FP: {test_metrics['fp']:4d}")
    print(f"  FN: {test_metrics['fn']:4d} | TN: {test_metrics['tn']:4d}")
    print(f"{'='*60}\n")
    
    # Save all metrics
    final_metrics = {
        'best_model': best_model_name,
        'best_threshold': best_threshold,
        'all_models': all_metrics,
        'test_metrics': test_metrics,
        'comparison': comparison_df.to_dict('records')
    }
    
    # Remove y_proba from saved metrics (too large)
    for model_name in all_metrics:
        if 'y_proba' in all_metrics[model_name]:
            del all_metrics[model_name]['y_proba']
    
    save_metrics(final_metrics, config.METRICS_FILE)
    
    # Save optimal threshold
    threshold_data = {
        'optimal_threshold': best_threshold,
        'model': best_model_name,
        'fn_cost': args.fn_cost if args.use_cost_optimization else None,
        'fp_cost': args.fp_cost if args.use_cost_optimization else None
    }
    save_metrics(threshold_data, config.THRESHOLD_FILE)
    
    print(f"\n{'='*60}")
    print(f"TRAINING COMPLETE!")
    print(f"{'='*60}")
    print(f"Best model saved to: {config.BEST_MODEL_FILE}")
    print(f"Metrics saved to: {config.METRICS_FILE}")
    print(f"Threshold saved to: {config.THRESHOLD_FILE}")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train customer churn prediction models")
    
    parser.add_argument(
        "--use-smote",
        action="store_true",
        default=True,
        help="Use SMOTE for handling class imbalance"
    )
    
    parser.add_argument(
        "--use-class-weights",
        action="store_true",
        default=True,
        help="Use class weights in models"
    )
    
    parser.add_argument(
        "--use-cost-optimization",
        action="store_true",
        default=True,
        help="Use cost-sensitive threshold optimization"
    )
    
    parser.add_argument(
        "--fn-cost",
        type=float,
        default=config.DEFAULT_FN_COST,
        help=f"Cost of False Negative (default: {config.DEFAULT_FN_COST})"
    )
    
    parser.add_argument(
        "--fp-cost",
        type=float,
        default=config.DEFAULT_FP_COST,
        help=f"Cost of False Positive (default: {config.DEFAULT_FP_COST})"
    )
    
    args = parser.parse_args()
    
    main(args)
