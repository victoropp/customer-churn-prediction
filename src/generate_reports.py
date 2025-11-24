"""Generate reports and visualizations for customer churn prediction."""
import sys
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.graph_objects as go
import plotly.express as px
from sklearn.metrics import roc_curve, precision_recall_curve, confusion_matrix
from pathlib import Path
import json
import warnings
warnings.filterwarnings('ignore')

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

import config
from data_loader import load_splits, get_feature_target_split
from modeling import load_model, load_metrics


def create_confusion_matrix_plot(y_true, y_pred, save_path):
    """Create and save confusion matrix visualization."""
    cm = confusion_matrix(y_true, y_pred)
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False,
                xticklabels=['Retained', 'Churned'],
                yticklabels=['Retained', 'Churned'])
    plt.title('Confusion Matrix', fontsize=16, fontweight='bold')
    plt.ylabel('True Label', fontsize=12)
    plt.xlabel('Predicted Label', fontsize=12)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Confusion matrix saved to {save_path}")


def create_roc_curve_plot(models_dict, X_val, y_val, save_path):
    """Create and save ROC curve for all models."""
    plt.figure(figsize=(10, 8))
    
    for model_name, pipeline in models_dict.items():
        y_proba = pipeline.predict_proba(X_val)[:, 1]
        fpr, tpr, _ = roc_curve(y_val, y_proba)
        
        from sklearn.metrics import roc_auc_score
        auc = roc_auc_score(y_val, y_proba)
        
        plt.plot(fpr, tpr, label=f'{model_name.upper()} (AUC = {auc:.3f})', linewidth=2)
    
    plt.plot([0, 1], [0, 1], 'k--', label='Random Classifier', linewidth=1)
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate', fontsize=12)
    plt.ylabel('True Positive Rate', fontsize=12)
    plt.title('ROC Curves - Model Comparison', fontsize=16, fontweight='bold')
    plt.legend(loc='lower right', fontsize=10)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"ROC curve saved to {save_path}")


def create_precision_recall_curve_plot(models_dict, X_val, y_val, save_path):
    """Create and save Precision-Recall curve for all models."""
    plt.figure(figsize=(10, 8))
    
    for model_name, pipeline in models_dict.items():
        y_proba = pipeline.predict_proba(X_val)[:, 1]
        precision, recall, _ = precision_recall_curve(y_val, y_proba)
        
        plt.plot(recall, precision, label=f'{model_name.upper()}', linewidth=2)
    
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('Recall', fontsize=12)
    plt.ylabel('Precision', fontsize=12)
    plt.title('Precision-Recall Curves - Model Comparison', fontsize=16, fontweight='bold')
    plt.legend(loc='best', fontsize=10)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Precision-Recall curve saved to {save_path}")


def create_feature_importance_plot(pipeline, feature_names, save_path, top_n=20):
    """Create and save feature importance visualization."""
    model = pipeline.named_steps['model']
    
    # Get feature importances
    if hasattr(model, 'feature_importances_'):
        importances = model.feature_importances_
    elif hasattr(model, 'coef_'):
        importances = np.abs(model.coef_[0])
    else:
        print("Model does not have feature importances")
        return
    
    # Create DataFrame
    feature_imp = pd.DataFrame({
        'feature': feature_names[:len(importances)],
        'importance': importances
    }).sort_values('importance', ascending=False).head(top_n)
    
    # Plot
    plt.figure(figsize=(10, 8))
    sns.barplot(data=feature_imp, y='feature', x='importance', palette='viridis')
    plt.title(f'Top {top_n} Feature Importances', fontsize=16, fontweight='bold')
    plt.xlabel('Importance', fontsize=12)
    plt.ylabel('Feature', fontsize=12)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Feature importance plot saved to {save_path}")
    
    # Save to CSV
    csv_path = save_path.replace('.png', '.csv')
    feature_imp.to_csv(csv_path, index=False)
    print(f"Feature importance data saved to {csv_path}")


def create_threshold_optimization_plot(metrics_file, save_path):
    """Create threshold optimization visualization."""
    # This would require storing threshold metrics during training
    # For now, create a placeholder
    print("Threshold optimization plot - to be implemented with stored threshold metrics")


def create_model_comparison_plot(metrics, save_path):
    """Create model comparison bar chart."""
    comparison_data = metrics['comparison']
    df = pd.DataFrame(comparison_data)
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    metrics_to_plot = ['roc_auc', 'precision', 'recall', 'f1']
    titles = ['ROC-AUC', 'Precision', 'Recall', 'F1-Score']
    
    for idx, (metric, title) in enumerate(zip(metrics_to_plot, titles)):
        ax = axes[idx // 2, idx % 2]
        df_sorted = df.sort_values(metric, ascending=True)
        ax.barh(df_sorted['model'], df_sorted[metric], color='steelblue')
        ax.set_xlabel(title, fontsize=11)
        ax.set_title(f'{title} Comparison', fontsize=12, fontweight='bold')
        ax.set_xlim([0, 1])
        
        # Add value labels
        for i, v in enumerate(df_sorted[metric]):
            ax.text(v + 0.01, i, f'{v:.3f}', va='center', fontsize=9)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Model comparison plot saved to {save_path}")


def main():
    """Generate all reports and visualizations."""
    print("\n" + "="*60)
    print("GENERATING REPORTS AND VISUALIZATIONS")
    print("="*60 + "\n")
    
    # Create reports directory
    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    
    # Load data
    print("Loading data...")
    train, val, test = load_splits()
    X_val, y_val = get_feature_target_split(val)
    X_test, y_test = get_feature_target_split(test)
    
    # Load best model
    print("Loading best model...")
    best_pipeline = load_model(config.BEST_MODEL_FILE)
    
    # Load metrics
    print("Loading metrics...")
    metrics = load_metrics(config.METRICS_FILE)
    threshold_data = load_metrics(config.THRESHOLD_FILE)
    
    best_threshold = threshold_data['optimal_threshold']
    
    # Generate predictions
    print("Generating predictions...")
    y_test_proba = best_pipeline.predict_proba(X_test)[:, 1]
    y_test_pred = (y_test_proba >= best_threshold).astype(int)
    
    # Create visualizations
    print("\nCreating visualizations...")
    
    # 1. Confusion Matrix
    create_confusion_matrix_plot(
        y_test, y_test_pred,
        config.REPORTS_DIR / "confusion_matrix.png"
    )
    
    # 2. Model Comparison
    create_model_comparison_plot(
        metrics,
        config.REPORTS_DIR / "model_comparison.png"
    )
    
    # 3. Feature Importance (approximate - need to get feature names)
    try:
        # Get feature names from preprocessing
        from preprocessing import get_feature_names
        feature_names = get_feature_names(best_pipeline, X_test)
        
        create_feature_importance_plot(
            best_pipeline,
            feature_names,
            config.REPORTS_DIR / "feature_importance.png"
        )
    except Exception as e:
        print(f"Could not create feature importance plot: {e}")
    
    print("\n" + "="*60)
    print("REPORT GENERATION COMPLETE!")
    print("="*60)
    print(f"Reports saved to: {config.REPORTS_DIR}")
    print("="*60 + "\n")


if __name__ == "__main__":
    main()
