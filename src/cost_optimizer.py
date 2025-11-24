"""Cost-sensitive learning utilities for churn prediction."""
import numpy as np
from sklearn.metrics import confusion_matrix
from typing import Tuple, Dict
import config


class CostOptimizer:
    """
    Optimize classification threshold based on business costs.
    
    False Negative (FN): Predict no churn, but customer churns (miss a churner)
    False Positive (FP): Predict churn, but customer stays (false alarm)
    """
    
    def __init__(self, fn_cost: float = config.DEFAULT_FN_COST, fp_cost: float = config.DEFAULT_FP_COST):
        """
        Initialize cost optimizer.
        
        Args:
            fn_cost: Cost of False Negative (missing a churner)
            fp_cost: Cost of False Positive (false alarm)
        """
        self.fn_cost = fn_cost
        self.fp_cost = fp_cost
        self.optimal_threshold = 0.5
        self.threshold_metrics = {}
    
    def calculate_cost(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """
        Calculate total business cost.
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            
        Returns:
            Total cost
        """
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
        total_cost = (fn * self.fn_cost) + (fp * self.fp_cost)
        return total_cost
    
    def calculate_normalized_cost(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """
        Calculate normalized business cost (per sample).
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            
        Returns:
            Normalized cost
        """
        total_cost = self.calculate_cost(y_true, y_pred)
        return total_cost / len(y_true)
    
    def find_optimal_threshold(
        self,
        y_true: np.ndarray,
        y_proba: np.ndarray,
        thresholds: np.ndarray = None
    ) -> Tuple[float, Dict]:
        """
        Find optimal classification threshold that minimizes business cost.
        
        Args:
            y_true: True labels
            y_proba: Predicted probabilities for positive class
            thresholds: Array of thresholds to test (default: 0.1 to 0.9)
            
        Returns:
            Tuple of (optimal_threshold, metrics_dict)
        """
        if thresholds is None:
            thresholds = np.arange(0.1, 0.91, 0.01)
        
        costs = []
        metrics_list = []
        
        for threshold in thresholds:
            y_pred = (y_proba >= threshold).astype(int)
            
            # Calculate confusion matrix
            tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
            
            # Calculate metrics
            precision = tp / (tp + fp) if (tp + fp) > 0 else 0
            recall = tp / (tp + fn) if (tp + fn) > 0 else 0
            f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
            
            # Calculate cost
            cost = self.calculate_normalized_cost(y_true, y_pred)
            costs.append(cost)
            
            metrics_list.append({
                'threshold': threshold,
                'cost': cost,
                'precision': precision,
                'recall': recall,
                'f1': f1,
                'tp': int(tp),
                'fp': int(fp),
                'tn': int(tn),
                'fn': int(fn)
            })
        
        # Find threshold with minimum cost
        optimal_idx = np.argmin(costs)
        self.optimal_threshold = thresholds[optimal_idx]
        self.threshold_metrics = metrics_list
        
        optimal_metrics = metrics_list[optimal_idx]
        
        print(f"\n{'='*60}")
        print(f"COST OPTIMIZATION RESULTS")
        print(f"{'='*60}")
        print(f"FN Cost: ${self.fn_cost:.2f} | FP Cost: ${self.fp_cost:.2f}")
        print(f"\nOptimal Threshold: {self.optimal_threshold:.3f}")
        print(f"Minimum Cost: ${optimal_metrics['cost']:.4f} per customer")
        print(f"\nPerformance at Optimal Threshold:")
        print(f"  Precision: {optimal_metrics['precision']:.3f}")
        print(f"  Recall:    {optimal_metrics['recall']:.3f}")
        print(f"  F1-Score:  {optimal_metrics['f1']:.3f}")
        print(f"\nConfusion Matrix:")
        print(f"  TP: {optimal_metrics['tp']:4d} | FP: {optimal_metrics['fp']:4d}")
        print(f"  FN: {optimal_metrics['fn']:4d} | TN: {optimal_metrics['tn']:4d}")
        print(f"{'='*60}\n")
        
        return self.optimal_threshold, optimal_metrics
    
    def compare_with_default(
        self,
        y_true: np.ndarray,
        y_proba: np.ndarray,
        default_threshold: float = 0.5
    ) -> Dict:
        """
        Compare optimal threshold with default threshold.
        
        Args:
            y_true: True labels
            y_proba: Predicted probabilities
            default_threshold: Default threshold to compare against
            
        Returns:
            Dictionary with comparison metrics
        """
        # Predictions with default threshold
        y_pred_default = (y_proba >= default_threshold).astype(int)
        cost_default = self.calculate_normalized_cost(y_true, y_pred_default)
        
        # Predictions with optimal threshold
        y_pred_optimal = (y_proba >= self.optimal_threshold).astype(int)
        cost_optimal = self.calculate_normalized_cost(y_true, y_pred_optimal)
        
        # Calculate improvement
        cost_reduction = cost_default - cost_optimal
        cost_reduction_pct = (cost_reduction / cost_default) * 100
        
        comparison = {
            'default_threshold': default_threshold,
            'default_cost': cost_default,
            'optimal_threshold': self.optimal_threshold,
            'optimal_cost': cost_optimal,
            'cost_reduction': cost_reduction,
            'cost_reduction_pct': cost_reduction_pct
        }
        
        print(f"\n{'='*60}")
        print(f"THRESHOLD COMPARISON")
        print(f"{'='*60}")
        print(f"Default Threshold ({default_threshold:.2f}):")
        print(f"  Cost: ${cost_default:.4f} per customer")
        print(f"\nOptimal Threshold ({self.optimal_threshold:.3f}):")
        print(f"  Cost: ${cost_optimal:.4f} per customer")
        print(f"\nImprovement:")
        print(f"  Cost Reduction: ${cost_reduction:.4f} per customer ({cost_reduction_pct:.1f}%)")
        print(f"{'='*60}\n")
        
        return comparison
    
    def calculate_business_impact(
        self,
        y_true: np.ndarray,
        y_proba: np.ndarray,
        num_customers: int = None,
        avg_clv: float = config.AVG_CUSTOMER_LIFETIME_VALUE,
        retention_cost: float = config.RETENTION_INCENTIVE_COST
    ) -> Dict:
        """
        Calculate business impact of using the model.
        
        Args:
            y_true: True labels
            y_proba: Predicted probabilities
            num_customers: Total number of customers (default: len(y_true))
            avg_clv: Average customer lifetime value
            retention_cost: Cost of retention campaign per customer
            
        Returns:
            Dictionary with business impact metrics
        """
        if num_customers is None:
            num_customers = len(y_true)
        
        # Predictions with optimal threshold
        y_pred = (y_proba >= self.optimal_threshold).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
        
        # Calculate costs and savings
        churners_caught = tp
        churners_missed = fn
        false_alarms = fp
        
        # Assuming 50% retention success rate for caught churners
        retention_success_rate = 0.5
        customers_saved = churners_caught * retention_success_rate
        
        # Revenue saved from preventing churn
        revenue_saved = customers_saved * avg_clv
        
        # Cost of retention campaigns
        campaign_cost = (tp + fp) * retention_cost
        
        # Net benefit
        net_benefit = revenue_saved - campaign_cost
        
        # Revenue lost from missed churners
        revenue_lost = churners_missed * avg_clv
        
        impact = {
            'total_customers': num_customers,
            'churners_caught': int(churners_caught),
            'churners_missed': int(churners_missed),
            'false_alarms': int(false_alarms),
            'customers_saved': int(customers_saved),
            'revenue_saved': revenue_saved,
            'campaign_cost': campaign_cost,
            'net_benefit': net_benefit,
            'revenue_lost': revenue_lost,
            'roi': (net_benefit / campaign_cost * 100) if campaign_cost > 0 else 0
        }
        
        print(f"\n{'='*60}")
        print(f"BUSINESS IMPACT ANALYSIS")
        print(f"{'='*60}")
        print(f"Total Customers: {num_customers:,}")
        print(f"Average CLV: ${avg_clv:,.2f}")
        print(f"Retention Campaign Cost: ${retention_cost:.2f} per customer")
        print(f"\nModel Performance:")
        print(f"  Churners Caught: {churners_caught:,} (will receive retention offer)")
        print(f"  Churners Missed: {churners_missed:,} (will churn)")
        print(f"  False Alarms: {false_alarms:,} (unnecessary campaigns)")
        print(f"\nFinancial Impact:")
        print(f"  Customers Saved: {customers_saved:,.0f} (50% retention success rate)")
        print(f"  Revenue Saved: ${revenue_saved:,.2f}")
        print(f"  Campaign Cost: ${campaign_cost:,.2f}")
        print(f"  Net Benefit: ${net_benefit:,.2f}")
        print(f"  ROI: {impact['roi']:.1f}%")
        print(f"\nRevenue at Risk:")
        print(f"  Revenue Lost (missed churners): ${revenue_lost:,.2f}")
        print(f"{'='*60}\n")
        
        return impact


if __name__ == "__main__":
    # Test cost optimizer
    np.random.seed(42)
    y_true = np.random.binomial(1, 0.2, 1000)
    y_proba = np.random.beta(2, 5, 1000)
    
    optimizer = CostOptimizer(fn_cost=10.0, fp_cost=1.0)
    optimal_threshold, metrics = optimizer.find_optimal_threshold(y_true, y_proba)
    comparison = optimizer.compare_with_default(y_true, y_proba)
    impact = optimizer.calculate_business_impact(y_true, y_proba)
    
    print("Cost optimizer test complete!")
