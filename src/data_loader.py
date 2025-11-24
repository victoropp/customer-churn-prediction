"""Data loading utilities for customer churn prediction."""
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from pathlib import Path
from typing import Tuple
import config


def load_raw_data(sheet_name: str = "E Comm") -> pd.DataFrame:
    """
    Load raw data from Excel file.
    
    Args:
        sheet_name: Name of the sheet to load
        
    Returns:
        DataFrame with raw customer data
    """
    print(f"Loading data from {config.DATASET_FILE}...")
    df = pd.read_excel(config.DATASET_FILE, sheet_name=sheet_name)
    print(f"Loaded {len(df)} rows and {len(df.columns)} columns")
    return df


def create_train_val_test_splits(
    df: pd.DataFrame,
    test_size: float = config.TEST_SIZE,
    val_size: float = config.VAL_SIZE,
    random_state: int = config.RANDOM_STATE
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Create stratified train/validation/test splits.
    
    Args:
        df: Input DataFrame
        test_size: Proportion of data for test set
        val_size: Proportion of remaining data for validation set
        random_state: Random seed for reproducibility
        
    Returns:
        Tuple of (train_df, val_df, test_df)
    """
    # First split: separate test set
    train_val, test = train_test_split(
        df,
        test_size=test_size,
        stratify=df[config.TARGET_COL],
        random_state=random_state
    )
    
    # Second split: separate validation from training
    val_size_adjusted = val_size / (1 - test_size)
    train, val = train_test_split(
        train_val,
        test_size=val_size_adjusted,
        stratify=train_val[config.TARGET_COL],
        random_state=random_state
    )
    
    print(f"\nData splits created:")
    print(f"  Train: {len(train)} samples ({len(train)/len(df)*100:.1f}%)")
    print(f"  Val:   {len(val)} samples ({len(val)/len(df)*100:.1f}%)")
    print(f"  Test:  {len(test)} samples ({len(test)/len(df)*100:.1f}%)")
    
    # Print churn distribution
    print(f"\nChurn distribution:")
    print(f"  Train: {train[config.TARGET_COL].value_counts(normalize=True).to_dict()}")
    print(f"  Val:   {val[config.TARGET_COL].value_counts(normalize=True).to_dict()}")
    print(f"  Test:  {test[config.TARGET_COL].value_counts(normalize=True).to_dict()}")
    
    return train, val, test


def save_splits(
    train: pd.DataFrame,
    val: pd.DataFrame,
    test: pd.DataFrame
) -> None:
    """
    Save train/val/test splits to CSV files.
    
    Args:
        train: Training DataFrame
        val: Validation DataFrame
        test: Test DataFrame
    """
    config.SPLITS_DIR.mkdir(parents=True, exist_ok=True)
    
    train.to_csv(config.TRAIN_FILE, index=False)
    val.to_csv(config.VAL_FILE, index=False)
    test.to_csv(config.TEST_FILE, index=False)
    
    print(f"\nSplits saved to {config.SPLITS_DIR}")


def load_splits() -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Load train/val/test splits from CSV files.
    
    Returns:
        Tuple of (train_df, val_df, test_df)
    """
    train = pd.read_csv(config.TRAIN_FILE)
    val = pd.read_csv(config.VAL_FILE)
    test = pd.read_csv(config.TEST_FILE)
    
    print(f"Loaded splits:")
    print(f"  Train: {len(train)} samples")
    print(f"  Val:   {len(val)} samples")
    print(f"  Test:  {len(test)} samples")
    
    return train, val, test


def get_feature_target_split(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Split DataFrame into features and target.
    
    Args:
        df: Input DataFrame
        
    Returns:
        Tuple of (X, y)
    """
    X = df.drop(columns=[config.TARGET_COL, config.ID_COL])
    y = df[config.TARGET_COL]
    return X, y


if __name__ == "__main__":
    # Load and split data
    df = load_raw_data()
    train, val, test = create_train_val_test_splits(df)
    save_splits(train, val, test)
    print("\nData loading and splitting complete!")
