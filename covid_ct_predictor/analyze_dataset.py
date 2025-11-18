#!/usr/bin/env python
"""
Command-line script to analyze the COVID CT dataset for class imbalance and verify
proper stratification in train/test splits.
"""

import os
import sys
import logging
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split

# Add parent directory to path to allow imports when run directly
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

# Import config directly to avoid importing the entire package
from covid_ct_predictor.config import RESULTS_DIR, SEVERITY_MAPPING, REVERSE_SEVERITY_MAPPING, ALL_TRAINING_FEATURE_COLUMNS

def analyze_dataset_distribution():
    """
    Analyze the class distribution in the COVID CT dataset and verify proper stratification
    in train/test splits.
    """
    # Set up logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(os.path.join(RESULTS_DIR, "dataset_analysis.log")),
            logging.StreamHandler()
        ]
    )
    
    logging.info("Starting COVID CT dataset analysis")
    
    # Load the dataset
    dataset_path = os.path.join(RESULTS_DIR, "covid_ct_dataset.csv")
    if not os.path.exists(dataset_path):
        logging.error(f"Dataset not found at {dataset_path}")
        return
    
    df = pd.read_csv(dataset_path)
    logging.info(f"Loaded dataset with shape {df.shape}")
    
    # Check for class imbalance
    logging.info("\nClass Distribution (severity_class):")
    severity_counts = df['severity_class'].value_counts().sort_index()
    logging.info(str(severity_counts))
    
    # Calculate percentages
    severity_percentages = df['severity_class'].value_counts(normalize=True).sort_index() * 100
    logging.info("\nClass Distribution Percentages:")
    for severity_class, percentage in severity_percentages.items():
        severity_name = REVERSE_SEVERITY_MAPPING.get(int(severity_class), f"Unknown ({severity_class})")
        logging.info(f"{severity_name}: {percentage:.2f}%")
    
    # Visualize class distribution
    plt.figure(figsize=(10, 6))
    sns.countplot(x='severity_class', data=df, palette='viridis')
    plt.title('COVID-19 CT Severity Class Distribution')
    plt.xlabel('Severity Class')
    plt.ylabel('Count')
    plt.xticks(range(len(REVERSE_SEVERITY_MAPPING)), 
               [REVERSE_SEVERITY_MAPPING[i] for i in sorted(REVERSE_SEVERITY_MAPPING.keys())])
    plt.savefig(os.path.join(RESULTS_DIR, 'severity_class_distribution.png'))
    logging.info(f"Saved class distribution plot to {os.path.join(RESULTS_DIR, 'severity_class_distribution.png')}")
    
    # Test train/test split stratification
    feature_cols = [col for col in df.columns if col in ALL_TRAINING_FEATURE_COLUMNS]
    X = df[feature_cols]
    y = df['severity_class'].astype(int)
    
    # Create a completely held-out test set (20% of data) with stratification
    X_data, X_holdout, y_data, y_holdout = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # Perform train/val split on the remaining data with stratification
    X_train, X_val, y_train, y_val = train_test_split(
        X_data, y_data, test_size=0.25, random_state=42, stratify=y_data
    )
    
    # Verify stratification worked correctly
    logging.info("\nVerifying stratification in splits:")
    logging.info(f"Original distribution: {y.value_counts(normalize=True).sort_index() * 100}")
    logging.info(f"Training set distribution: {y_train.value_counts(normalize=True).sort_index() * 100}")
    logging.info(f"Validation set distribution: {y_val.value_counts(normalize=True).sort_index() * 100}")
    logging.info(f"Holdout test set distribution: {y_holdout.value_counts(normalize=True).sort_index() * 100}")
    
    # Calculate absolute differences in distribution percentages
    orig_dist = y.value_counts(normalize=True).sort_index()
    train_dist = y_train.value_counts(normalize=True).sort_index()
    val_dist = y_val.value_counts(normalize=True).sort_index()
    holdout_dist = y_holdout.value_counts(normalize=True).sort_index()
    
    train_diff = abs(orig_dist - train_dist).sum() * 100
    val_diff = abs(orig_dist - val_dist).sum() * 100
    holdout_diff = abs(orig_dist - holdout_dist).sum() * 100
    
    logging.info("\nDistribution difference from original (lower is better):")
    logging.info(f"Training set: {train_diff:.2f}%")
    logging.info(f"Validation set: {val_diff:.2f}%")
    logging.info(f"Holdout test set: {holdout_diff:.2f}%")
    
    # Visualize stratification results
    plt.figure(figsize=(12, 8))
    
    # Plot counts
    plt.subplot(2, 1, 1)
    width = 0.2
    x = np.arange(len(REVERSE_SEVERITY_MAPPING))
    
    plt.bar(x - 1.5*width, y_train.value_counts().sort_index(), width, label='Train')
    plt.bar(x - 0.5*width, y_val.value_counts().sort_index(), width, label='Validation')
    plt.bar(x + 0.5*width, y_holdout.value_counts().sort_index(), width, label='Test')
    plt.bar(x + 1.5*width, y.value_counts().sort_index(), width, label='Original', alpha=0.5)
    
    plt.title('COVID-19 CT Severity Class Distribution Across Splits (Counts)')
    plt.xlabel('Severity Class')
    plt.ylabel('Count')
    plt.xticks(x, [REVERSE_SEVERITY_MAPPING[i] for i in sorted(REVERSE_SEVERITY_MAPPING.keys())])
    plt.legend()
    
    # Plot percentages
    plt.subplot(2, 1, 2)
    plt.bar(x - 1.5*width, y_train.value_counts(normalize=True).sort_index() * 100, width, label='Train')
    plt.bar(x - 0.5*width, y_val.value_counts(normalize=True).sort_index() * 100, width, label='Validation')
    plt.bar(x + 0.5*width, y_holdout.value_counts(normalize=True).sort_index() * 100, width, label='Test')
    plt.bar(x + 1.5*width, y.value_counts(normalize=True).sort_index() * 100, width, label='Original', alpha=0.5)
    
    plt.title('COVID-19 CT Severity Class Distribution Across Splits (Percentages)')
    plt.xlabel('Severity Class')
    plt.ylabel('Percentage (%)')
    plt.xticks(x, [REVERSE_SEVERITY_MAPPING[i] for i in sorted(REVERSE_SEVERITY_MAPPING.keys())])
    plt.legend()
    
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, 'stratification_verification.png'))
    logging.info(f"Saved stratification verification plot to {os.path.join(RESULTS_DIR, 'stratification_verification.png')}")
    
    logging.info("Analysis complete")

if __name__ == "__main__":
    analyze_dataset_distribution() 