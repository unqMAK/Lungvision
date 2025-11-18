#!/usr/bin/env python
"""
Standalone script to analyze the COVID CT dataset for class imbalance and verify
proper stratification in train/test splits.

This script creates a synthetic dataset for demonstration purposes if the real dataset
is not found.
"""

import os
import sys
import logging
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split

print("Starting COVID CT dataset analysis script...")

# Define constants
RESULTS_DIR = "results"
SEVERITY_MAPPING = {
    'normal': 0,
    'mild': 1,
    'moderate': 2,
    'severe': 3
}
REVERSE_SEVERITY_MAPPING = {v: k for k, v in SEVERITY_MAPPING.items()}

def create_synthetic_dataset(n_samples=500):
    """
    Create a synthetic dataset for demonstration purposes.
    
    Args:
        n_samples: Number of samples to generate
        
    Returns:
        DataFrame with synthetic data
    """
    np.random.seed(42)
    
    # Create an imbalanced class distribution
    class_probs = [0.4, 0.3, 0.2, 0.1]  # normal, mild, moderate, severe
    severity_classes = np.random.choice(
        list(range(len(class_probs))), 
        size=n_samples, 
        p=class_probs
    )
    
    # Create patient IDs
    patient_ids = [f"PATIENT_{i:04d}" for i in range(n_samples)]
    
    # Create severity labels
    severity_labels = [REVERSE_SEVERITY_MAPPING[cls] for cls in severity_classes]
    
    # Create synthetic features (20 features)
    n_features = 20
    features = np.random.randn(n_samples, n_features)
    
    # Make features correlate with class to some extent
    for i in range(n_samples):
        # Add class-specific signal
        features[i] += severity_classes[i] * np.random.randn(n_features) * 0.5
    
    # Create DataFrame
    df = pd.DataFrame(features, columns=[f"feature_{i}" for i in range(n_features)])
    df['patient_id'] = patient_ids
    df['severity'] = severity_labels
    df['severity_class'] = severity_classes
    
    print(f"Created synthetic dataset with {n_samples} samples and {n_features} features")
    print(f"Class distribution: {pd.Series(severity_classes).value_counts().sort_index().to_dict()}")
    
    return df

def analyze_dataset_distribution():
    """
    Analyze the class distribution in the COVID CT dataset and verify proper stratification
    in train/test splits.
    """
    # Set up logging
    os.makedirs(RESULTS_DIR, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(os.path.join(RESULTS_DIR, "dataset_analysis.log")),
            logging.StreamHandler()
        ]
    )
    
    logging.info("Starting COVID CT dataset analysis")
    
    # Try to load the dataset
    dataset_path = os.path.join(RESULTS_DIR, "covid_ct_dataset.csv")
    if not os.path.exists(dataset_path):
        logging.warning(f"Dataset not found at {dataset_path}. Creating synthetic dataset for demonstration.")
        df = create_synthetic_dataset(500)
        
        # Save synthetic dataset
        df.to_csv(os.path.join(RESULTS_DIR, "covid_ct_dataset_synthetic.csv"), index=False)
        logging.info(f"Saved synthetic dataset to {os.path.join(RESULTS_DIR, 'covid_ct_dataset_synthetic.csv')}")
    else:
        df = pd.read_csv(dataset_path)
        logging.info(f"Loaded dataset from {dataset_path} with shape {df.shape}")
    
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
    # Get feature columns (all except patient_id, severity, and severity_class)
    feature_cols = [col for col in df.columns if col not in ['patient_id', 'severity', 'severity_class']]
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
    
    # Print summary of results
    print("\n===== COVID CT Dataset Analysis Summary =====")
    print(f"Dataset shape: {df.shape}")
    print("\nClass Distribution:")
    for severity_class, count in severity_counts.items():
        severity_name = REVERSE_SEVERITY_MAPPING.get(int(severity_class), f"Unknown ({severity_class})")
        percentage = severity_percentages[severity_class]
        print(f"  {severity_name}: {count} samples ({percentage:.2f}%)")
    
    print("\nStratification Verification:")
    print(f"  Training set: {train_diff:.2f}% difference from original")
    print(f"  Validation set: {val_diff:.2f}% difference from original")
    print(f"  Holdout test set: {holdout_diff:.2f}% difference from original")
    
    # Demonstrate the importance of stratification
    print("\n===== Demonstrating Importance of Stratification =====")
    
    # Split without stratification
    X_data_ns, X_holdout_ns, y_data_ns, y_holdout_ns = train_test_split(
        X, y, test_size=0.2, random_state=42  # No stratify parameter
    )
    
    X_train_ns, X_val_ns, y_train_ns, y_val_ns = train_test_split(
        X_data_ns, y_data_ns, test_size=0.25, random_state=42  # No stratify parameter
    )
    
    # Calculate differences without stratification
    train_dist_ns = y_train_ns.value_counts(normalize=True).sort_index()
    val_dist_ns = y_val_ns.value_counts(normalize=True).sort_index()
    holdout_dist_ns = y_holdout_ns.value_counts(normalize=True).sort_index()
    
    train_diff_ns = abs(orig_dist - train_dist_ns).sum() * 100
    val_diff_ns = abs(orig_dist - val_dist_ns).sum() * 100
    holdout_diff_ns = abs(orig_dist - holdout_dist_ns).sum() * 100
    
    print("\nWithout Stratification - Distribution Difference from Original:")
    print(f"  Training set: {train_diff_ns:.2f}% difference from original")
    print(f"  Validation set: {val_diff_ns:.2f}% difference from original")
    print(f"  Holdout test set: {holdout_diff_ns:.2f}% difference from original")
    
    print("\nImprovement with Stratification:")
    print(f"  Training set: {train_diff_ns - train_diff:.2f}% improvement")
    print(f"  Validation set: {val_diff_ns - val_diff:.2f}% improvement")
    print(f"  Holdout test set: {holdout_diff_ns - holdout_diff:.2f}% improvement")
    
    logging.info("Analysis complete")

if __name__ == "__main__":
    analyze_dataset_distribution() 