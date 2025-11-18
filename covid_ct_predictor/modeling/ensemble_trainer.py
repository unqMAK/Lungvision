import os
import time
import numpy as np
import pandas as pd
import pickle
import logging
import shap

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.feature_selection import SelectFromModel
from sklearn.metrics import f1_score

from ..config import RANDOM_STATE, MODEL_CHECKPOINT_DIR
from .model_predictor import generate_meta_features, predict_with_voting

logger = logging.getLogger(__name__)

def train_stacking_model(specialist_models, X_train, y_train, X_val, y_val):
    """
    Train a stacking model using meta-features from specialist models.
    
    Args:
        specialist_models (dict): Dictionary of specialist models
        X_train (pd.DataFrame): Training features
        y_train (pd.Series): Training labels
        X_val (pd.DataFrame): Validation features
        y_val (pd.Series): Validation labels
        
    Returns:
        dict: Stacking model dictionary or None if training failed
    """
    logger.info("Training stacking ensemble model")
    
    # Generate meta-features for training and validation sets
    logger.info("Generating meta-features for training set")
    meta_train = generate_meta_features(specialist_models, X_train)
    
    if meta_train is None or meta_train.empty:
        logger.error("Failed to generate meta-features for training. Cannot train stacking model.")
        return None
    
    logger.info("Generating meta-features for validation set")
    meta_val = generate_meta_features(specialist_models, X_val)
    
    if meta_val is None or meta_val.empty:
        logger.error("Failed to generate meta-features for validation. Cannot train stacking model.")
        return None
    
    # Ensure the columns match between training and validation sets
    if set(meta_train.columns) != set(meta_val.columns):
        logger.warning("Meta-feature columns don't match between training and validation sets")
        
        # Get common columns
        common_cols = list(set(meta_train.columns).intersection(set(meta_val.columns)))
        
        if not common_cols:
            logger.error("No common meta-features between training and validation. Cannot train stacking model.")
            return None
        
        logger.info(f"Using {len(common_cols)} common meta-features for stacking")
        meta_train = meta_train[common_cols]
        meta_val = meta_val[common_cols]
    
    logger.info(f"Generated {meta_train.shape[1]} meta-features for stacking")
    
    # Check for NaN or infinite values
    if meta_train.isnull().any().any() or np.isinf(meta_train.values).any():
        logger.warning("Meta-features contain NaN or infinite values. Cleaning...")
        meta_train = meta_train.replace([np.inf, -np.inf], np.nan)
        meta_train = meta_train.fillna(0)  # Replace NaN with 0
    
    if meta_val.isnull().any().any() or np.isinf(meta_val.values).any():
        logger.warning("Validation meta-features contain NaN or infinite values. Cleaning...")
        meta_val = meta_val.replace([np.inf, -np.inf], np.nan)
        meta_val = meta_val.fillna(0)  # Replace NaN with 0
    
    # Create and train meta-learner
    try:
        logger.info("Creating and training meta-learner")
        
        # Use more regularized meta-learner to prevent overfitting
        meta_learner = LogisticRegression(
            C=0.5,
            max_iter=2000,
            multi_class='multinomial',
            class_weight='balanced',
            random_state=RANDOM_STATE,
            solver='saga',
            penalty='elasticnet',
            l1_ratio=0.5
        )
        
        # Feature selection to reduce overfitting
        logger.info("Performing feature selection for meta-features")
        selector = SelectFromModel(
            estimator=RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE),
            threshold='median'  # Use median importance as threshold
        )
        
        # Fit selector and transform data
        meta_train_selected = selector.fit_transform(meta_train, y_train)
        meta_val_selected = selector.transform(meta_val)
        
        logger.info(f"Selected {meta_train_selected.shape[1]} out of {meta_train.shape[1]} meta-features")
        
        # Randomly drop features to encourage more generalization
        selected_indices = None
        if meta_train_selected.shape[1] > 10:  # Only if we have enough features
            drop_fraction = 0.2  # Drop 20% of features randomly
            n_features = meta_train_selected.shape[1]
            n_drop = int(n_features * drop_fraction)
            
            if n_drop > 0:
                selected_indices = np.random.choice(
                    n_features, 
                    size=n_features-n_drop, 
                    replace=False
                )
                meta_train_selected = meta_train_selected[:, selected_indices]
                meta_val_selected = meta_val_selected[:, selected_indices]
                logger.info(f"Randomly dropped {n_drop} features, using {meta_train_selected.shape[1]} meta-features for final training")
        
        # Train meta-learner with progress tracking
        logger.info("Training meta-learner...")
        start_time = time.time()
        meta_learner.fit(meta_train_selected, y_train)
        training_time = time.time() - start_time
        logger.info(f"Meta-learner training completed in {training_time:.2f} seconds")
        
        # Evaluate on validation set
        val_preds = meta_learner.predict(meta_val_selected)
        val_score = f1_score(y_val, val_preds, average='weighted')
        
        logger.info(f"Stacking model validation F1 score: {val_score:.4f}")
        
        # Add noise to training samples to reduce overfitting
        noise_proba = 0.1  # Probability of applying noise
        if np.random.rand() < 0.8:  # 80% chance to apply noise
            noisy_train = meta_train_selected.copy()
            # Convert to numpy array to avoid pandas index issues
            noisy_labels = y_train.values.copy() if hasattr(y_train, 'values') else y_train.copy()
            
            # Add random noise to some samples - use indices that are guaranteed to be valid
            n_samples = len(noisy_labels)
            noise_count = int(noise_proba * n_samples)
            
            if noise_count > 0 and n_samples > 0:
                # Generate valid indices (guaranteed to be within array bounds)
                noise_indices = np.random.choice(n_samples, size=min(noise_count, n_samples), replace=False)
                
                # Change labels for noise_idx samples
                classes = np.unique(noisy_labels)
                if len(classes) > 1:  # Only change if we have multiple classes
                    for idx in noise_indices:
                        current_label = noisy_labels[idx]
                        possible_labels = [c for c in classes if c != current_label]
                        noisy_labels[idx] = np.random.choice(possible_labels)
                    
                    # Convert back to proper format if needed
                    if hasattr(y_train, 'values'):
                        noisy_labels = pd.Series(noisy_labels, index=y_train.index)
                    
                    # Train with noisy labels
                    meta_learner.fit(noisy_train, noisy_labels)
                    logger.info(f"Retrained meta-learner with {len(noise_indices)} noisy samples to reduce overfitting")
        
        # Save stacking model
        stacking_model = {
            'specialist_models': specialist_models,
            'meta_learner': meta_learner,
            'meta_feature_columns': list(meta_train.columns),
            'feature_selector': selector,
            'selected_indices': selected_indices
        }
        
        logger.info("Saving stacking ensemble model")
        os.makedirs(MODEL_CHECKPOINT_DIR, exist_ok=True)
        checkpoint_path = os.path.join(MODEL_CHECKPOINT_DIR, "stacking_ensemble.pkl")
        with open(checkpoint_path, 'wb') as f:
            pickle.dump(stacking_model, f)
        logger.info(f"Stacking model saved to {checkpoint_path}")
        
        return stacking_model
    
    except Exception as e:
        logger.error(f"Error training stacking model: {e}")
        import traceback
        logger.error(traceback.format_exc())
        return None

def calculate_shap_values(model, X_train, X_test, n_samples=100):
    """
    Calculate SHAP values for model interpretation.
    
    Args:
        model: Trained model (stacking or specialist)
        X_train (pd.DataFrame): Training data for SHAP explainer
        X_test (pd.DataFrame): Test data to explain
        n_samples (int): Number of samples to use
        
    Returns:
        dict: SHAP values and summary plot path
    """
    try:
        # Sample data to speed up SHAP calculation
        if len(X_train) > n_samples:
            X_sample = X_train.sample(n_samples, random_state=RANDOM_STATE)
        else:
            X_sample = X_train
        
        # For stacking model, analyze meta-learner
        if isinstance(model, dict) and 'meta_learner' in model:
            # Generate meta-features
            meta_features = generate_meta_features(model['specialist_models'], X_sample)
            meta_test = generate_meta_features(model['specialist_models'], X_test.iloc[:5])  # Just a few examples
            
            # Calculate SHAP values
            explainer = shap.LinearExplainer(model['meta_learner'], meta_features)
            shap_values = explainer.shap_values(meta_test)
            
            # Create result
            return {
                'values': shap_values,
                'feature_names': meta_features.columns,
                'model_type': 'stacking'
            }
        
        # For regular models with TreeExplainer support
        elif hasattr(model, 'predict'):
            explainer = shap.TreeExplainer(model)
            shap_values = explainer.shap_values(X_test.iloc[:100])  # Limit to 100 samples for speed
            
            return {
                'values': shap_values,
                'feature_names': X_test.columns,
                'model_type': 'tree'
            }
    
    except Exception as e:
        logger.error(f"Error calculating SHAP values: {e}")
        import traceback
        logger.error(traceback.format_exc())
        return None 