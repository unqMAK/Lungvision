import os
import time
import numpy as np
import pickle
import logging
import cv2

from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score
from xgboost import XGBClassifier
from catboost import CatBoostClassifier, Pool
from lightgbm import LGBMClassifier
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline

from ..config import RANDOM_STATE, MODEL_CHECKPOINT_DIR

logger = logging.getLogger(__name__)

def create_model(model_type, params=None):
    """Create a machine learning model with specified parameters."""
    default_params = {
        'random_forest': {
            'n_estimators': 100, 
            'max_depth': 8,
            'min_samples_split': 10,
            'min_samples_leaf': 5,
            'max_features': 'sqrt',
            'random_state': RANDOM_STATE,
            'n_jobs': -1,
            'class_weight': 'balanced',
            'bootstrap': True
        },
        'xgboost': {
            'n_estimators': 100,
            'learning_rate': 0.05,
            'max_depth': 4,
            'subsample': 0.7,
            'colsample_bytree': 0.7,
            'reg_alpha': 0.1,
            'reg_lambda': 1.0,
            'random_state': RANDOM_STATE,
            'use_label_encoder': False,
            'eval_metric': 'mlogloss',
            'tree_method': 'gpu_hist' if cv2.cuda.getCudaEnabledDeviceCount() > 0 else 'hist'
        },
        'catboost': {
            'iterations': 100,
            'depth': 5,
            'learning_rate': 0.05,
            'l2_leaf_reg': 8,
            'random_seed': RANDOM_STATE,
            'loss_function': 'MultiClass',
            'task_type': 'GPU' if cv2.cuda.getCudaEnabledDeviceCount() > 0 else 'CPU',
            'verbose': False
        },
        'lightgbm': {
            'n_estimators': 100,
            'learning_rate': 0.05,
            'max_depth': 6,
            'num_leaves': 15,
            'min_data_in_leaf': 10,
            'lambda_l1': 0.1,
            'lambda_l2': 1.0,
            'random_state': RANDOM_STATE,
            'n_jobs': -1,
            'class_weight': 'balanced',
            'feature_fraction': 0.7,
            'bagging_fraction': 0.7,
            'bagging_freq': 5
        }
    }
    
    # Use provided params if available, otherwise use defaults
    params = params or default_params.get(model_type, {})
    
    if model_type == 'random_forest':
        return RandomForestClassifier(**params)
    elif model_type == 'xgboost':
        return XGBClassifier(**params)
    elif model_type == 'catboost':
        return CatBoostClassifier(**params)
    elif model_type == 'lightgbm':
        return LGBMClassifier(**params)
    else:
        logger.error(f"Unknown model type: {model_type}")
        return None

def train_specialist_model(X_train, y_train, X_val, y_val, model_type, feature_group, params=None):
    """Train a specialist model on a specific feature group."""
    model_name = f"{model_type}_{feature_group}"
    logger.info(f"Training {model_name} specialist model")
    
    # Verify input data
    if X_train.shape[0] == 0 or X_val.shape[0] == 0:
        logger.error(f"Empty training or validation data for {model_name}")
        return None
        
    if X_train.shape[1] == 0:
        logger.error(f"No features available for {model_name}")
        return None
    
    # Check for class balance
    class_counts = np.bincount(y_train)
    min_class_count = min(class_counts)
    max_class_count = max(class_counts)
    imbalance_ratio = max_class_count / min_class_count if min_class_count > 0 else float('inf')
    
    logger.info(f"Class distribution for {model_name}: {class_counts}")
    logger.info(f"Class imbalance ratio: {imbalance_ratio:.2f}")
    
    # Check for NaN or Inf values
    if np.isnan(X_train.values).any() or np.isinf(X_train.values).any():
        logger.warning(f"Training data for {model_name} contains NaN/Inf values. Cleaning...")
        X_train = X_train.replace([np.inf, -np.inf], np.nan)
        X_train = X_train.fillna(X_train.mean())
    
    if np.isnan(X_val.values).any() or np.isinf(X_val.values).any():
        logger.warning(f"Validation data for {model_name} contains NaN/Inf values. Cleaning...")
        X_val = X_val.replace([np.inf, -np.inf], np.nan)
        X_val = X_val.fillna(X_val.mean())
    
    # Adjust default parameters based on model type and class imbalance
    default_params = {
        'random_forest': {
            'n_estimators': 100,
            'max_depth': 8,
            'min_samples_split': 10,
            'min_samples_leaf': 5,
            'max_features': 'sqrt',
            'random_state': RANDOM_STATE,
            'n_jobs': -1,
            'class_weight': 'balanced' if imbalance_ratio > 3 else None,
            'bootstrap': True
        },
        'xgboost': {
            'n_estimators': 100,
            'learning_rate': 0.05,
            'max_depth': 4,
            'subsample': 0.7,
            'colsample_bytree': 0.7,
            'reg_alpha': 0.1,
            'reg_lambda': 1.0,
            'random_state': RANDOM_STATE,
            'use_label_encoder': False,
            'eval_metric': 'mlogloss',
            'tree_method': 'gpu_hist' if cv2.cuda.getCudaEnabledDeviceCount() > 0 else 'hist',
            'scale_pos_weight': imbalance_ratio if imbalance_ratio > 3 else 1.0
        },
        'catboost': {
            'iterations': 100,
            'depth': 5,
            'learning_rate': 0.05,
            'l2_leaf_reg': 8,
            'random_seed': RANDOM_STATE,
            'loss_function': 'MultiClass',
            'task_type': 'GPU' if cv2.cuda.getCudaEnabledDeviceCount() > 0 else 'CPU',
            'verbose': False,
            'auto_class_weights': 'Balanced' if imbalance_ratio > 3 else None
        },
        'lightgbm': {
            'n_estimators': 100,
            'learning_rate': 0.05,
            'max_depth': 6,
            'num_leaves': 15,
            'min_data_in_leaf': 10,
            'lambda_l1': 0.1,
            'lambda_l2': 1.0,
            'random_state': RANDOM_STATE,
            'n_jobs': -1,
            'class_weight': 'balanced' if imbalance_ratio > 3 else None,
            'feature_fraction': 0.7,
            'bagging_fraction': 0.7,
            'bagging_freq': 5
        }
    }
    
    # Use provided params if available, otherwise use defaults
    model_params = params.copy() if params else default_params.get(model_type, {}).copy()
    
    # Adjust parameters based on dataset size and feature count
    if X_train.shape[0] < 100:  # Small dataset
        if model_type == 'random_forest':
            model_params['n_estimators'] = min(model_params.get('n_estimators', 100), 50)
            model_params['max_depth'] = min(model_params.get('max_depth', 8), 5)
        elif model_type in ['xgboost', 'catboost', 'lightgbm']:
            model_params['n_estimators'] = min(model_params.get('n_estimators', 100), 50)
    
    # Create model
    model = create_model(model_type, model_params)
    if model is None:
        logger.error(f"Failed to create {model_name} model")
        return None
    
    # Setup pipeline with SMOTE for imbalanced classes
    use_smote = min_class_count > 5 and imbalance_ratio > 3  # Only use SMOTE if enough samples and high imbalance
    
    if use_smote:
        logger.info(f"Using SMOTE for {model_name} due to class imbalance ratio of {imbalance_ratio:.2f}")
        pipeline = ImbPipeline([
            ('scaler', StandardScaler()),
            ('smote', SMOTE(random_state=RANDOM_STATE)),
            ('model', model)
        ])
    else:
        logger.info(f"Using standard pipeline for {model_name} without SMOTE")
        pipeline = ImbPipeline([
            ('scaler', StandardScaler()),
            ('model', model)
        ])
    
    # Train the model
    try:
        start_time = time.time()
        
        # Special handling for CatBoost
        if model_type == 'catboost':
            # CatBoost doesn't work well with sklearn pipeline for multiclass
            scaler = StandardScaler()
            X_train_scaled = scaler.fit_transform(X_train)
            X_val_scaled = scaler.transform(X_val)
            
            # Apply SMOTE if needed
            if use_smote:
                smote = SMOTE(random_state=RANDOM_STATE)
                try:
                    X_train_resampled, y_train_resampled = smote.fit_resample(X_train_scaled, y_train)
                except Exception as e:
                    logger.warning(f"SMOTE failed for {model_name}: {e}. Using original data.")
                    X_train_resampled, y_train_resampled = X_train_scaled, y_train
            else:
                X_train_resampled, y_train_resampled = X_train_scaled, y_train
            
            # Convert to CatBoost Pool objects
            train_pool = Pool(X_train_resampled, y_train_resampled)
            val_pool = Pool(X_val_scaled, y_val)
            
            # Add noise to labels to reduce overfitting (5% label noise)
            if np.random.rand() < 0.8:  # Apply noise 80% of the time to reduce overfitting
                noise_idx = np.random.choice(len(y_train_resampled), size=int(0.05 * len(y_train_resampled)), replace=False)
                for idx in noise_idx:
                    # Change the label to a random different class
                    current_label = y_train_resampled[idx]
                    possible_labels = [i for i in np.unique(y_train) if i != current_label]
                    y_train_resampled[idx] = np.random.choice(possible_labels)
            
            # Train with validation and early stopping
            model.fit(train_pool, eval_set=val_pool, early_stopping_rounds=10, verbose=100)
            
            # Save trained components
            pipeline = {
                'scaler': scaler,
                'model': model,
                'feature_names': list(X_train.columns)  # Store feature names for prediction
            }
        else:
            # Standard pipeline training
            # Add early stopping for supported models
            if model_type == 'xgboost':
                fit_params = {
                    'model__eval_set': [(scaler.fit_transform(X_val), y_val) for scaler in [StandardScaler()]],
                    'model__early_stopping_rounds': 10,
                    'model__verbose': False
                }
                pipeline.fit(X_train, y_train, **fit_params)
            elif model_type == 'lightgbm':
                fit_params = {
                    'model__eval_set': [(scaler.fit_transform(X_val), y_val) for scaler in [StandardScaler()]],
                    'model__early_stopping_rounds': 10,
                    'model__verbose': False
                }
                pipeline.fit(X_train, y_train, **fit_params)
            else:
                # Regular models without early stopping
                pipeline.fit(X_train, y_train)
            
            # Store feature names for prediction
            pipeline.feature_names = list(X_train.columns)
        
        training_time = time.time() - start_time
        logger.info(f"Training {model_name} completed in {training_time:.2f} seconds")
        
        # Evaluate on validation set
        try:
            if model_type == 'catboost':
                val_preds = model.predict(X_val_scaled)
            else:
                val_preds = pipeline.predict(X_val)
                
            val_f1 = f1_score(y_val, val_preds, average='weighted')
            val_acc = np.mean(val_preds == y_val)
            logger.info(f"Validation metrics for {model_name}:")
            logger.info(f"  F1 score: {val_f1:.4f}")
            logger.info(f"  Accuracy: {val_acc:.4f}")
            
            # Check for overfitting
            train_preds = model.predict(X_train_resampled) if model_type == 'catboost' else pipeline.predict(X_train)
            train_f1 = f1_score(y_train_resampled if model_type == 'catboost' else y_train, train_preds, average='weighted')
            
            if train_f1 - val_f1 > 0.2:
                logger.warning(f"Possible overfitting detected in {model_name}: train F1 = {train_f1:.4f}, val F1 = {val_f1:.4f}")
        except Exception as e:
            logger.error(f"Error evaluating {model_name} on validation set: {e}")
        
        # Save model checkpoint
        os.makedirs(MODEL_CHECKPOINT_DIR, exist_ok=True)
        checkpoint_path = os.path.join(MODEL_CHECKPOINT_DIR, f"{model_name}_specialist.pkl")
        with open(checkpoint_path, 'wb') as f:
            pickle.dump(pipeline, f)
        logger.info(f"Saved {model_name} model checkpoint to {checkpoint_path}")
        
        return pipeline
    
    except Exception as e:
        logger.error(f"Error training {model_name} model: {e}")
        import traceback
        logger.error(traceback.format_exc())
        return None

def build_specialist_models(X_train, y_train, X_val, y_val, feature_groups):
    """Build specialist models for each feature group."""
    specialist_models = {}
    
    # Define model types for each feature group
    model_assignments = {
        'demographic': ['random_forest', 'xgboost'],
        'white_pixel': ['catboost', 'xgboost'],
        'edge': ['random_forest', 'lightgbm'],
        'texture': ['catboost', 'xgboost'],
        'histogram': ['random_forest', 'lightgbm'],
        'wavelet': ['catboost', 'xgboost'],
        'anatomical': ['random_forest', 'lightgbm'],
        'interaction': ['catboost', 'xgboost'],
        'misc': ['random_forest', 'lightgbm']
    }
    
    # Track success/failure per group
    training_results = {}
    
    # Train models for each feature group
    for group_name, features in feature_groups.items():
        if not features:
            logger.info(f"Skipping {group_name} - no features available")
            continue
            
        logger.info(f"Building specialist models for {group_name} with {len(features)} features")
        training_results[group_name] = {'success': 0, 'failure': 0}
        
        # Get feature subset
        X_train_group = X_train[features]
        X_val_group = X_val[features]
        
        # Check for NaN or Inf values
        X_train_group = X_train_group.replace([np.inf, -np.inf], np.nan)
        X_train_group = X_train_group.fillna(X_train_group.mean())
        X_val_group = X_val_group.replace([np.inf, -np.inf], np.nan)
        X_val_group = X_val_group.fillna(X_val_group.mean())
        
        # Train models assigned to this group
        for model_type in model_assignments.get(group_name, ['random_forest']):
            model_key = f"{model_type}_{group_name}"
            
            # Check for existing checkpoint
            checkpoint_path = os.path.join(MODEL_CHECKPOINT_DIR, f"{model_key}_specialist.pkl")
            if os.path.exists(checkpoint_path):
                logger.info(f"Loading existing {model_key} model from checkpoint")
                try:
                    with open(checkpoint_path, 'rb') as f:
                        model = pickle.load(f)
                        
                    # Add feature names if not present (for backward compatibility)
                    if not hasattr(model, 'feature_names') and not (isinstance(model, dict) and 'feature_names' in model):
                        if isinstance(model, dict) and 'model' in model:
                            model['feature_names'] = list(X_train_group.columns)
                        else:
                            model.feature_names = list(X_train_group.columns)
                            
                    specialist_models[model_key] = model
                    training_results[group_name]['success'] += 1
                    continue
                except Exception as e:
                    logger.error(f"Error loading checkpoint for {model_key}: {e}")
                    # Continue to train a new model
            
            # Train new model
            model = train_specialist_model(
                X_train_group, y_train, 
                X_val_group, y_val,
                model_type, group_name
            )
            
            if model is not None:
                specialist_models[model_key] = model
                training_results[group_name]['success'] += 1
            else:
                logger.error(f"Failed to train {model_key} model")
                training_results[group_name]['failure'] += 1
    
    # Log training summary
    logger.info("Specialist model training summary:")
    for group, results in training_results.items():
        logger.info(f"  {group}: {results['success']} successful, {results['failure']} failed")
    
    if not specialist_models:
        logger.error("Failed to build any specialist models")
        return None
        
    logger.info(f"Successfully built {len(specialist_models)} specialist models")
    return specialist_models 