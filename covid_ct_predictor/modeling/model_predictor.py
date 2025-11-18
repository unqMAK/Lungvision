import numpy as np
import pandas as pd
import logging

logger = logging.getLogger(__name__)

def align_features_for_prediction(X, required_features):
    """
    Align DataFrame columns to match the features required by the model.
    This is critical to fix feature name mismatches during prediction.
    
    Args:
        X (pd.DataFrame): Input features DataFrame
        required_features (list): List of feature names required by model
        
    Returns:
        pd.DataFrame: Aligned DataFrame with all required features
    """
    # Convert to DataFrame if numpy array
    if isinstance(X, np.ndarray):
        X = pd.DataFrame(X)
    
    # Check if X already has column names
    if not isinstance(X, pd.DataFrame) or X.columns.empty:
        logger.warning("Input X doesn't have column names, cannot align features")
        return X
        
    # Get current feature names
    current_features = list(X.columns)
    
    # Check for missing features (in required but not in current)
    missing_features = set(required_features) - set(current_features)
    if missing_features:
        logger.warning(f"Found {len(missing_features)} missing features in input. Adding with zeros.")
        for feature in missing_features:
            X[feature] = 0.0
    
    # Check for extra features (in current but not required)
    extra_features = set(current_features) - set(required_features)
    if extra_features:
        logger.warning(f"Found {len(extra_features)} extra features in input. Will be ignored.")
    
    # Return DataFrame with only the required features, in the same order
    return X[required_features]

def predict_with_model(model, X, feature_alignment=True):
    """
    Make predictions using a single model with feature alignment to prevent errors.
    
    Args:
        model: Trained model (Pipeline or dict for CatBoost)
        X (pd.DataFrame): Features to predict on
        feature_alignment (bool): Whether to align features before prediction
        
    Returns:
        np.ndarray: Model predictions or None if prediction fails
    """
    try:
        # Handle different model formats and align features when needed
        if isinstance(model, dict) and 'model' in model and 'scaler' in model:
            # CatBoost stored as dictionary
            if feature_alignment and 'feature_names' in model:
                X_filtered = align_features_for_prediction(X, model['feature_names'])
            else:
                X_filtered = X

            # First scale the data
            X_scaled = model['scaler'].transform(X_filtered)
            
            # Fix NaN/Inf values
            if np.isnan(X_scaled).any() or np.isinf(X_scaled).any():
                logger.warning("Scaling produced NaN/Inf values. Fixing...")
                X_scaled = np.nan_to_num(X_scaled, nan=0.0, posinf=1e10, neginf=-1e10)
            
            # Make predictions
            return model['model'].predict(X_scaled)
        else:
            # Regular scikit-learn pipeline
            if feature_alignment and hasattr(model, 'feature_names'):
                X_filtered = align_features_for_prediction(X, model.feature_names)
            else:
                X_filtered = X
            
            return model.predict(X_filtered)
                
    except Exception as e:
        logger.error(f"Error making predictions with model: {e}")
        import traceback
        logger.error(traceback.format_exc())
        return None

def predict_with_probas(model, X, feature_alignment=True):
    """
    Make probability predictions using a single model with feature alignment.
    
    Args:
        model: Trained model (Pipeline or dict for CatBoost)
        X (pd.DataFrame): Features to predict on
        feature_alignment (bool): Whether to align features before prediction
        
    Returns:
        np.ndarray: Prediction probabilities or None if prediction fails
    """
    try:
        # Handle different model formats and align features when needed
        if isinstance(model, dict) and 'model' in model and 'scaler' in model:
            # CatBoost stored as dictionary
            if feature_alignment and 'feature_names' in model:
                X_filtered = align_features_for_prediction(X, model['feature_names'])
            else:
                X_filtered = X

            # First scale the data
            X_scaled = model['scaler'].transform(X_filtered)
            
            # Fix NaN/Inf values
            if np.isnan(X_scaled).any() or np.isinf(X_scaled).any():
                logger.warning("Scaling produced NaN/Inf values. Fixing...")
                X_scaled = np.nan_to_num(X_scaled, nan=0.0, posinf=1e10, neginf=-1e10)
            
            # Make predictions
            return model['model'].predict_proba(X_scaled)
        else:
            # Regular scikit-learn pipeline
            if feature_alignment and hasattr(model, 'feature_names'):
                X_filtered = align_features_for_prediction(X, model.feature_names)
            else:
                X_filtered = X
            
            if hasattr(model, 'predict_proba'):
                return model.predict_proba(X_filtered)
            elif hasattr(model, 'named_steps') and hasattr(model.named_steps.get('model', None), 'predict_proba'):
                return model.predict_proba(X_filtered)
            else:
                # For models without predict_proba, return one-hot encoded predictions
                preds = model.predict(X_filtered)
                n_classes = len(np.unique(preds))
                proba = np.zeros((len(preds), n_classes))
                for i, p in enumerate(preds):
                    proba[i, int(p)] = 1.0
                return proba
                
    except Exception as e:
        logger.error(f"Error making probability predictions with model: {e}")
        import traceback
        logger.error(traceback.format_exc())
        return None

def predict_with_stacking(stacking_model, X):
    """
    Make predictions using stacking ensemble model.
    
    Args:
        stacking_model (dict): Stacking model dictionary with specialist_models and meta_learner
        X (pd.DataFrame): Features to predict on
        
    Returns:
        np.ndarray: Ensemble predictions
    """
    logger.info("Making predictions with stacking ensemble")
    
    # Generate meta-features from specialist models
    meta_features = generate_meta_features(stacking_model['specialist_models'], X)
    
    if meta_features is None or meta_features.empty:
        logger.error("Failed to generate meta-features for prediction")
        # Fall back to majority voting
        logger.info("Falling back to majority voting ensemble")
        return predict_with_voting(stacking_model['specialist_models'], X)
    
    # Ensure the meta-features have the expected columns
    if 'meta_feature_columns' in stacking_model:
        expected_columns = stacking_model['meta_feature_columns']
        
        # Add missing columns
        missing_cols = set(expected_columns) - set(meta_features.columns)
        if missing_cols:
            logger.warning(f"Missing {len(missing_cols)} meta-feature columns. Adding with zeros.")
            for col in missing_cols:
                meta_features[col] = 0.0
        
        # Ensure column order matches meta-learner expectations
        meta_features = meta_features[expected_columns]
    
    # Apply feature selection if available
    if 'feature_selector' in stacking_model and stacking_model['feature_selector'] is not None:
        meta_features_selected = stacking_model['feature_selector'].transform(meta_features)
        
        # Apply selected indices if available
        if 'selected_indices' in stacking_model and stacking_model['selected_indices'] is not None:
            meta_features_selected = meta_features_selected[:, stacking_model['selected_indices']]
    else:
        meta_features_selected = meta_features
    
    # Predict with meta-learner
    try:
        logger.info("Predicting with meta-learner")
        return stacking_model['meta_learner'].predict(meta_features_selected)
    except Exception as e:
        logger.error(f"Error predicting with meta-learner: {e}")
        logger.info("Falling back to majority voting ensemble")
        return predict_with_voting(stacking_model['specialist_models'], X)

def predict_with_voting(specialist_models, X):
    """
    Make predictions using majority voting from specialist models.
    
    Args:
        specialist_models (dict): Dictionary of specialist models
        X (pd.DataFrame): Features to predict on
        
    Returns:
        np.ndarray: Voted predictions
    """
    logger.info("Using majority voting ensemble")
    all_predictions = []
    
    # Get predictions from each specialist model
    for name, model in specialist_models.items():
        try:
            prediction = predict_with_model(model, X)
            if prediction is not None:
                all_predictions.append(prediction)
            else:
                logger.warning(f"Model {name} returned None predictions, skipping in voting")
        except Exception as e:
            logger.warning(f"Skipping model {name} in voting due to error: {e}")
    
    if not all_predictions:
        logger.error("All specialist models failed. Returning dummy predictions.")
        # Return most common class (0) as fallback
        return np.zeros(len(X), dtype=int)
    
    # Stack predictions and take mode (majority vote)
    stacked_preds = np.vstack(all_predictions).T
    # Take the mode along axis 1 (the most common prediction for each sample)
    voted_preds = np.apply_along_axis(lambda x: np.bincount(x.astype(int)).argmax(), axis=1, arr=stacked_preds)
    
    return voted_preds

def generate_meta_features(specialist_models, X):
    """
    Generate meta-features for stacking ensemble from specialist model predictions.
    
    Args:
        specialist_models (dict): Dictionary of specialist models
        X (pd.DataFrame): Features to predict on
        
    Returns:
        pd.DataFrame: DataFrame of meta-features (model prediction probabilities)
    """
    if specialist_models is None or len(specialist_models) == 0:
        logger.error("No specialist models provided for meta-feature generation")
        return None
        
    meta_features = {}
    successful_models = 0
    failed_models = 0
    
    # Log the shape of input data
    logger.info(f"Generating meta-features from {len(specialist_models)} models for {X.shape[0]} samples")
    
    # Check for NaN or Inf values in input
    if isinstance(X, pd.DataFrame) and (X.isnull().any().any() or np.isinf(X.to_numpy()).any()):
        logger.warning("Input data contains NaN or infinite values. Cleaning before prediction.")
        X = X.replace([np.inf, -np.inf], np.nan)
        X = X.fillna(X.mean())
    
    # For each specialist model, generate predictions
    for model_name, model in specialist_models.items():
        try:
            logger.info(f"Generating meta-features for {model_name}")
            
            # Get probability predictions
            proba_preds = predict_with_probas(model, X)
            
            if proba_preds is None or len(proba_preds) == 0:
                logger.warning(f"Empty probabilities from {model_name}, skipping")
                failed_models += 1
                continue
            
            # Check for NaN or Inf in predictions
            if np.isnan(proba_preds).any() or np.isinf(proba_preds).any():
                logger.warning(f"Predictions from {model_name} contain NaN/Inf values. Fixing...")
                proba_preds = np.nan_to_num(proba_preds, nan=0.0, posinf=1.0, neginf=0.0)
            
            # Store predictions as meta-features
            for i in range(proba_preds.shape[1]):
                meta_features[f"{model_name}_class_{i}"] = proba_preds[:, i]
            
            logger.info(f"Successfully generated {proba_preds.shape[1]} meta-features for {model_name}")
            successful_models += 1
            
        except Exception as e:
            logger.error(f"Error generating meta-features for {model_name}: {e}")
            import traceback
            logger.error(traceback.format_exc())
            failed_models += 1
            continue
    
    if successful_models == 0:
        logger.error(f"Failed to generate any meta-features. All {failed_models} models failed.")
        return None
    
    logger.info(f"Meta-feature generation summary: {successful_models} successful models, {failed_models} failed models")
    logger.info(f"Total meta-features generated: {len(meta_features)}")
    
    # Convert to DataFrame
    meta_df = pd.DataFrame(meta_features)
    
    # Final check for NaN/Inf values
    if meta_df.isnull().any().any() or np.isinf(meta_df.values).any():
        logger.warning("Final meta-features contain NaN or infinite values. Cleaning...")
        meta_df = meta_df.replace([np.inf, -np.inf], np.nan)
        meta_df = meta_df.fillna(0)
    
    return meta_df 