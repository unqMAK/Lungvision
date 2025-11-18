import os
import sys
import logging
import pandas as pd
import numpy as np
import pickle
from datetime import datetime
from sklearn.model_selection import train_test_split, StratifiedKFold

# Import modules from the project
from .utils.logger_setup import setup_logger
from .config import RANDOM_STATE, MODEL_CHECKPOINT_DIR, RESULTS_DIR, SEVERITY_MAPPING
from .data_loader.mongo_connector import connect_to_mongodb
from .feature_engineering.feature_extractor import prepare_dataset
from .feature_engineering.feature_groups_def import define_feature_groups
from .modeling.specialist_trainer import build_specialist_models
from .modeling.ensemble_trainer import train_stacking_model
from .modeling.model_predictor import predict_with_model, predict_with_stacking
from .modeling.model_evaluator import evaluate_model, plot_confusion_matrix, save_model_results, calculate_feature_importance, visualize_predictions

# Setup logger at module level
logger = None

def setup_pipeline_logger():
    """Setup the global logger for the pipeline"""
    global logger
    os.makedirs(RESULTS_DIR, exist_ok=True)
    logger = setup_logger("covid_ct_pipeline", RESULTS_DIR)
    return logger

def load_data_from_mongodb(db_uri='mongodb://localhost:27017/', db_name='lung_segmentation_db', collection_name='ct_cases'):
    """
    Load data from MongoDB, extract features, and create a dataset.
    
    Returns:
        pd.DataFrame: The prepared dataset or None if loading fails
    """
    try:
        logger.info("Connecting to MongoDB...")
        collection = connect_to_mongodb(db_uri, db_name, collection_name)
        
        if collection is None:
            logger.error("Failed to connect to MongoDB. Check connection parameters.")
            return None
        
        logger.info("Loading and processing data from MongoDB...")
        dataset = prepare_dataset(collection)
        
        if dataset is None or dataset.empty:
            logger.error("Failed to prepare dataset from MongoDB.")
            return None
        
        logger.info(f"Successfully loaded dataset with shape {dataset.shape}")
        return dataset
    
    except Exception as e:
        logger.error(f"Error loading data from MongoDB: {e}")
        import traceback
        logger.error(traceback.format_exc())
        return None

def load_data_from_csv(csv_path=None):
    """
    Load data from a CSV file.
    
    Args:
        csv_path (str): Path to the CSV file. If None, use the default path.
        
    Returns:
        pd.DataFrame: The loaded dataset or None if loading fails
    """
    if csv_path is None:
        csv_path = os.path.join(RESULTS_DIR, "covid_ct_dataset.csv")
    
    try:
        if not os.path.exists(csv_path):
            logger.error(f"CSV file not found: {csv_path}")
            logger.info("You may need to run the MongoDB data extraction first.")
            return None
        
        logger.info(f"Loading dataset from {csv_path}...")
        dataset = pd.read_csv(csv_path)
        
        # Verify the dataset has the necessary columns
        required_columns = ['severity_class']
        missing_columns = [col for col in required_columns if col not in dataset.columns]
        
        if missing_columns:
            logger.error(f"Dataset missing required columns: {missing_columns}")
            return None
        
        logger.info(f"Successfully loaded dataset with shape {dataset.shape}")
        return dataset
    
    except Exception as e:
        logger.error(f"Error loading data from CSV: {e}")
        import traceback
        logger.error(traceback.format_exc())
        return None

def preprocess_data(dataset):
    """
    Preprocess the dataset: clean, drop irrelevant columns, handle missing values.
    
    Args:
        dataset (pd.DataFrame): The input dataset
        
    Returns:
        pd.DataFrame: Preprocessed dataset
    """
    if dataset is None or dataset.empty:
        logger.error("Cannot preprocess empty dataset")
        return None
    
    try:
        logger.info("Preprocessing dataset...")
        
        # Make a copy to avoid modifying original data
        df = dataset.copy()
        
        # Drop non-feature columns that shouldn't be used for training
        exclude_cols = ['patient_id', 'severity']
        feature_cols = [col for col in df.columns if col not in exclude_cols and col != 'severity_class']
        
        # Handle missing values
        logger.info("Handling missing values...")
        df = df.replace([np.inf, -np.inf], np.nan)
        
        # For each column, replace NaNs with the mean for numerical columns
        for col in feature_cols:
            if df[col].dtype in ['float64', 'float32', 'int64', 'int32']:
                if df[col].isnull().any():
                    logger.info(f"Filling missing values in {col}")
                    df[col] = df[col].fillna(df[col].mean())
        
        # Drop rows that still have missing values in target
        df = df.dropna(subset=['severity_class'])
        
        # Ensure target is the right type
        df['severity_class'] = df['severity_class'].astype(int)
        
        # Get class distribution
        class_dist = df['severity_class'].value_counts().sort_index()
        logger.info(f"Class distribution after preprocessing: {class_dist.to_dict()}")
        
        # Create feature groups
        feature_groups = define_feature_groups(feature_cols)
        
        logger.info(f"Preprocessing complete. Final dataset shape: {df.shape}")
        
        return df, feature_cols, feature_groups
    
    except Exception as e:
        logger.error(f"Error preprocessing data: {e}")
        import traceback
        logger.error(traceback.format_exc())
        return None, None, None

def train_models_cross_validation(dataset, feature_cols, feature_groups, n_folds=5):
    """
    Train models using cross-validation.
    
    Args:
        dataset (pd.DataFrame): The preprocessed dataset
        feature_cols (list): List of feature column names
        feature_groups (dict): Dictionary mapping group names to feature lists
        n_folds (int): Number of cross-validation folds
        
    Returns:
        dict: Dictionary containing model outputs and evaluation results
    """
    if dataset is None or dataset.empty:
        logger.error("Cannot train on empty dataset")
        return None
    
    try:
        X = dataset[feature_cols]
        y = dataset['severity_class']
        
        # Initialize cross-validation
        skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=RANDOM_STATE)
        
        all_results = {
            'fold_results': [],
            'specialist_models': {},
            'ensemble_models': {}
        }
        
        # Create necessary directories
        os.makedirs(MODEL_CHECKPOINT_DIR, exist_ok=True)
        os.makedirs(RESULTS_DIR, exist_ok=True)
        
        # Run cross-validation
        for fold_idx, (train_idx, test_idx) in enumerate(skf.split(X, y)):
            logger.info(f"\n--- Fold {fold_idx+1}/{n_folds} ---")
            
            # Split data for this fold
            X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
            y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
            
            # Further split train into train and validation
            X_train, X_val, y_train, y_val = train_test_split(
                X_train, y_train, test_size=0.2, random_state=RANDOM_STATE, stratify=y_train
            )
            
            # Log split sizes
            logger.info(f"Train size: {len(X_train)}, Validation size: {len(X_val)}, Test size: {len(X_test)}")
            
            # Build specialist models
            specialist_models = build_specialist_models(X_train, y_train, X_val, y_val, feature_groups)
            
            if specialist_models is None or len(specialist_models) == 0:
                logger.error(f"Failed to build specialist models for fold {fold_idx+1}")
                continue
            
            # Add fold to models for identification
            for model_name, model in specialist_models.items():
                all_results['specialist_models'][f"{model_name}_fold_{fold_idx+1}"] = {
                    'model': model,
                    'evaluation': None
                }
            
            # Evaluate specialist models
            specialist_results = {}
            for model_name, model in specialist_models.items():
                logger.info(f"Evaluating {model_name} on test set...")
                evaluation = evaluate_model(model, X_test, y_test)
                specialist_results[model_name] = evaluation
                
                # Store evaluation results
                all_results['specialist_models'][f"{model_name}_fold_{fold_idx+1}"]['evaluation'] = evaluation
                
                logger.info(f"{model_name}: F1 = {evaluation['f1']:.4f}, Accuracy = {evaluation['report']['accuracy']:.4f}")
            
            # Train stacking ensemble
            logger.info("Training stacking ensemble model...")
            stacking_model = train_stacking_model(specialist_models, X_train, y_train, X_val, y_val)
            
            if stacking_model is not None:
                # Evaluate stacking model
                logger.info("Evaluating stacking ensemble on test set...")
                stacking_evaluation = evaluate_model(stacking_model, X_test, y_test)
                
                # Store stacking model and results
                all_results['ensemble_models'][f"stacking_fold_{fold_idx+1}"] = {
                    'model': stacking_model,
                    'evaluation': stacking_evaluation
                }
                
                logger.info(f"Stacking Ensemble: F1 = {stacking_evaluation['f1']:.4f}, Accuracy = {stacking_evaluation['report']['accuracy']:.4f}")
                
                # Plot confusion matrix
                plot_confusion_matrix(
                    stacking_evaluation, 
                    save_path=os.path.join(RESULTS_DIR, f"confusion_matrix_fold_{fold_idx+1}.png")
                )
            else:
                logger.warning(f"Failed to train stacking model for fold {fold_idx+1}")
            
            # Store fold results
            fold_result = {
                'fold_idx': fold_idx + 1,
                'specialist_results': specialist_results,
                'stacking_result': stacking_evaluation if stacking_model is not None else None
            }
            all_results['fold_results'].append(fold_result)
            
            logger.info(f"Completed fold {fold_idx+1}/{n_folds}")
        
        # Calculate and log average performance across folds
        if all_results['fold_results']:
            avg_specialist_f1 = {}
            stacking_f1_scores = []
            
            # Calculate average F1 for specialist models
            for fold_result in all_results['fold_results']:
                for model_name, result in fold_result['specialist_results'].items():
                    if model_name not in avg_specialist_f1:
                        avg_specialist_f1[model_name] = []
                    avg_specialist_f1[model_name].append(result['f1'])
                
                if fold_result['stacking_result'] is not None:
                    stacking_f1_scores.append(fold_result['stacking_result']['f1'])
            
            # Log average F1 scores
            logger.info("\n--- Average F1 Scores Across Folds ---")
            for model_name, f1_scores in avg_specialist_f1.items():
                logger.info(f"{model_name}: {np.mean(f1_scores):.4f} ± {np.std(f1_scores):.4f}")
            
            if stacking_f1_scores:
                logger.info(f"Stacking Ensemble: {np.mean(stacking_f1_scores):.4f} ± {np.std(stacking_f1_scores):.4f}")
        
        # Save overall results
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        results_path = os.path.join(RESULTS_DIR, f"cross_validation_results_{timestamp}.pkl")
        with open(results_path, 'wb') as f:
            pickle.dump(all_results, f)
        logger.info(f"Saved cross-validation results to {results_path}")
        
        return all_results
    
    except Exception as e:
        logger.error(f"Error in cross-validation: {e}")
        import traceback
        logger.error(traceback.format_exc())
        return None

def train_final_model(dataset, feature_cols, feature_groups):
    """
    Train the final model on the entire dataset.
    
    Args:
        dataset (pd.DataFrame): The preprocessed dataset
        feature_cols (list): List of feature column names
        feature_groups (dict): Dictionary mapping group names to feature lists
        
    Returns:
        dict: Dictionary containing the final model and evaluation
    """
    if dataset is None or dataset.empty:
        logger.error("Cannot train on empty dataset")
        return None
    
    try:
        logger.info("Training final model on entire dataset...")
        
        # Split dataset into train and test
        X = dataset[feature_cols]
        y = dataset['severity_class']
        
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
        )
        
        # Further split train into train and validation
        X_train, X_val, y_train, y_val = train_test_split(
            X_train, y_train, test_size=0.2, random_state=RANDOM_STATE, stratify=y_train
        )
        
        # Log split sizes
        logger.info(f"Train size: {len(X_train)}, Validation size: {len(X_val)}, Test size: {len(X_test)}")
        
        # Build specialist models
        logger.info("Building specialist models...")
        specialist_models = build_specialist_models(X_train, y_train, X_val, y_val, feature_groups)
        
        if specialist_models is None or len(specialist_models) == 0:
            logger.error("Failed to build specialist models")
            return None
        
        # Evaluate specialist models
        specialist_results = {}
        for model_name, model in specialist_models.items():
            logger.info(f"Evaluating {model_name} on test set...")
            evaluation = evaluate_model(model, X_test, y_test)
            specialist_results[model_name] = evaluation
            
            logger.info(f"{model_name}: F1 = {evaluation['f1']:.4f}, Accuracy = {evaluation['report']['accuracy']:.4f}")
        
        # Train stacking ensemble
        logger.info("Training stacking ensemble model...")
        stacking_model = train_stacking_model(specialist_models, X_train, y_train, X_val, y_val)
        
        if stacking_model is not None:
            # Evaluate stacking model
            logger.info("Evaluating stacking ensemble on test set...")
            stacking_evaluation = evaluate_model(stacking_model, X_test, y_test)
            
            logger.info(f"Stacking Ensemble: F1 = {stacking_evaluation['f1']:.4f}, Accuracy = {stacking_evaluation['report']['accuracy']:.4f}")
            
            # Plot confusion matrix
            plot_confusion_matrix(
                stacking_evaluation, 
                save_path=os.path.join(RESULTS_DIR, "final_confusion_matrix.png")
            )
            
            # Calculate feature importance
            logger.info("Calculating feature importance...")
            calculate_feature_importance(
                stacking_model, 
                X_test, 
                save_path=os.path.join(RESULTS_DIR, "feature_importance.png")
            )
            
            # Visualize predictions
            logger.info("Visualizing model predictions...")
            visualize_predictions(stacking_model, X_test, y_test)
            
            # Save model results
            save_model_results(stacking_model, stacking_evaluation, feature_groups)
            
            # Save final model to more accessible location
            final_model_path = os.path.join(MODEL_CHECKPOINT_DIR, "final_ensemble_model.pkl")
            with open(final_model_path, 'wb') as f:
                pickle.dump(stacking_model, f)
            logger.info(f"Saved final ensemble model to {final_model_path}")
            
            return {
                'specialist_models': specialist_models,
                'specialist_results': specialist_results,
                'stacking_model': stacking_model,
                'stacking_evaluation': stacking_evaluation
            }
        else:
            logger.warning("Failed to train stacking model")
            return {
                'specialist_models': specialist_models,
                'specialist_results': specialist_results,
                'stacking_model': None,
                'stacking_evaluation': None
            }
    
    except Exception as e:
        logger.error(f"Error training final model: {e}")
        import traceback
        logger.error(traceback.format_exc())
        return None

def predict_severity(model_path, features):
    """
    Predict COVID-19 severity using a saved model.
    
    Args:
        model_path (str): Path to the saved model file
        features (pd.DataFrame): Features to predict on
        
    Returns:
        dict: Dictionary containing predictions and probabilities
    """
    try:
        # Load model
        logger.info(f"Loading model from {model_path}...")
        with open(model_path, 'rb') as f:
            model = pickle.load(f)
        
        # Make predictions
        logger.info("Making predictions...")
        if isinstance(model, dict) and 'specialist_models' in model:
            # Stacking model
            predictions = predict_with_stacking(model, features)
        else:
            # Regular model
            predictions = predict_with_model(model, features)
        
        if predictions is None:
            logger.error("Failed to make predictions")
            return None
        
        # Map numeric predictions to severity levels
        severity_predictions = [SEVERITY_MAPPING.get(int(pred), 'unknown') for pred in predictions]
        
        return {
            'numeric_predictions': predictions.tolist() if hasattr(predictions, 'tolist') else predictions,
            'severity_predictions': severity_predictions
        }
    
    except Exception as e:
        logger.error(f"Error predicting severity: {e}")
        import traceback
        logger.error(traceback.format_exc())
        return None

def run_pipeline(data_source='csv', cross_validation=True, n_folds=5, csv_path=None, 
                db_uri='mongodb://localhost:27017/', db_name='lung_segmentation_db', collection_name='ct_cases'):
    """
    Run the full pipeline.
    
    Args:
        data_source (str): 'csv' or 'mongodb'
        cross_validation (bool): Whether to use cross-validation
        n_folds (int): Number of cross-validation folds
        csv_path (str): Path to CSV file (if data_source is 'csv')
        db_uri (str): MongoDB connection URI (if data_source is 'mongodb')
        db_name (str): MongoDB database name (if data_source is 'mongodb')
        collection_name (str): MongoDB collection name (if data_source is 'mongodb')
        
    Returns:
        dict: Pipeline results
    """
    # Setup logger
    setup_pipeline_logger()
    
    logger.info(f"Starting COVID-19 CT prediction pipeline ({datetime.now().strftime('%Y-%m-%d %H:%M:%S')})")
    
    # Load data
    if data_source == 'mongodb':
        logger.info("Loading data from MongoDB...")
        dataset = load_data_from_mongodb(db_uri, db_name, collection_name)
    else:
        logger.info("Loading data from CSV...")
        dataset = load_data_from_csv(csv_path)
    
    if dataset is None or dataset.empty:
        logger.error("Failed to load dataset. Pipeline terminated.")
        return None
    
    # Preprocess data
    logger.info("Preprocessing data...")
    dataset, feature_cols, feature_groups = preprocess_data(dataset)
    
    if dataset is None:
        logger.error("Failed to preprocess dataset. Pipeline terminated.")
        return None
    
    # Train models
    if cross_validation:
        logger.info(f"Training models with {n_folds}-fold cross-validation...")
        cv_results = train_models_cross_validation(dataset, feature_cols, feature_groups, n_folds)
        
        if cv_results is None:
            logger.error("Cross-validation failed. Pipeline terminated.")
            return None
        
        # Train final model on entire dataset after CV
        logger.info("Training final model on entire dataset...")
        final_results = train_final_model(dataset, feature_cols, feature_groups)
        
        return {
            'cross_validation_results': cv_results,
            'final_model_results': final_results
        }
    else:
        logger.info("Training final model...")
        final_results = train_final_model(dataset, feature_cols, feature_groups)
        
        if final_results is None:
            logger.error("Failed to train final model. Pipeline terminated.")
            return None
        
        return {
            'final_model_results': final_results
        }

if __name__ == "__main__":
    # Parse command line arguments
    import argparse
    parser = argparse.ArgumentParser(description='COVID-19 CT Severity Prediction Pipeline')
    parser.add_argument('--data-source', type=str, choices=['csv', 'mongodb'], default='csv',
                        help='Data source (csv or mongodb)')
    parser.add_argument('--cross-validation', action='store_true',
                        help='Use cross-validation')
    parser.add_argument('--folds', type=int, default=5,
                        help='Number of cross-validation folds')
    
    args = parser.parse_args()
    
    # Run pipeline
    results = run_pipeline(
        data_source=args.data_source,
        cross_validation=args.cross_validation,
        n_folds=args.folds
    )
    
    if results is None:
        sys.exit(1)
    
    sys.exit(0) 