#!/usr/bin/env python3
"""
COVID-19 CT Severity Prediction Pipeline Runner

This script serves as the command-line entry point for the COVID-19 CT
severity prediction pipeline. It provides options for data sources,
cross-validation, and predicting on new data.
"""

import argparse
import sys
import os
import logging
from pathlib import Path

# Add the parent directory to the Python path to allow importing the package
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from covid_ct_predictor.main_pipeline import run_pipeline, predict_severity
from covid_ct_predictor.utils.logger_setup import setup_logger

if __name__ == "__main__":
    # Setup argument parser
    parser = argparse.ArgumentParser(
        description='COVID-19 CT Severity Prediction Pipeline',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    # Define subparsers for different commands
    subparsers = parser.add_subparsers(dest='command', help='Command to run')
    
    # Train subcommand
    train_parser = subparsers.add_parser('train', help='Train models using the pipeline')
    train_parser.add_argument('--data-source', type=str, choices=['csv', 'mongodb'], default='csv',
                      help='Data source (csv or mongodb)')
    train_parser.add_argument('--csv-path', type=str, default=None, 
                      help='Path to CSV dataset (if data-source is csv)')
    train_parser.add_argument('--cross-validation', action='store_true',
                      help='Use cross-validation')
    train_parser.add_argument('--folds', type=int, default=5,
                      help='Number of cross-validation folds')
    train_parser.add_argument('--mongo-uri', type=str, default='mongodb://localhost:27017/',
                      help='MongoDB URI (if data-source is mongodb)')
    train_parser.add_argument('--mongo-db', type=str, default='lung_segmentation_db',
                      help='MongoDB database name (if data-source is mongodb)')
    train_parser.add_argument('--mongo-collection', type=str, default='ct_cases',
                      help='MongoDB collection name (if data-source is mongodb)')
    
    # Predict subcommand
    predict_parser = subparsers.add_parser('predict', help='Make predictions on new data')
    predict_parser.add_argument('--model-path', type=str, required=True,
                       help='Path to trained model file')
    predict_parser.add_argument('--data-path', type=str, required=True,
                       help='Path to data for prediction (CSV format)')
    predict_parser.add_argument('--output-path', type=str, default='predictions.csv',
                       help='Path to save predictions')
    
    # Parse arguments
    args = parser.parse_args()
    
    # Setup logger
    logger = setup_logger("covid_ct_runner")
    
    if args.command == 'train':
        # Run training pipeline
        logger.info("Starting COVID-19 CT training pipeline")
        
        # Set MongoDB parameters if needed
        mongo_params = {}
        if args.data_source == 'mongodb':
            mongo_params = {
                'db_uri': args.mongo_uri,
                'db_name': args.mongo_db,
                'collection_name': args.mongo_collection
            }
        
        # Run pipeline
        results = run_pipeline(
            data_source=args.data_source,
            cross_validation=args.cross_validation,
            n_folds=args.folds,
            csv_path=args.csv_path,
            **mongo_params
        )
        
        if results is None:
            logger.error("Pipeline failed")
            sys.exit(1)
        
        logger.info("Pipeline completed successfully")
        sys.exit(0)
        
    elif args.command == 'predict':
        # Run prediction
        logger.info("Starting COVID-19 CT prediction")
        
        try:
            # Load data
            import pandas as pd
            if not os.path.exists(args.data_path):
                logger.error(f"Data file not found: {args.data_path}")
                sys.exit(1)
                
            if not os.path.exists(args.model_path):
                logger.error(f"Model file not found: {args.model_path}")
                sys.exit(1)
                
            features = pd.read_csv(args.data_path)
            logger.info(f"Loaded features with shape {features.shape}")
            
            # Make predictions
            results = predict_severity(args.model_path, features)
            
            if results is None:
                logger.error("Prediction failed")
                sys.exit(1)
                
            # Add predictions to the DataFrame
            features['severity_prediction'] = results['severity_predictions']
            features['severity_code'] = results['numeric_predictions']
            
            # Save predictions
            features.to_csv(args.output_path, index=False)
            logger.info(f"Saved predictions to {args.output_path}")
            
            sys.exit(0)
            
        except Exception as e:
            logger.error(f"Error during prediction: {e}")
            import traceback
            logger.error(traceback.format_exc())
            sys.exit(1)
    
    else:
        # No command specified
        parser.print_help()
        sys.exit(1) 