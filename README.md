# COVID-19 CT Severity Prediction

A modular machine learning pipeline for predicting the severity of COVID-19 cases from CT scans using ensemble learning techniques.

## 🔍 Overview

This project provides a modular, maintainable framework for processing CT scan data, extracting features, and predicting COVID-19 severity (normal, mild, moderate, severe). It addresses feature alignment issues and implements a robust ensemble model architecture.

### Key Features

- **Modular Design**: Clean separation of concerns with specialized modules for data loading, feature engineering, modeling, and evaluation
- **Flexible Data Sources**: Support for both MongoDB and CSV data sources
- **Feature Engineering**: Automated extraction of diverse feature groups from CT scans (texture, histogram, edge detection, etc.)
- **Specialized Ensemble**: Multi-level ensemble approach with specialized models for each feature group
- **Feature Alignment**: Robust handling of feature name mismatches between training and inference
- **Cross-Validation**: K-fold cross-validation support for reliable performance estimation
- **Visualizations**: Comprehensive evaluation metrics and visualizations (confusion matrices, feature importance, etc.)

## 📂 Project Structure

```
covid_ct_predictor/
├── main_pipeline.py         # Main orchestration pipeline
├── config.py                # Configuration constants
├── data_loader/             # Data loading and preprocessing
│   ├── dicom_processor.py   # DICOM file handling
│   └── mongo_connector.py   # MongoDB connection
├── feature_engineering/     # Feature extraction
│   ├── feature_extractor.py # Feature extraction logic
│   └── feature_groups_def.py # Feature grouping
├── modeling/                # ML model implementation
│   ├── specialist_trainer.py # Training specialist models
│   ├── ensemble_trainer.py  # Training ensemble models
│   ├── model_predictor.py   # Prediction logic
│   └── model_evaluator.py   # Model evaluation
└── utils/                   # Utilities
    ├── logger_setup.py      # Logging configuration
    ├── checkpoint_manager.py # Model checkpointing
    └── plotting.py          # Visualization helpers
```

## 🚀 Installation

1. Clone the repository
2. Install dependencies:

```bash
pip install -r requirements.txt
```

## 📋 Requirements

- Python 3.7+
- scikit-learn
- pandas
- numpy
- matplotlib
- seaborn
- pymongo (for MongoDB support)
- pydicom (for DICOM file handling)
- xgboost, lightgbm, catboost (for ensemble models)
- pywt (PyWavelets for wavelet features)
- shap (for model interpretation)

## 🎯 Usage

### Command Line Interface

The package provides a command-line interface for training models and making predictions:

```bash
# Train models with cross-validation using CSV data
python run_covid_ct_pipeline.py train --data-source csv --cross-validation --folds 5

# Train models with MongoDB data
python run_covid_ct_pipeline.py train --data-source mongodb --mongo-uri mongodb://localhost:27017/

# Make predictions on new data
python run_covid_ct_pipeline.py predict --model-path model_checkpoints/final_ensemble_model.pkl --data-path new_features.csv --output-path predictions.csv
```

### Python API

```python
from covid_ct_predictor import run_pipeline, predict_severity

# Train models
results = run_pipeline(
    data_source='csv',
    cross_validation=True,
    n_folds=5,
    csv_path='data/covid_ct_dataset.csv'
)

# Make predictions
import pandas as pd
features = pd.read_csv('new_features.csv')
predictions = predict_severity('model_checkpoints/final_ensemble_model.pkl', features)
```

## 🔧 Customization

The pipeline is designed to be easily customizable:

- **Feature Groups**: Modify `feature_groups_def.py` to customize feature grouping
- **Models**: Add new model types to `specialist_trainer.py`
- **Pipeline Steps**: Extend the pipeline in `main_pipeline.py`

## 📊 Evaluation

The pipeline includes comprehensive evaluation tools:

- Confusion matrices
- Class-wise and weighted precision, recall, and F1 scores
- Feature importance analysis
- Prediction confidence visualization

## 🛠️ Model Architecture

The pipeline uses a 2-level ensemble approach:

1. **Specialist Models**: Separate models for each feature group (demographic, texture, edges, etc.)
2. **Meta-Learner**: A stacking ensemble that combines specialist model predictions

This approach allows each model to focus on the most relevant features for its specific domain, improving overall performance.

## 🔄 Feature Alignment

A key feature of this implementation is robust feature alignment between training and inference. The `align_features_for_prediction` function ensures that:

- Missing features are added with default values
- Extra features are pruned
- Feature order matches the model's expectations

This solves a common issue with model deployment where feature mismatch causes prediction failures.

## 📜 License

This project is licensed under the MIT License - see the LICENSE file for details. 