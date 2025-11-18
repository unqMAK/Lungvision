import os
import numpy as np
import cv2
import logging
import concurrent.futures
from pathlib import Path
from tqdm.auto import tqdm
from skimage.feature import graycomatrix, graycoprops
import pywt

from ..config import (
    MAX_WORKERS, 
    WHITE_PIXEL_THRESHOLD,
    EDGE_DETECTION_LOW_THRESHOLD,
    EDGE_DETECTION_HIGH_THRESHOLD,
    TEXTURE_ANALYSIS_SLICE_COUNT,
    TEXTURE_NORMALIZATION_FACTOR,
    HISTOGRAM_BIN_COUNT,
    WAVELET_TYPE,
    WAVELET_LEVEL,
    RESULTS_DIR,
    SEVERITY_MAPPING,
    ALL_TRAINING_FEATURE_COLUMNS
)
from ..data_loader.dicom_processor import load_dicom_series

logger = logging.getLogger(__name__)

def verify_feature_extraction(features):
    """
    Verify that all expected features are present in the extracted features dictionary.
    
    Args:
        features: Dictionary of extracted features
        
    Returns:
        tuple: (is_valid, missing_features)
    """
    # Remove non-feature columns that won't be used for training
    expected_features = set(ALL_TRAINING_FEATURE_COLUMNS)
    actual_features = set(features.keys()) - {'patient_id', 'severity', 'severity_class'}
    
    # Find missing features
    missing_features = expected_features - actual_features
    
    # Check if all expected features are present
    is_valid = len(missing_features) == 0
    
    if not is_valid:
        logger.warning(f"Missing {len(missing_features)} expected features: {missing_features}")
    
    return is_valid, missing_features

def parse_lobe_score(score_text):
    """Parse lobe score from text format (e.g., '5%', '<5%') into numeric value"""
    try:
        if isinstance(score_text, (int, float)):
            return float(score_text)
            
        score_text = str(score_text).strip().lower()
        if score_text == '0' or score_text == '0%' or score_text == '':
            return 0
        elif '<' in score_text:
            # Handle '<5%' case
            return float(score_text.replace('<', '').replace('%', '')) / 2
        else:
            # Handle normal percentage case
            return float(score_text.replace('%', ''))
    except Exception:
        return 0

def process_patient_case(case, case_idx=None, total_cases=None):
    """
    Process a single patient case to extract features.
    
    Args:
        case: Dictionary containing patient data from MongoDB
        case_idx: Optional index for tracking progress
        total_cases: Optional total count for progress reporting
    
    Returns:
        Dictionary of extracted features or None if processing fails
    """
    try:
        # Extract patient information
        patient_id = case.get('patient_id', 'unknown')
        condition = case.get('condition', 'unknown').lower()
        severity = case.get('statistics', {}).get('Severity', 'unknown').lower()
        
        # Skip fibrosis cases as they're just for reference
        if any(f in condition for f in ['fibrosis', 'fabrosis']) or any(f in severity for f in ['fibrosis', 'fabrosis']):
            logger.info(f"Skipping fibrosis case {patient_id}")
            return None
        
        # Use lung_masked path by default
        dicom_path = case.get('paths', {}).get('lung_masked', None)
        if not dicom_path or not os.path.exists(dicom_path):
            logger.warning(f"Invalid lung_masked path for {patient_id}, skipping")
            return None
            
        if case_idx and total_cases:
            logger.info(f"Processing case {case_idx}/{total_cases}: {patient_id} - {severity}")
        
        # Load DICOM volume
        volume, slices = load_dicom_series(dicom_path, max_workers=MAX_WORKERS)
        if volume is None or len(volume) == 0:
            logger.warning(f"Failed to load DICOM series for {patient_id}, skipping")
            return None
            
        logger.info(f"Loaded {len(volume)} DICOM slices for {patient_id}")
        
        # Begin feature extraction
        features = {}
        
        # ------- Demographic features -------
        features['patient_id'] = patient_id
        features['age'] = case.get('statistics', {}).get('age', 0)
        features['gender_male'] = 1 if case.get('statistics', {}).get('gender', '').lower() == 'male' else 0
        features['gender_female'] = 1 if case.get('statistics', {}).get('gender', '').lower() == 'female' else 0
        features['total_ct_score'] = case.get('statistics', {}).get('Total CT Score', 0)
        features['severity'] = severity
        
        # Extract the number of images
        features['total_slices'] = len(volume)
        
        # ------- White pixel features (lung involvement) -------
        # Calculate white pixel ratio for each slice and statistics across slices
        white_pixel_ratios = []
        for slice_img in volume:
            # Binary thresholding to separate white regions
            _, binary = cv2.threshold(slice_img, WHITE_PIXEL_THRESHOLD, 255, cv2.THRESH_BINARY)
            white_pixel_ratio = np.sum(binary == 255) / (slice_img.shape[0] * slice_img.shape[1])
            white_pixel_ratios.append(white_pixel_ratio)
        
        # Store statistical measures
        features['white_pixel_mean'] = np.mean(white_pixel_ratios)
        features['white_pixel_std'] = np.std(white_pixel_ratios)
        features['white_pixel_max'] = np.max(white_pixel_ratios)
        features['white_pixel_min'] = np.min(white_pixel_ratios)
        features['white_pixel_median'] = np.median(white_pixel_ratios)
        features['white_pixel_q1'] = np.percentile(white_pixel_ratios, 25)
        features['white_pixel_q3'] = np.percentile(white_pixel_ratios, 75)
        features['white_pixel_iqr'] = features['white_pixel_q3'] - features['white_pixel_q1']
        
        # ------- Edge features -------
        # Extract edge features using Canny edge detection
        edge_densities = []
        for slice_img in volume:
            # Apply Canny edge detection
            edges = cv2.Canny(slice_img, EDGE_DETECTION_LOW_THRESHOLD, EDGE_DETECTION_HIGH_THRESHOLD)
            edge_density = np.sum(edges > 0) / (slice_img.shape[0] * slice_img.shape[1])
            edge_densities.append(edge_density)
        
        features['edge_density_mean'] = np.mean(edge_densities)
        features['edge_density_std'] = np.std(edge_densities)
        features['edge_density_max'] = np.max(edge_densities)
        features['edge_density_min'] = np.min(edge_densities)
        features['edge_density_median'] = np.median(edge_densities)
        
        # ------- Texture features -------
        # Use GLCM (Gray-Level Co-Occurrence Matrix) for texture analysis
        texture_features = {
            'contrast': [],
            'dissimilarity': [],
            'homogeneity': [],
            'energy': [],
            'correlation': []
        }
        
        # Select a subset of slices for texture analysis (middle slices)
        middle_idx = len(volume) // 2
        half_texture_count = (TEXTURE_ANALYSIS_SLICE_COUNT - 1) // 2
        texture_slices = volume[max(0, middle_idx - half_texture_count):min(len(volume), middle_idx + half_texture_count + 1)]
        
        for slice_img in texture_slices:
            # Normalize to 8 levels to reduce computation
            slice_img_8 = (slice_img / TEXTURE_NORMALIZATION_FACTOR).astype(np.uint8)
            
            # Calculate GLCM
            glcm = graycomatrix(slice_img_8, [1], [0, np.pi/4, np.pi/2, 3*np.pi/4], levels=8, symmetric=True, normed=True)
            
            # Calculate GLCM properties
            texture_features['contrast'].append(np.mean(graycoprops(glcm, 'contrast')[0]))
            texture_features['dissimilarity'].append(np.mean(graycoprops(glcm, 'dissimilarity')[0]))
            texture_features['homogeneity'].append(np.mean(graycoprops(glcm, 'homogeneity')[0]))
            texture_features['energy'].append(np.mean(graycoprops(glcm, 'energy')[0]))
            texture_features['correlation'].append(np.mean(graycoprops(glcm, 'correlation')[0]))
        
        # Add texture features to main features dictionary
        for key, values in texture_features.items():
            if values:  # Check if non-empty
                features[f'texture_{key}_mean'] = np.mean(values)
                features[f'texture_{key}_std'] = np.std(values)
                features[f'texture_{key}_max'] = np.max(values)
                features[f'texture_{key}_min'] = np.min(values)
        
        # ------- Histogram features -------
        # Calculate histogram features across slices
        hist_features = []
        for slice_img in volume:
            hist = cv2.calcHist([slice_img], [0], None, [HISTOGRAM_BIN_COUNT], [0, 256])
            hist = hist.flatten() / slice_img.size  # Normalize
            hist_features.append(hist)
        
        hist_mean = np.mean(hist_features, axis=0)
        hist_std = np.std(hist_features, axis=0)
        
        # Store histogram bin values
        for i in range(len(hist_mean)):
            features[f'hist_bin_{i}_mean'] = hist_mean[i]
            features[f'hist_bin_{i}_std'] = hist_std[i]
        
        # Compute histogram statistical measures
        for slice_img in volume:
            hist = cv2.calcHist([slice_img], [0], None, [256], [0, 256]).flatten()
            # Normalize histogram
            hist = hist / np.sum(hist)
            
            # Calculate statistical moments
            mean = np.sum(hist * np.arange(256))
            var = np.sum(hist * (np.arange(256) - mean)**2)
            std = np.sqrt(var)
            
            # Calculate skewness and kurtosis
            skewness = np.sum(hist * ((np.arange(256) - mean) / std)**3) if std > 0 else 0
            kurtosis = np.sum(hist * ((np.arange(256) - mean) / std)**4) if std > 0 else 0
            
            features['hist_mean'] = mean
            features['hist_std'] = std
            features['hist_skewness'] = skewness
            features['hist_kurtosis'] = kurtosis
            
            # Only process one slice for these features (middle slice)
            break
        
        # ------- Wavelet features -------
        # Extract wavelet features from a subset of slices
        middle_slice = volume[len(volume) // 2]
        
        # 2D wavelet transform
        coeffs = pywt.wavedec2(middle_slice, WAVELET_TYPE, level=WAVELET_LEVEL)
        cA3, (cH3, cV3, cD3), (cH2, cV2, cD2), (cH1, cV1, cD1) = coeffs
        
        # Calculate statistics for each coefficient set
        for name, coeff in [
            ('ca3', cA3), ('ch3', cH3), ('cv3', cV3), ('cd3', cD3),
            ('ch2', cH2), ('cv2', cV2), ('cd2', cD2),
            ('ch1', cH1), ('cv1', cV1), ('cd1', cD1)
        ]:
            features[f'wavelet_{name}_mean'] = np.mean(coeff)
            features[f'wavelet_{name}_std'] = np.std(coeff)
            features[f'wavelet_{name}_energy'] = np.sum(coeff**2)
            features[f'wavelet_{name}_entropy'] = -np.sum(coeff**2 * np.log2(coeff**2 + 1e-10))
        
        # ------- Anatomical features -------
        # Extract lobe-specific scores from mongoDB
        features['right_upper_lobe'] = parse_lobe_score(case.get('statistics', {}).get('right upper lobe', '0%'))
        features['right_middle_lobe'] = parse_lobe_score(case.get('statistics', {}).get('right middle lobe', '0%'))
        features['right_lower_lobe'] = parse_lobe_score(case.get('statistics', {}).get('right lower lobe', '0%'))
        features['left_upper_lobe'] = parse_lobe_score(case.get('statistics', {}).get('left upeer lobe', '0%'))
        features['left_lower_lobe'] = parse_lobe_score(case.get('statistics', {}).get('left lower lobe', '0%'))
        
        # Also add the numeric scores if available
        features['right_upper_lobe_score'] = case.get('statistics', {}).get('right upper lobe_1', 0)
        features['right_middle_lobe_score'] = case.get('statistics', {}).get('right middle lobe_1', 0)
        features['right_lower_lobe_score'] = case.get('statistics', {}).get('right lower lobe_1', 0)
        features['left_upper_lobe_score'] = case.get('statistics', {}).get('left upeer lobe_1', 0)
        features['left_lower_lobe_score'] = case.get('statistics', {}).get('left lower lobe_1', 0)
        
        # ------- Interaction features -------
        # Create interaction features
        features['total_lobe_involvement'] = (
            features['right_upper_lobe'] +
            features['right_middle_lobe'] +
            features['right_lower_lobe'] +
            features['left_upper_lobe'] +
            features['left_lower_lobe']
        )
        
        features['total_lobe_score'] = (
            features['right_upper_lobe_score'] +
            features['right_middle_lobe_score'] +
            features['right_lower_lobe_score'] +
            features['left_upper_lobe_score'] +
            features['left_lower_lobe_score']
        )
        
        # Compute ratio of affected lobes
        affected_lobes = sum([
            features['right_upper_lobe_score'] > 0,
            features['right_middle_lobe_score'] > 0,
            features['right_lower_lobe_score'] > 0,
            features['left_upper_lobe_score'] > 0,
            features['left_lower_lobe_score'] > 0
        ])
        features['affected_lobe_ratio'] = affected_lobes / 5.0
        
        # Compute white pixel to age ratio
        if features['age'] > 0:
            features['white_pixel_age_ratio'] = features['white_pixel_mean'] / features['age']
        else:
            features['white_pixel_age_ratio'] = 0
        
        # Combined texture and edge feature
        features['texture_edge_product'] = features['texture_contrast_mean'] * features['edge_density_mean'] if 'texture_contrast_mean' in features else 0
        
        # Verify that all expected features are present
        is_valid, missing_features = verify_feature_extraction(features)
        if not is_valid:
            logger.warning(f"Patient {patient_id}: Missing {len(missing_features)} features")
        
        logger.info(f"Successfully extracted {len(features)} features for {patient_id}")
        return features
        
    except Exception as e:
        logger.error(f"Error processing patient {case.get('patient_id', 'unknown')}: {e}")
        import traceback
        logger.error(traceback.format_exc())
        return None

def process_patient_batch(cases_batch, batch_idx=0, total_batches=1):
    """Process a batch of patient cases in parallel"""
    results = []
    logger.info(f"Processing batch {batch_idx+1}/{total_batches} with {len(cases_batch)} cases")
    
    # Process each case in the batch in parallel
    with concurrent.futures.ProcessPoolExecutor(max_workers=min(MAX_WORKERS, len(cases_batch))) as executor:
        futures = []
        for i, case in enumerate(cases_batch):
            future = executor.submit(
                process_patient_case, 
                case, 
                i + 1 + (batch_idx * len(cases_batch)), 
                total_batches * len(cases_batch)
            )
            futures.append(future)
        
        # Collect results as they complete
        for future in tqdm(concurrent.futures.as_completed(futures), 
                          total=len(futures), 
                          desc=f"Batch {batch_idx+1}/{total_batches}"):
            try:
                result = future.result()
                if result is not None:
                    results.append(result)
            except Exception as e:
                logger.error(f"Error in patient processing task: {e}")
                import traceback
                logger.error(traceback.format_exc())
    
    logger.info(f"Processed {len(results)}/{len(cases_batch)} cases successfully in batch {batch_idx+1}")
    return results

def prepare_dataset(cases_collection, checkpoint_file=None, batch_size=10):
    """Prepare dataset from MongoDB collection using parallel processing"""
    import pandas as pd
    import json
    
    logger.info("Preparing dataset from MongoDB collection")
    
    # Get all non-fibrosis cases
    all_cases = list(cases_collection.find({
        "$and": [
            {"condition": {"$nin": ["Fibrosis", "Fabrosis", "fibrosis", "fabrosis"]}},
            {"Severity": {"$nin": ["Fibrosis", "Fabrosis", "fibrosis", "fabrosis"]}}
        ]
    }))
    
    logger.info(f"Found {len(all_cases)} non-fibrosis cases")
    
    # Split cases into batches for parallel processing
    num_batches = max(1, len(all_cases) // batch_size)
    batches = np.array_split(all_cases, num_batches)
    
    # Create a checkpoint file to track progress
    if checkpoint_file is None:
        checkpoint_file = os.path.join(RESULTS_DIR, "dataset_preparation_checkpoint.json")
    
    # Check if we can resume from a checkpoint
    completed_batches = set()
    patient_features = []
    
    if os.path.exists(checkpoint_file):
        try:
            with open(checkpoint_file, 'r') as f:
                checkpoint_data = json.load(f)
                completed_batches = set(checkpoint_data['completed_batches'])
                patient_features = checkpoint_data['patient_features']
                logger.info(f"Resuming from checkpoint. {len(completed_batches)}/{num_batches} batches already processed.")
        except Exception as e:
            logger.error(f"Error loading checkpoint: {e}. Starting from scratch.")
            completed_batches = set()
            patient_features = []
    
    # Process remaining batches
    for i, batch in enumerate(batches):
        if i in completed_batches:
            logger.info(f"Skipping already processed batch {i+1}/{num_batches}")
            continue
            
        logger.info(f"Processing batch {i+1}/{num_batches}")
        batch_results = process_patient_batch(batch, i, num_batches)
        patient_features.extend(batch_results)
        
        # Update checkpoint after each batch
        completed_batches.add(i)
        with open(checkpoint_file, 'w') as f:
            json.dump({
                'completed_batches': list(completed_batches),
                'patient_features': patient_features
            }, f)
        
        logger.info(f"Batch {i+1}/{num_batches} completed and checkpoint saved.")
    
    # Convert to DataFrame
    df = pd.DataFrame(patient_features)
    
    # Check if DataFrame is empty
    if df.empty:
        logger.error("No valid patient data extracted")
        return None
    
    # Map severity to numeric classes
    df['severity_class'] = df['severity'].str.lower().map(SEVERITY_MAPPING)
    
    # Remove rows with missing target
    df = df.dropna(subset=['severity_class'])
    
    logger.info(f"Final dataset shape: {df.shape}")
    logger.info(f"Class distribution: {df['severity_class'].value_counts().sort_index()}")
    
    # Save the final dataset
    df.to_csv(os.path.join(RESULTS_DIR, "covid_ct_dataset.csv"), index=False)
    
    return df 

def process_new_prediction(volume, mock_case_data=None):
    """
    Process a new volume for prediction using mock case data.
    
    Args:
        volume: 3D numpy array of CT scan slices
        mock_case_data: Dictionary containing mock patient data for features that can't be extracted from images
                       Should contain 'patient_id', 'age', 'gender', 'statistics' with lobe information
    
    Returns:
        Dictionary of extracted features or None if processing fails
    """
    try:
        # Create default mock data if none provided
        if mock_case_data is None:
            mock_case_data = {
                'patient_id': 'new_prediction',
                'age': 50,  # Default age
                'gender': 'unknown',
                'statistics': {
                    'right upper lobe': '0%',
                    'right middle lobe': '0%',
                    'right lower lobe': '0%',
                    'left upeer lobe': '0%',  # Note: typo is intentional to match original data
                    'left lower lobe': '0%',
                    'right upper lobe_1': 0,
                    'right middle lobe_1': 0,
                    'right lower lobe_1': 0,
                    'left upeer lobe_1': 0,
                    'left lower lobe_1': 0,
                    'Total CT Score': 0
                }
            }
        
        # Create a case dictionary in the format expected by process_patient_case
        case = {
            'patient_id': mock_case_data.get('patient_id', 'new_prediction'),
            'condition': 'unknown',
            'statistics': {
                'age': mock_case_data.get('age', 0),
                'gender': mock_case_data.get('gender', 'unknown'),
                'Severity': 'unknown',
                'Total CT Score': mock_case_data.get('statistics', {}).get('Total CT Score', 0),
                'right upper lobe': mock_case_data.get('statistics', {}).get('right upper lobe', '0%'),
                'right middle lobe': mock_case_data.get('statistics', {}).get('right middle lobe', '0%'),
                'right lower lobe': mock_case_data.get('statistics', {}).get('right lower lobe', '0%'),
                'left upeer lobe': mock_case_data.get('statistics', {}).get('left upeer lobe', '0%'),
                'left lower lobe': mock_case_data.get('statistics', {}).get('left lower lobe', '0%'),
                'right upper lobe_1': mock_case_data.get('statistics', {}).get('right upper lobe_1', 0),
                'right middle lobe_1': mock_case_data.get('statistics', {}).get('right middle lobe_1', 0),
                'right lower lobe_1': mock_case_data.get('statistics', {}).get('right lower lobe_1', 0),
                'left upeer lobe_1': mock_case_data.get('statistics', {}).get('left upeer lobe_1', 0),
                'left lower lobe_1': mock_case_data.get('statistics', {}).get('left lower lobe_1', 0),
            }
        }
        
        logger.info(f"Processing new prediction with {len(volume)} slices")
        
        # Begin feature extraction
        features = {}
        
        # ------- Demographic features -------
        features['patient_id'] = case['patient_id']
        features['age'] = case['statistics'].get('age', 0)
        features['gender_male'] = 1 if case['statistics'].get('gender', '').lower() == 'male' else 0
        features['gender_female'] = 1 if case['statistics'].get('gender', '').lower() == 'female' else 0
        features['total_ct_score'] = case['statistics'].get('Total CT Score', 0)
        features['severity'] = 'unknown'  # Will be predicted
        
        # Extract the number of images
        features['total_slices'] = len(volume)
        
        # ------- White pixel features (lung involvement) -------
        # Calculate white pixel ratio for each slice and statistics across slices
        white_pixel_ratios = []
        for slice_img in volume:
            # Binary thresholding to separate white regions
            _, binary = cv2.threshold(slice_img, WHITE_PIXEL_THRESHOLD, 255, cv2.THRESH_BINARY)
            white_pixel_ratio = np.sum(binary == 255) / (slice_img.shape[0] * slice_img.shape[1])
            white_pixel_ratios.append(white_pixel_ratio)
        
        # Store statistical measures
        features['white_pixel_mean'] = np.mean(white_pixel_ratios)
        features['white_pixel_std'] = np.std(white_pixel_ratios)
        features['white_pixel_max'] = np.max(white_pixel_ratios)
        features['white_pixel_min'] = np.min(white_pixel_ratios)
        features['white_pixel_median'] = np.median(white_pixel_ratios)
        features['white_pixel_q1'] = np.percentile(white_pixel_ratios, 25)
        features['white_pixel_q3'] = np.percentile(white_pixel_ratios, 75)
        features['white_pixel_iqr'] = features['white_pixel_q3'] - features['white_pixel_q1']
        
        # ------- Edge features -------
        # Extract edge features using Canny edge detection
        edge_densities = []
        for slice_img in volume:
            # Apply Canny edge detection
            edges = cv2.Canny(slice_img, EDGE_DETECTION_LOW_THRESHOLD, EDGE_DETECTION_HIGH_THRESHOLD)
            edge_density = np.sum(edges > 0) / (slice_img.shape[0] * slice_img.shape[1])
            edge_densities.append(edge_density)
        
        features['edge_density_mean'] = np.mean(edge_densities)
        features['edge_density_std'] = np.std(edge_densities)
        features['edge_density_max'] = np.max(edge_densities)
        features['edge_density_min'] = np.min(edge_densities)
        features['edge_density_median'] = np.median(edge_densities)
        
        # ------- Texture features -------
        # Use GLCM (Gray-Level Co-Occurrence Matrix) for texture analysis
        texture_features = {
            'contrast': [],
            'dissimilarity': [],
            'homogeneity': [],
            'energy': [],
            'correlation': []
        }
        
        # Select a subset of slices for texture analysis (middle slices)
        middle_idx = len(volume) // 2
        half_texture_count = (TEXTURE_ANALYSIS_SLICE_COUNT - 1) // 2
        texture_slices = volume[max(0, middle_idx - half_texture_count):min(len(volume), middle_idx + half_texture_count + 1)]
        
        for slice_img in texture_slices:
            # Normalize to 8 levels to reduce computation
            slice_img_8 = (slice_img / TEXTURE_NORMALIZATION_FACTOR).astype(np.uint8)
            
            # Calculate GLCM
            glcm = graycomatrix(slice_img_8, [1], [0, np.pi/4, np.pi/2, 3*np.pi/4], levels=8, symmetric=True, normed=True)
            
            # Calculate GLCM properties
            texture_features['contrast'].append(np.mean(graycoprops(glcm, 'contrast')[0]))
            texture_features['dissimilarity'].append(np.mean(graycoprops(glcm, 'dissimilarity')[0]))
            texture_features['homogeneity'].append(np.mean(graycoprops(glcm, 'homogeneity')[0]))
            texture_features['energy'].append(np.mean(graycoprops(glcm, 'energy')[0]))
            texture_features['correlation'].append(np.mean(graycoprops(glcm, 'correlation')[0]))
        
        # Add texture features to main features dictionary
        for key, values in texture_features.items():
            if values:  # Check if non-empty
                features[f'texture_{key}_mean'] = np.mean(values)
                features[f'texture_{key}_std'] = np.std(values)
                features[f'texture_{key}_max'] = np.max(values)
                features[f'texture_{key}_min'] = np.min(values)
        
        # ------- Histogram features -------
        # Calculate histogram features across slices
        hist_features = []
        for slice_img in volume:
            hist = cv2.calcHist([slice_img], [0], None, [HISTOGRAM_BIN_COUNT], [0, 256])
            hist = hist.flatten() / slice_img.size  # Normalize
            hist_features.append(hist)
        
        hist_mean = np.mean(hist_features, axis=0)
        hist_std = np.std(hist_features, axis=0)
        
        # Store histogram bin values
        for i in range(len(hist_mean)):
            features[f'hist_bin_{i}_mean'] = hist_mean[i]
            features[f'hist_bin_{i}_std'] = hist_std[i]
        
        # Compute histogram statistical measures
        for slice_img in volume:
            hist = cv2.calcHist([slice_img], [0], None, [256], [0, 256]).flatten()
            # Normalize histogram
            hist = hist / np.sum(hist)
            
            # Calculate statistical moments
            mean = np.sum(hist * np.arange(256))
            var = np.sum(hist * (np.arange(256) - mean)**2)
            std = np.sqrt(var)
            
            # Calculate skewness and kurtosis
            skewness = np.sum(hist * ((np.arange(256) - mean) / std)**3) if std > 0 else 0
            kurtosis = np.sum(hist * ((np.arange(256) - mean) / std)**4) if std > 0 else 0
            
            features['hist_mean'] = mean
            features['hist_std'] = std
            features['hist_skewness'] = skewness
            features['hist_kurtosis'] = kurtosis
            
            # Only process one slice for these features (middle slice)
            break
        
        # ------- Wavelet features -------
        # Extract wavelet features from a subset of slices
        middle_slice = volume[len(volume) // 2]
        
        # 2D wavelet transform
        coeffs = pywt.wavedec2(middle_slice, WAVELET_TYPE, level=WAVELET_LEVEL)
        cA3, (cH3, cV3, cD3), (cH2, cV2, cD2), (cH1, cV1, cD1) = coeffs
        
        # Calculate statistics for each coefficient set
        for name, coeff in [
            ('ca3', cA3), ('ch3', cH3), ('cv3', cV3), ('cd3', cD3),
            ('ch2', cH2), ('cv2', cV2), ('cd2', cD2),
            ('ch1', cH1), ('cv1', cV1), ('cd1', cD1)
        ]:
            features[f'wavelet_{name}_mean'] = np.mean(coeff)
            features[f'wavelet_{name}_std'] = np.std(coeff)
            features[f'wavelet_{name}_energy'] = np.sum(coeff**2)
            features[f'wavelet_{name}_entropy'] = -np.sum(coeff**2 * np.log2(coeff**2 + 1e-10))
        
        # ------- Anatomical features -------
        # Extract lobe-specific scores from mock data
        features['right_upper_lobe'] = parse_lobe_score(case['statistics'].get('right upper lobe', '0%'))
        features['right_middle_lobe'] = parse_lobe_score(case['statistics'].get('right middle lobe', '0%'))
        features['right_lower_lobe'] = parse_lobe_score(case['statistics'].get('right lower lobe', '0%'))
        features['left_upper_lobe'] = parse_lobe_score(case['statistics'].get('left upeer lobe', '0%'))
        features['left_lower_lobe'] = parse_lobe_score(case['statistics'].get('left lower lobe', '0%'))
        
        # Also add the numeric scores if available
        features['right_upper_lobe_score'] = case['statistics'].get('right upper lobe_1', 0)
        features['right_middle_lobe_score'] = case['statistics'].get('right middle lobe_1', 0)
        features['right_lower_lobe_score'] = case['statistics'].get('right lower lobe_1', 0)
        features['left_upper_lobe_score'] = case['statistics'].get('left upeer lobe_1', 0)
        features['left_lower_lobe_score'] = case['statistics'].get('left lower lobe_1', 0)
        
        # ------- Interaction features -------
        # Create interaction features
        features['total_lobe_involvement'] = (
            features['right_upper_lobe'] +
            features['right_middle_lobe'] +
            features['right_lower_lobe'] +
            features['left_upper_lobe'] +
            features['left_lower_lobe']
        )
        
        features['total_lobe_score'] = (
            features['right_upper_lobe_score'] +
            features['right_middle_lobe_score'] +
            features['right_lower_lobe_score'] +
            features['left_upper_lobe_score'] +
            features['left_lower_lobe_score']
        )
        
        # Compute ratio of affected lobes
        affected_lobes = sum([
            features['right_upper_lobe_score'] > 0,
            features['right_middle_lobe_score'] > 0,
            features['right_lower_lobe_score'] > 0,
            features['left_upper_lobe_score'] > 0,
            features['left_lower_lobe_score'] > 0
        ])
        features['affected_lobe_ratio'] = affected_lobes / 5.0
        
        # Compute white pixel to age ratio
        if features['age'] > 0:
            features['white_pixel_age_ratio'] = features['white_pixel_mean'] / features['age']
        else:
            features['white_pixel_age_ratio'] = 0
        
        # Combined texture and edge feature
        features['texture_edge_product'] = features['texture_contrast_mean'] * features['edge_density_mean'] if 'texture_contrast_mean' in features else 0
        
        # Verify that all expected features are present
        is_valid, missing_features = verify_feature_extraction(features)
        if not is_valid:
            logger.warning(f"New prediction: Missing {len(missing_features)} features")
            # Fill in any missing features with zeros to ensure compatibility
            for feature in missing_features:
                features[feature] = 0
                logger.info(f"Added missing feature {feature} with default value 0")
        
        logger.info(f"Successfully extracted {len(features)} features for new prediction")
        return features
        
    except Exception as e:
        logger.error(f"Error processing new prediction: {e}")
        import traceback
        logger.error(traceback.format_exc())
        return None 