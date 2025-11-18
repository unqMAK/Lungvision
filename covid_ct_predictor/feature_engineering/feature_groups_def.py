import pandas as pd
import logging

logger = logging.getLogger(__name__)

def define_feature_groups(feature_cols):
    """
    Define feature groups based on naming conventions in feature column names.
    
    Args:
        feature_cols: List of feature column names
    
    Returns:
        Dictionary mapping group names to lists of feature columns
    """
    feature_groups = {
        'demographic': [col for col in feature_cols if any(x in col for x in ['age', 'gender'])],
        'white_pixel': [col for col in feature_cols if 'white_pixel' in col],
        'edge': [col for col in feature_cols if 'edge' in col],
        'texture': [col for col in feature_cols if 'texture' in col],
        'histogram': [col for col in feature_cols if 'hist' in col],
        'wavelet': [col for col in feature_cols if 'wavelet' in col],
        'anatomical': [col for col in feature_cols if any(x in col for x in ['lobe', 'score'])],
        'interaction': [col for col in feature_cols if any(x in col for x in ['ratio', 'product'])],
    }
    
    # Define misc as columns not in any other group
    all_assigned = []
    for group, features in feature_groups.items():
        all_assigned.extend(features)
    
    feature_groups['misc'] = [col for col in feature_cols if col not in all_assigned]
    
    # Log feature group statistics
    for group, features in feature_groups.items():
        logger.info(f"{group}: {len(features)} features")
    
    return feature_groups

def get_feature_group_mapping(feature_cols):
    """
    Create a mapping of feature -> group for fast lookups.
    
    Args:
        feature_cols: List of feature column names
        
    Returns:
        Dictionary mapping feature names to their group
    """
    groups = define_feature_groups(feature_cols)
    feature_to_group = {}
    
    for group, features in groups.items():
        for feature in features:
            feature_to_group[feature] = group
    
    return feature_to_group 