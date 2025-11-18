import multiprocessing

# ------------------------- Constants and Configuration -------------------------
MAX_WORKERS = multiprocessing.cpu_count()  # Use all CPU cores
RANDOM_STATE = 42
MODEL_CHECKPOINT_DIR = "model_checkpoints"
RESULTS_DIR = "results"

# Feature extraction parameters
WHITE_PIXEL_THRESHOLD = 180  # Threshold for white pixel detection
EDGE_DETECTION_LOW_THRESHOLD = 100  # Low threshold for Canny edge detection
EDGE_DETECTION_HIGH_THRESHOLD = 200  # High threshold for Canny edge detection
TEXTURE_ANALYSIS_SLICE_COUNT = 11  # Number of slices to analyze for texture (middle +/- 5)
TEXTURE_NORMALIZATION_FACTOR = 32  # Factor for normalizing texture analysis (8 levels)
HISTOGRAM_BIN_COUNT = 32  # Number of bins for histogram features
WAVELET_TYPE = 'db1'  # Wavelet type for wavelet transform
WAVELET_LEVEL = 3  # Wavelet decomposition level

# Map severity to class indices and back
SEVERITY_MAPPING = {
    'normal': 0,
    'mild': 1,
    'moderate': 2,
    'severe': 3
}
REVERSE_SEVERITY_MAPPING = {v: k for k, v in SEVERITY_MAPPING.items()}

# Comprehensive list of features used in training models
ALL_TRAINING_FEATURE_COLUMNS = [
    # Demographic features
    'age', 'gender_male', 'gender_female', 'total_ct_score', 'total_slices',
    
    # White pixel features
    'white_pixel_mean', 'white_pixel_std', 'white_pixel_max', 'white_pixel_min',
    'white_pixel_median', 'white_pixel_q1', 'white_pixel_q3', 'white_pixel_iqr',
    
    # Edge features
    'edge_density_mean', 'edge_density_std', 'edge_density_max', 
    'edge_density_min', 'edge_density_median',
    
    # Texture features
    'texture_contrast_mean', 'texture_contrast_std', 'texture_contrast_max', 'texture_contrast_min',
    'texture_dissimilarity_mean', 'texture_dissimilarity_std', 'texture_dissimilarity_max', 'texture_dissimilarity_min',
    'texture_homogeneity_mean', 'texture_homogeneity_std', 'texture_homogeneity_max', 'texture_homogeneity_min',
    'texture_energy_mean', 'texture_energy_std', 'texture_energy_max', 'texture_energy_min',
    'texture_correlation_mean', 'texture_correlation_std', 'texture_correlation_max', 'texture_correlation_min',
    
    # Histogram features
    'hist_bin_0_mean', 'hist_bin_1_mean', 'hist_bin_2_mean', 'hist_bin_3_mean', 
    'hist_bin_4_mean', 'hist_bin_5_mean', 'hist_bin_6_mean', 'hist_bin_7_mean',
    'hist_bin_8_mean', 'hist_bin_9_mean', 'hist_bin_10_mean', 'hist_bin_11_mean',
    'hist_bin_12_mean', 'hist_bin_13_mean', 'hist_bin_14_mean', 'hist_bin_15_mean',
    'hist_bin_16_mean', 'hist_bin_17_mean', 'hist_bin_18_mean', 'hist_bin_19_mean',
    'hist_bin_20_mean', 'hist_bin_21_mean', 'hist_bin_22_mean', 'hist_bin_23_mean',
    'hist_bin_24_mean', 'hist_bin_25_mean', 'hist_bin_26_mean', 'hist_bin_27_mean',
    'hist_bin_28_mean', 'hist_bin_29_mean', 'hist_bin_30_mean', 'hist_bin_31_mean',
    'hist_bin_0_std', 'hist_bin_1_std', 'hist_bin_2_std', 'hist_bin_3_std',
    'hist_bin_4_std', 'hist_bin_5_std', 'hist_bin_6_std', 'hist_bin_7_std',
    'hist_bin_8_std', 'hist_bin_9_std', 'hist_bin_10_std', 'hist_bin_11_std',
    'hist_bin_12_std', 'hist_bin_13_std', 'hist_bin_14_std', 'hist_bin_15_std',
    'hist_bin_16_std', 'hist_bin_17_std', 'hist_bin_18_std', 'hist_bin_19_std',
    'hist_bin_20_std', 'hist_bin_21_std', 'hist_bin_22_std', 'hist_bin_23_std',
    'hist_bin_24_std', 'hist_bin_25_std', 'hist_bin_26_std', 'hist_bin_27_std',
    'hist_bin_28_std', 'hist_bin_29_std', 'hist_bin_30_std', 'hist_bin_31_std',
    'hist_mean', 'hist_std', 'hist_skewness', 'hist_kurtosis',
    
    # Wavelet features
    'wavelet_ca3_mean', 'wavelet_ca3_std', 'wavelet_ca3_energy', 'wavelet_ca3_entropy',
    'wavelet_ch3_mean', 'wavelet_ch3_std', 'wavelet_ch3_energy', 'wavelet_ch3_entropy',
    'wavelet_cv3_mean', 'wavelet_cv3_std', 'wavelet_cv3_energy', 'wavelet_cv3_entropy',
    'wavelet_cd3_mean', 'wavelet_cd3_std', 'wavelet_cd3_energy', 'wavelet_cd3_entropy',
    'wavelet_ch2_mean', 'wavelet_ch2_std', 'wavelet_ch2_energy', 'wavelet_ch2_entropy',
    'wavelet_cv2_mean', 'wavelet_cv2_std', 'wavelet_cv2_energy', 'wavelet_cv2_entropy',
    'wavelet_cd2_mean', 'wavelet_cd2_std', 'wavelet_cd2_energy', 'wavelet_cd2_entropy',
    'wavelet_ch1_mean', 'wavelet_ch1_std', 'wavelet_ch1_energy', 'wavelet_ch1_entropy',
    'wavelet_cv1_mean', 'wavelet_cv1_std', 'wavelet_cv1_energy', 'wavelet_cv1_entropy',
    'wavelet_cd1_mean', 'wavelet_cd1_std', 'wavelet_cd1_energy', 'wavelet_cd1_entropy',
    
    # Anatomical features
    'right_upper_lobe', 'right_middle_lobe', 'right_lower_lobe', 'left_upper_lobe', 'left_lower_lobe',
    'right_upper_lobe_score', 'right_middle_lobe_score', 'right_lower_lobe_score',
    'left_upper_lobe_score', 'left_lower_lobe_score',
    
    # Interaction features
    'total_lobe_involvement', 'total_lobe_score', 'affected_lobe_ratio',
    'white_pixel_age_ratio', 'texture_edge_product'
] 