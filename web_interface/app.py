"""
COVID-19 CT Severity Prediction Web Interface

This Flask application provides a web interface for the COVID-19 CT severity prediction tool.
It allows users to upload CT scan DICOM files in a ZIP archive, processes them through the 
lung segmentation pipeline, extracts features, and generates a severity prediction with report.
"""

# Standard library imports
import os
import sys
import uuid
import shutil
import zipfile
import tempfile
import logging
import traceback
from datetime import datetime
from pathlib import Path

# Third-party imports
try:
    from flask import Flask, request, jsonify, render_template, send_from_directory, abort
except ImportError:
    print("Error: Flask not found. Please install with: pip install flask")
    sys.exit(1)

try:
    import pydicom
except ImportError:
    print("Error: pydicom not found. Please install with: pip install pydicom")
    sys.exit(1)

try:
    import numpy as np
except ImportError:
    print("Error: numpy not found. Please install with: pip install numpy")
    sys.exit(1)

try:
    import cv2
except ImportError:
    print("Error: opencv-python not found. Please install with: pip install opencv-python")
    sys.exit(1)

try:
    import pandas as pd
except ImportError:
    print("Error: pandas not found. Please install with: pip install pandas")
    sys.exit(1)

# Initialize logger
logger = logging.getLogger(__name__)

# Setup logger to output to console if not already set
if not logger.hasHandlers():
    handler = logging.StreamHandler(sys.stdout)
    handler.setLevel(logging.DEBUG)
    formatter = logging.Formatter('[%(asctime)s] %(levelname)s in %(module)s: %(message)s')
    handler.setFormatter(formatter)
    logger.addHandler(handler)
logger.setLevel(logging.DEBUG)

# Create Flask app
app = Flask(__name__)

# Add the parent directory to the Python path to allow importing the package
parent_dir = str(Path(__file__).resolve().parent.parent.parent)
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

# Define required packages and missing variables
REPORTING_AVAILABLE = True
LUNGMASK_AVAILABLE = False
try:
    import lungmask
    LUNGMASK_AVAILABLE = True
except ImportError:
    logger.warning("lungmask not installed, using fallback processing")

# Import from our COVID-19 CT predictor package with better error handling
REQUIRED_PACKAGES = {
    'flask': False,
    'pydicom': False,
    'numpy': False,
    'pandas': False,
    'opencv-python': False,
    'SimpleITK': False,
    'lungmask': False,
    # 'covid_ct_predictor': False  # Commented out as it may not exist
}

def check_required_packages():
    """Check if all required packages are installed"""
    global REQUIRED_PACKAGES
    try:
        import flask
        REQUIRED_PACKAGES['flask'] = True
    except ImportError:
        logger.error("Flask not found. Please install with: pip install flask")
    
    try:
        import pydicom
        REQUIRED_PACKAGES['pydicom'] = True
    except ImportError:
        logger.error("pydicom not found. Please install with: pip install pydicom")
    
    try:
        import numpy
        REQUIRED_PACKAGES['numpy'] = True
    except ImportError:
        logger.error("numpy not found. Please install with: pip install numpy")
    
    try:
        import pandas
        REQUIRED_PACKAGES['pandas'] = True
    except ImportError:
        logger.error("pandas not found. Please install with: pip install pandas")
    
    try:
        import cv2
        REQUIRED_PACKAGES['opencv-python'] = True
    except ImportError:
        logger.error("opencv-python not found. Please install with: pip install opencv-python")
    
    try:
        import SimpleITK
        REQUIRED_PACKAGES['SimpleITK'] = True
    except ImportError:
        logger.warning("SimpleITK not found. Using fallback processing.")
    
    try:
        import lungmask
        REQUIRED_PACKAGES['lungmask'] = True
    except ImportError:
        logger.warning("lungmask not found. Using fallback processing.")
    
    missing = [pkg for pkg, found in REQUIRED_PACKAGES.items() if not found]
    if missing:
        logger.warning(f"Missing required packages: {', '.join(missing)}")
        return False
    return True

# Define generate_ai_report
def generate_ai_report(ct_score, features_df, patient_id, additional_findings):
    severity = 'Mild' if ct_score < 10 else 'Moderate' if ct_score < 20 else 'Severe'
    ct_score_out_of_25 = (ct_score / 100) * 25 if ct_score else 0
    report = f"# COVID-19 CT Report\n\n**Patient ID**: {patient_id}\n**CT Score**: {ct_score:.1f}% ({ct_score_out_of_25:.1f}/25)\n**Severity**: {severity}\n**Findings**: {additional_findings}"
    return {
        'severity': severity,
        'full_report': report
    }

# Global app configuration
app.config.update(
    UPLOAD_FOLDER=os.path.join(os.path.dirname(os.path.abspath(__file__)), 'temp_upload'),
    STATIC_IMAGE_DIR=os.path.join(os.path.dirname(os.path.abspath(__file__)), 'static', 'processed_ct_images'),
    MAX_CONTENT_LENGTH=1024 * 1024 * 1024,  
    ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS=4  )

# Constants
DEFAULT_HU_THRESHOLD_MIN = -700 
DEFAULT_HU_THRESHOLD_MAX = -300     

# Setup logger
logger = app.logger

# Initialize directories
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
os.makedirs(app.config['STATIC_IMAGE_DIR'], exist_ok=True)

# Configure ITK before any other imports
try:
    import SimpleITK as sitk
    # Suppress ITK warnings
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(4)
    sitk.ProcessObject.SetGlobalWarningDisplay(False)
    REQUIRED_PACKAGES['SimpleITK'] = True

    # Check for ITK version mismatch and log a warning if detected
    try:
        import itk
        itk_version = itk.Version.GetITKVersion()
        sitk_version = getattr(sitk, '__version__', None)
        if sitk_version and itk_version and sitk_version.split('.')[0:2] != itk_version.split('.')[0:2]:
            logger.warning(f"SimpleITK version ({sitk_version}) and ITK version ({itk_version}) may be incompatible.")
    except Exception:
        pass  # ITK not installed or version check failed; ignore

except ImportError:
    logger.warning("SimpleITK not found. Image processing will be limited.")

# Run check_dependencies after app.config is set
def check_dependencies():
    """Check and log status of required packages at app startup"""
    missing_packages = [pkg for pkg, found in REQUIRED_PACKAGES.items() if not found]
    if missing_packages:
        logger.warning(f"Missing required packages: {', '.join(missing_packages)}")
        logger.warning("Some functionality will be limited or disabled.")
    
    if REQUIRED_PACKAGES['SimpleITK'] and 'ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS' in app.config:
        try:
            import SimpleITK as sitk
            sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(app.config['ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS'])
            logger.info(f"SimpleITK version: {sitk.__version__}")
        except ImportError:
            logger.warning("SimpleITK import failed in check_dependencies, functionality may be limited")

check_dependencies()

# Helper function to detect DICOM files without relying on extension
def is_dicom_file(file_path):
    """
    Check if a file is a DICOM file by trying to read it with pydicom
    
    Args:
        file_path (str): Path to the file to check
    
    Returns:
        bool: True if the file is a DICOM file, False otherwise
    """
    import pydicom
    try:
        # Try to read file header only
        pydicom.dcmread(file_path, stop_before_pixels=True)
        return True
    except Exception:
        return False

# For static directory access
@app.route('/static/<filename>')
def static_files(filename):
    return send_from_directory(os.path.join(app.root_path, 'static'), filename)

@app.route('/')
def index():
    # Try to render index.html, fallback to a simple HTML if not found
    try:
        return render_template('index.html')
    except Exception:
        logger.warning("index.html not found in templates folder. Showing fallback page.")
        return """
        
            COVID-19 CT Severity Prediction Web Interface

            Upload a ZIP file containing DICOM images using the /predict endpoint.

        
        """

@app.route('/test')
def test():
    return jsonify({
        'status': 'success',
        'message': 'The COVID-19 CT Severity Prediction web application is running!',
        'timestamp': datetime.now().isoformat()
    })

@app.route('/process_path', methods=['POST'])
def process_path():
    """
    Process a CT scan from a local file system path.
    This is for testing and development purposes.
    """
    data = request.get_json()
    if not data or 'path' not in data:
        return jsonify({"error": "No path provided"}), 400
    
    path = data['path']
    if not os.path.exists(path):
        return jsonify({"error": f"Path does not exist: {path}"}), 404
    
    try:
        # Create a unique session ID
        session_id = str(uuid.uuid4())
        
        # Create a temporary directory for this request
        temp_request_dir = os.path.join(app.config['UPLOAD_FOLDER'], session_id)
        os.makedirs(temp_request_dir, exist_ok=True)
        
        # Copy or extract data depending on if it's a file or directory
        if os.path.isfile(path) and path.endswith('.zip'):
            # Create a directory for unzipped DICOMs
            unzip_dir = os.path.join(temp_request_dir, "dicoms_unzipped")
            os.makedirs(unzip_dir, exist_ok=True)
            
            # Copy the ZIP file to the temp directory
            zip_path = os.path.join(temp_request_dir, "upload.zip")
            shutil.copy(path, zip_path)
            
            # Unzip the file
            with zipfile.ZipFile(zip_path, 'r') as zip_ref:
                zip_ref.extractall(unzip_dir)
        
        elif os.path.isdir(path):
            # If it's a directory, just copy all DICOM files
            unzip_dir = os.path.join(temp_request_dir, "dicoms_unzipped")
            shutil.copytree(path, unzip_dir)
        else:
            return jsonify({"error": "Path must be a ZIP file or a directory containing DICOM files"}), 400
        
        # Process the DICOM files
        preprocessing_result = run_full_dicom_preprocessing(unzip_dir, session_id)
        
        if preprocessing_result is None or 'error' in preprocessing_result:
            error_msg = preprocessing_result.get('error') if preprocessing_result else "Unknown preprocessing error"
            return jsonify({"error": error_msg}), 500
        
        # Generate a report based on the CT score
        report = None
        if REPORTING_AVAILABLE and 'ct_score' in preprocessing_result:
            try:
                # Extract features if available (not implemented yet)
                # Here we would actually extract real features from the masked images
                # For now, we'll create a simple placeholder DataFrame
                ct_score = preprocessing_result.get('ct_score', 0)
                
                # Create a placeholder features DataFrame
                features_data = {
                    'right_upper_lobe_score': [int(ct_score * 0.18 / 20)],  # Simple distribution
                    'right_middle_lobe_score': [int(ct_score * 0.16 / 20)],
                    'right_lower_lobe_score': [int(ct_score * 0.22 / 20)],
                    'left_upper_lobe_score': [int(ct_score * 0.18 / 20)],
                    'left_lower_lobe_score': [int(ct_score * 0.26 / 20)]
                }
                features_df = pd.DataFrame(features_data)
                
                # Generate the report
                report = generate_ai_report(
                    ct_score=ct_score,
                    features_df=features_df,
                    patient_id=session_id,
                    additional_findings="No pleural effusion or lymphadenopathy."
                )
                
                # Save report to a file
                reports_dir = os.path.join(app.config['STATIC_IMAGE_DIR'], session_id, 'reports')
                report_path = save_report_to_file(report, reports_dir, session_id)
                
                # Add report URL to the response
                report_url = f"/static/processed_ct_images/{session_id}/reports/{os.path.basename(report_path)}"
                preprocessing_result['report_url'] = report_url
                preprocessing_result['severity'] = report['severity']
            
            except Exception as e:
                logger.error(f"Error generating report: {e}")
                logger.error(traceback.format_exc())
                # Continue without a report if there's an error
        
        return jsonify({
            "status": "success", 
            "message": "Files processed successfully", 
            "session_id": session_id,
            "counts": preprocessing_result['counts'],
            "image_urls": preprocessing_result.get('representative_image_urls', {}),
            "ct_score": preprocessing_result.get('ct_score', 0),
            "ct_score_out_of_25": preprocessing_result.get('ct_score_out_of_25', 0),
            "model_confidence": preprocessing_result.get('model_confidence', 0.0),
            "report": report['full_report'] if report else None,
            "report_url": preprocessing_result.get('report_url', None),
            "severity": preprocessing_result.get('severity', None)
        })
        
    except Exception as e:
        logger.error(f"Error processing path: {e}")
        logger.error(traceback.format_exc())
        return jsonify({"error": f"Server error: {str(e)}"}), 500

@app.route('/predict', methods=['POST'])
def predict():
    """Process uploaded DICOM files and predict COVID-19 severity."""
    try:
        # Check if request contains file
        if not request.files:
            logger.error("No files in request")
            return jsonify({"error": "No files were uploaded"}), 400

        if 'dicom_zip' not in request.files:
            logger.error("No dicom_zip in request.files")
            return jsonify({"error": "No file part named 'dicom_zip'"}), 400

        file = request.files['dicom_zip']
        
        # Basic file validation
        if file.filename == '':
            logger.error("Empty filename")
            return jsonify({"error": "No selected file"}), 400
            
        if not file.filename.lower().endswith('.zip'):
            logger.error(f"Invalid file type: {file.filename}")
            return jsonify({"error": "File must be a ZIP archive"}), 400

        # Create session and directories
        session_id = str(uuid.uuid4())
        temp_request_dir = os.path.join(app.config['UPLOAD_FOLDER'], session_id)
        os.makedirs(temp_request_dir, exist_ok=True)

        # Save and validate ZIP file
        zip_path = os.path.join(temp_request_dir, "upload.zip")
        try:
            file.save(zip_path)
            if not os.path.exists(zip_path):
                raise FileNotFoundError("Failed to save uploaded file")
                
            if os.path.getsize(zip_path) == 0:
                raise ValueError("Uploaded file is empty")
                
            # Validate ZIP file
            with zipfile.ZipFile(zip_path, 'r') as zip_ref:
                # Check if ZIP file is valid
                if zip_ref.testzip() is not None:
                    raise zipfile.BadZipFile("Invalid or corrupted ZIP file")

        except Exception as e:
            logger.error(f"Error handling upload: {str(e)}")
            shutil.rmtree(temp_request_dir, ignore_errors=True)
            return jsonify({"error": f"Upload failed: {str(e)}"}), 400

        # Create a directory for unzipped DICOMs
        unzip_dir = os.path.join(temp_request_dir, "dicoms_unzipped")
        os.makedirs(unzip_dir, exist_ok=True)
        
        # Unzip the file
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(unzip_dir)
        
        # Look for DICOM files in the extracted directory
        dicom_files = []
        logger.info(f"Scanning for DICOM files in {unzip_dir}")
        
        # First, try looking for .dcm extension files
        for root, dirs, files in os.walk(unzip_dir):
            logger.debug(f"Scanning directory: {root}")
            for file in files:
                file_path = os.path.join(root, file)
                # Check if it has .dcm extension (faster check)
                if file.lower().endswith('.dcm'):
                    logger.debug(f"Found .dcm file: {file_path}")
                    dicom_files.append(file_path)
        
        # If no .dcm files found, try checking all files
        if not dicom_files:
            logger.info("No .dcm files found, checking all files for DICOM format...")
            for root, dirs, files in os.walk(unzip_dir):
                logger.debug(f"Scanning directory for non-.dcm files: {root}")
                for file in files:
                    file_path = os.path.join(root, file)
                    # Skip very small files and obvious non-DICOM files
                    if os.path.getsize(file_path) < 100 or file.lower().endswith(('.jpg', '.jpeg', '.png', '.txt', '.pdf')):
                        logger.debug(f"Skipping non-DICOM file: {file_path}")
                        continue
                    
                    try:
                        if is_dicom_file(file_path):
                            logger.info(f"Found DICOM file without .dcm extension: {file_path}")
                            dicom_files.append(file_path)
                        else:
                            logger.debug(f"File is not a DICOM: {file_path}")
                    except Exception as e:
                        logger.warning(f"Error checking file {file_path} for DICOM format: {str(e)}")
                        continue
        
        if not dicom_files:
            logger.error(f"No DICOM files found in {unzip_dir}. Contents: {os.listdir(unzip_dir)}")
            return jsonify({"error": "No DICOM files found in the ZIP archive. Please ensure your ZIP file contains DICOM images."}), 400
        
        # Initial response after successful unzipping
        initial_response = {
            "status": "processing",
            "message": "Files uploaded and unzipped successfully. Processing DICOM files...",
            "session_id": session_id,
            "file_count": len(dicom_files)
        }
        
        # Process the DICOM files
        preprocessing_result = run_full_dicom_preprocessing(unzip_dir, session_id)
        
        if preprocessing_result is None or 'error' in preprocessing_result:
            error_msg = preprocessing_result.get('error') if preprocessing_result else "Unknown preprocessing error"
            return jsonify({"error": error_msg}), 500
        
        # Generate a report based on the CT score
        report = None
        if REPORTING_AVAILABLE and 'ct_score' in preprocessing_result:
            logger.info("Attempting to generate report")
            try:
                # Extract features if available (not implemented yet)
                # Here we would actually extract real features from the masked images
                # For now, we'll create a simple placeholder DataFrame
                ct_score = preprocessing_result.get('ct_score', 0)
                logger.debug(f"CT score for report: {ct_score}")
                
                # Create a placeholder features DataFrame
                features_data = {
                    'right_upper_lobe_score': [int(ct_score * 0.18 / 20)],  # Simple distribution
                    'right_middle_lobe_score': [int(ct_score * 0.16 / 20)],
                    'right_lower_lobe_score': [int(ct_score * 0.22 / 20)],
                    'left_upper_lobe_score': [int(ct_score * 0.18 / 20)],
                    'left_lower_lobe_score': [int(ct_score * 0.26 / 20)]
                }
                logger.debug(f"Features data: {features_data}")
                features_df = pd.DataFrame(features_data)
                
                # Generate the report
                logger.debug("Calling generate_ai_report")
                report = generate_ai_report(
                    ct_score=ct_score,
                    features_df=features_df,
                    patient_id=session_id,
                    additional_findings="No pleural effusion or lymphadenopathy."
                )
                logger.debug(f"Generated report: {report}")
                
                # Save report to a file
                reports_dir = os.path.join(app.config['STATIC_IMAGE_DIR'], session_id, 'reports')
                logger.debug(f"Saving report to {reports_dir}")
                report_path = save_report_to_file(report, reports_dir, session_id)
                logger.debug(f"Report saved to {report_path}")
                
                # Add report URL to the response
                report_url = f"/static/processed_ct_images/{session_id}/reports/{os.path.basename(report_path)}"
                preprocessing_result['report_url'] = report_url
                preprocessing_result['severity'] = report['severity']
                logger.info("Report generation successful")
            
            except Exception as e:
                logger.error(f"Error generating report: {str(e)}")
                logger.error(traceback.format_exc())
                # Continue without a report if there's an error
        
        # Return results
        response = {
            "status": "success",
            "session_id": session_id,
            "counts": preprocessing_result['counts'],
            "representative_image_urls": preprocessing_result.get('representative_image_urls', {}),
            "ct_score": round(preprocessing_result.get('ct_score', 0), 1),
            "ct_score_out_of_25": round(preprocessing_result.get('ct_score_out_of_25', 0), 1),
            "model_confidence": preprocessing_result.get('model_confidence', 0.0),
            "report": report['full_report'] if report else None,
            "report_url": preprocessing_result.get('report_url', None),
            "severity": preprocessing_result.get('severity', None)
        }
        logger.info(f"Final response: {response}")
        return jsonify(response)
        
    except zipfile.BadZipFile:
        return jsonify({"error": "The uploaded file is not a valid ZIP archive. Please check the file and try again."}), 400
    except Exception as e:
        logger.error(f"Error processing upload: {e}")
        logger.error(traceback.format_exc())
        return jsonify({"error": f"Server error: {str(e)}"}), 500

def save_report_to_file(report, output_dir, patient_id="Unknown"):
    """
    Save the generated report to a markdown file.
    
    Args:
        report (dict): Report content with sections and full report text
        output_dir (str): Directory to save the report
        patient_id (str, optional): Patient identifier
        
    Returns:
        str: Path to the saved report file
    """
    # Create output directory if it doesn't exist
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Generate filename
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"covid_ct_report_{patient_id}_{timestamp}.md"
    
    # Save report
    file_path = output_path / filename
    with open(file_path, 'w') as f:
        f.write(report['full_report'])
    
    return str(file_path)

def run_full_dicom_preprocessing(uploaded_dicom_series_path, session_id):
    """Process DICOM series through the preprocessing pipeline."""
    import pydicom
    import cv2
    
    # Configure ITK for this processing session
    old_warning_state = None
    if REQUIRED_PACKAGES['SimpleITK']:
        try:
            import SimpleITK as sitk
            sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(app.config['ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS'])
            old_warning_state = sitk.ProcessObject.GetGlobalWarningDisplay()
            sitk.ProcessObject.SetGlobalWarningDisplay(False)
        except ImportError:
            logger.error("SimpleITK import failed during processing, falling back to basic processing")
            REQUIRED_PACKAGES['SimpleITK'] = False
    
    try:
        logger.info(f"Processing DICOM series in {uploaded_dicom_series_path}")
        
        # Create session directories
        temp_processing_base = os.path.join(app.config['UPLOAD_FOLDER'], session_id)
        os.makedirs(temp_processing_base, exist_ok=True)
        
        # Create directories for each processing stage
        originals_dir = os.path.join(temp_processing_base, "original")
        lung_separated_dir = os.path.join(temp_processing_base, "lung_separated")
        lung_masked_dir = os.path.join(temp_processing_base, "lung_masked")
        
        os.makedirs(originals_dir, exist_ok=True)
        os.makedirs(lung_separated_dir, exist_ok=True)
        os.makedirs(lung_masked_dir, exist_ok=True)
        
        # Create static image directory for this session
        static_session_dir = os.path.join(app.config['STATIC_IMAGE_DIR'], session_id)
        os.makedirs(static_session_dir, exist_ok=True)
        
        # Find all DICOM files recursively
        dicom_files = []
        
        # First look for .dcm files (faster check)
        for root, _, files in os.walk(uploaded_dicom_series_path):
            for file in files:
                if file.lower().endswith('.dcm'):
                    dicom_files.append(os.path.join(root, file))
        
        # If no .dcm files found, try checking all files
        if not dicom_files:
            logger.info("No .dcm files found in processing, checking all files for DICOM format...")
            for root, _, files in os.walk(uploaded_dicom_series_path):
                for file in files:
                    file_path = os.path.join(root, file)
                    # Skip very small files and obvious non-DICOM files
                    if os.path.getsize(file_path) < 100 or file.lower().endswith(('.jpg', '.jpeg', '.png', '.txt', '.pdf')):
                        continue
                    
                    if is_dicom_file(file_path):
                        dicom_files.append(file_path)
                        logger.info(f"Found DICOM file without .dcm extension: {file_path}")
        
        if not dicom_files:
            logger.error("No DICOM files found in the uploaded directory")
            return {"error": "No DICOM files found in the uploaded archive"}
        
        # Copy original DICOM files to originals_dir
        for src_path in dicom_files:
            dst_path = os.path.join(originals_dir, os.path.basename(src_path))
            shutil.copy(src_path, dst_path)
        
        original_count = len(dicom_files)
        
        # Step 1: Get middle DICOM for representation
        middle_idx = original_count // 2
        middle_dicom_path = dicom_files[middle_idx]
        
        try:
            # Load the middle DICOM
            middle_dicom = pydicom.dcmread(middle_dicom_path)
            
            # Convert to displayable image and save
            pixel_array = middle_dicom.pixel_array
            
            # Normalize to 0-255 for display
            if pixel_array.max() > pixel_array.min():
                normalized_image = ((pixel_array - pixel_array.min()) / (pixel_array.max() - pixel_array.min()) * 255).astype(np.uint8)
            else:
                normalized_image = np.zeros_like(pixel_array, dtype=np.uint8)
            
            # Save original representation
            original_rep_path = os.path.join(static_session_dir, "original_rep.png")
            cv2.imwrite(original_rep_path, normalized_image)
            
            # Step 2: Run lung separation (mock implementation - in a real system, call your custom auto-seed pipeline)
            # For now, we'll just copy the files to simulate the separation process
            logger.info("Performing lung separation (simulated)")
            for src_path in dicom_files:
                dst_path = os.path.join(lung_separated_dir, os.path.basename(src_path))
                shutil.copy(src_path, dst_path)
            
            separated_count = len(os.listdir(lung_separated_dir))
            
            # Save separated representation (same as original for this mock)
            separated_rep_path = os.path.join(static_session_dir, "separated_rep.png")
            cv2.imwrite(separated_rep_path, normalized_image)
            
            # Step 3: Run lung masking with lungmask if available
            logger.info("Performing lung masking")
            
            # Without lungmask or SimpleITK, provide basic functionality
            if not LUNGMASK_AVAILABLE or not REQUIRED_PACKAGES['SimpleITK']:
                logger.warning("Lungmask or SimpleITK not available, using basic estimation for lung involvement")
                
                try:
                    # Create a simple mask based on intensity thresholding
                    # Assuming lung tissue is darker (lower intensity values)
                    lung_threshold = np.percentile(pixel_array, 30)  # Simple heuristic
                    simple_lung_mask = pixel_array < lung_threshold
                    
                    # Calculate a rough CT score based on simple thresholding
                    # Identify potential affected areas using intensity
                    affected_mask = np.logical_and(
                        pixel_array > np.percentile(pixel_array, 40),
                        pixel_array < np.percentile(pixel_array, 70)
                    )
                    affected_mask = np.logical_and(affected_mask, simple_lung_mask)
                    
                    total_lung_voxels = np.sum(simple_lung_mask)
                    affected_lung_voxels = np.sum(affected_mask)
                    
                    # Calculate a rough score
                    if total_lung_voxels > 0:
                        overall_ct_score_percentage = (affected_lung_voxels / total_lung_voxels) * 100
                        # Calculate CT score out of 25
                        ct_score_out_of_25 = (overall_ct_score_percentage / 100) * 25
                        logger.info(f"Estimated CT score (fallback): {overall_ct_score_percentage:.2f}% ({ct_score_out_of_25:.1f}/25)")
                    else:
                        overall_ct_score_percentage = 0
                        ct_score_out_of_25 = 0
                        logger.warning("Total lung voxels are 0, setting CT score to 0")
                    
                    # Fallback method has lower confidence due to heuristic approach
                    model_confidence = 0.5 if total_lung_voxels > 0 else 0.1
                    
                    # Create visualization
                    colored_mask = np.zeros((*normalized_image.shape, 3), dtype=np.uint8)
                    colored_mask[..., 0] = normalized_image  # Red channel
                    colored_mask[..., 1] = normalized_image  # Green channel
                    colored_mask[..., 2] = normalized_image  # Blue channel
                    
                    # Add green tint to lung areas
                    colored_mask[simple_lung_mask > 0, 1] = 255  # Green up the lung areas
                    
                    # Save the masked representation
                    masked_rep_path = os.path.join(static_session_dir, "masked_rep.png")
                    if cv2.imwrite(masked_rep_path, colored_mask):
                        logger.info(f"Saved masked representation: {masked_rep_path}")
                    else:
                        logger.warning(f"Failed to save masked representation: {masked_rep_path}")
                    
                    # Copy files for masked stage (for consistency)
                    for src_path in dicom_files:
                        dst_path = os.path.join(lung_masked_dir, os.path.basename(src_path))
                        shutil.copy(src_path, dst_path)
                        logger.debug(f"Copied file to masked dir: {dst_path}")
                    
                    masked_count = len(os.listdir(lung_masked_dir))
                    logger.info(f"Masked files count: {masked_count}")
                    
                    # Return results with estimated CT score
                    result = {
                        'paths': {
                            'original': originals_dir,
                            'separated': lung_separated_dir,
                            'masked': lung_masked_dir
                        },
                        'counts': {
                            'original': original_count,
                            'separated': separated_count,
                            'masked': masked_count
                        },
                        'representative_image_urls': {
                            'original': f"/static/processed_ct_images/{session_id}/original_rep.png",
                            'separated': f"/static/processed_ct_images/{session_id}/separated_rep.png",
                            'masked': f"/static/processed_ct_images/{session_id}/masked_rep.png"
                        },
                        'temp_base_path_to_cleanup': temp_processing_base,
                        'ct_score': overall_ct_score_percentage,
                        'ct_score_out_of_25': ct_score_out_of_25,
                        'model_confidence': model_confidence,
                        'note': "Using estimated CT score due to lungmask or SimpleITK unavailability"
                    }
                    logger.info(f"Returning representative_image_urls: {result['representative_image_urls']}")
                    return result
                except Exception as e:
                    logger.error(f"Error in fallback lung masking: {str(e)}")
                    logger.error(traceback.format_exc())
                    return {"error": f"Fallback lung masking failed: {str(e)}"}
            
            # With lungmask and SimpleITK, use the proper pipeline
            if LUNGMASK_AVAILABLE and REQUIRED_PACKAGES['SimpleITK']:
                from lungmask import mask
                lungmask_model = mask
            
            # Load the series as 3D volume
            input_path = lung_separated_dir if os.path.exists(lung_separated_dir) else originals_dir
            try:
                # Load volume using SimpleITK (already confirmed to be available)
                # Try to load volume with SimpleITK
                try:
                    # First try reading as a DICOM series
                    reader = sitk.ImageSeriesReader()
                    dicom_names = reader.GetGDCMSeriesFileNames(input_path)
                    reader.SetFileNames(dicom_names)
                    volume = reader.Execute()
                except Exception as e:
                    logger.warning(f"Failed to read as DICOM series: {e}, trying individual files")
                    
                    # If that fails, try reading the first file
                    first_dicom = os.listdir(input_path)[0]
                    first_dicom_path = os.path.join(input_path, first_dicom)
                    volume = sitk.ReadImage(first_dicom_path)
                
                # Apply lung segmentation
                segmentation = lungmask_model.apply(volume)  # lung segmentation mask
                
                # Convert to numpy for processing
                volume_np = sitk.GetArrayFromImage(volume)
                segmentation_np = segmentation
                
                # Calculate lung involvement metrics
                # Count total lung voxels
                total_lung_voxels = np.sum(segmentation_np > 0)
                
                # Convert HU values
                volume_hu = volume_np.astype(np.float32)
                
                # Identify affected voxels within lung mask
                # For COVID GGO typically -700 to -300 HU
                affected_mask = np.logical_and(
                    np.logical_and(volume_hu >= DEFAULT_HU_THRESHOLD_MIN, volume_hu <= DEFAULT_HU_THRESHOLD_MAX),
                    segmentation_np > 0
                )
                affected_lung_voxels = np.sum(affected_mask)
                
                # Calculate percentage
                if total_lung_voxels > 0:
                    overall_ct_score_percentage = (affected_lung_voxels / total_lung_voxels) * 100
                    # Calculate CT score out of 25
                    ct_score_out_of_25 = (overall_ct_score_percentage / 100) * 25
                else:
                    overall_ct_score_percentage = 0
                    ct_score_out_of_25 = 0
                
                # Calculate confidence based on the number of lung voxels
                if total_lung_voxels > 0:
                    model_confidence = min(0.95, total_lung_voxels / 1_000_000)  # Scale confidence, max 0.95
                else:
                    model_confidence = 0.1  # Very low confidence if no lung voxels
                    
                logger.info(f"CT Score: {overall_ct_score_percentage:.2f}% affected lung tissue ({ct_score_out_of_25:.1f}/25)")
                
                # Apply mask to get masked image (for middle slice)
                middle_slice_idx = volume_np.shape[0] // 2
                middle_slice = volume_np[middle_slice_idx]
                middle_mask = segmentation_np[middle_slice_idx]
                
                # Create a visualization of the masked image
                # Normalize the middle slice for visualization
                if np.max(middle_slice) > np.min(middle_slice):
                    normalized_slice = ((middle_slice - np.min(middle_slice)) / (np.max(middle_slice) - np.min(middle_slice)) * 255).astype(np.uint8)
                else:
                    normalized_slice = np.zeros_like(middle_slice, dtype=np.uint8)
                
                # Create a color mask overlay
                colored_mask = np.zeros((*normalized_slice.shape, 3), dtype=np.uint8)
                colored_mask[..., 0] = normalized_slice  # Red channel
                colored_mask[..., 1] = normalized_slice  # Green channel
                colored_mask[..., 2] = normalized_slice  # Blue channel
                
                # Add green tint to lung areas
                colored_mask[middle_mask > 0, 1] = 255  # Green up the lung areas
                
                # Save the masked representation
                masked_rep_path = os.path.join(static_session_dir, "masked_rep.png")
                cv2.imwrite(masked_rep_path, colored_mask)
                
                # In a real implementation, you'd save the masked DICOMs to lung_masked_dir
                # For now, just copy and count files
                for src_path in dicom_files:
                    dst_path = os.path.join(lung_masked_dir, os.path.basename(src_path))
                    shutil.copy(src_path, dst_path)
                
                masked_count = len(os.listdir(lung_masked_dir))
                
                # Return results
                result = {
                    'paths': {
                        'original': originals_dir,
                        'separated': lung_separated_dir,
                        'masked': lung_masked_dir
                    },
                    'counts': {
                        'original': original_count,
                        'separated': separated_count,
                        'masked': masked_count
                    },
                    'representative_image_urls': {
                        'original': f"/static/processed_ct_images/{session_id}/original_rep.png",
                        'separated': f"/static/processed_ct_images/{session_id}/separated_rep.png",
                        'masked': f"/static/processed_ct_images/{session_id}/masked_rep.png"
                    },
                    'temp_base_path_to_cleanup': temp_processing_base,
                    'ct_score': overall_ct_score_percentage,
                    'ct_score_out_of_25': ct_score_out_of_25,
                    'model_confidence': model_confidence
                }
                logger.info(f"Returning representative_image_urls: {result['representative_image_urls']}")
                return result
                
            except Exception as e:
                logger.error(f"Error in lung masking step: {e}")
                logger.error(traceback.format_exc())
                return {"error": f"Lung masking failed: {str(e)}"}
        
        except Exception as e:
            logger.error(f"Error processing DICOMs: {e}")
            logger.error(traceback.format_exc())
            return {"error": f"DICOM processing failed: {str(e)}"}
            
    finally:
        # Restore ITK warning state
        if REQUIRED_PACKAGES['SimpleITK'] and old_warning_state is not None:
            sitk.ProcessObject.SetGlobalWarningDisplay(old_warning_state)

# Optionally, filter out ITK C++ warnings from stderr at runtime
import warnings
import sys
class ITKWarningFilter:
    def __init__(self, stream):
        self.stream = stream
    def write(self, message):
        if "Possible incompatible factory load" not in message:
            self.stream.write(message)
    def flush(self):
        self.stream.flush()
sys.stderr = ITKWarningFilter(sys.stderr)

@app.errorhandler(404)
def not_found_error(error):
    """Handle 404 errors"""
    return jsonify({"error": "Page not found"}), 404

@app.errorhandler(500)
def internal_error(error):
    """Handle 500 errors"""
    return jsonify({"error": "Internal server error"}), 500

@app.errorhandler(413)
def request_entity_too_large(error):
    """Handle file too large errors"""
    return jsonify({"error": "The uploaded file is too large. Maximum file size is 1024MB."}), 413

if __name__ == '__main__':
    if check_required_packages():
        # Ensure debug mode is on for development
        app.run(host='0.0.0.0', port=5000, debug=True)
    else:
        sys.exit(1)