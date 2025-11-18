# COVID-19 CT Severity Predictor Web Interface

A web-based interface for the COVID-19 CT scan severity prediction system. This Flask application allows users to upload CT scan DICOM files, processes them through the lung segmentation pipeline, extracts features, and generates a severity prediction with a detailed AI report.

## Features

- Upload CT scan DICOM files as ZIP archives
- Process CT scans through a 3-stage pipeline:
  1. Original CT scan visualization
  2. Lung separation (identification)
  3. Lung segmentation (for feature extraction)
- Calculate COVID-19 involvement metrics (CT score)
- Generate AI-based prediction of COVID-19 severity (Normal, Mild, Moderate, Severe)
- Provide detailed AI report with findings, impression, and recommendations
- Visualize the CT scan at each processing stage

## Setup

1. Install the required dependencies:

```bash
pip install -r requirements.txt
```

2. Make sure the main COVID-19 CT Predictor package is installed:

```bash
# From the root directory of the project
pip install -e .
```

3. Ensure trained models are available in the model checkpoints directory.

## Running the Web Interface

```bash
# From the web_interface directory
python app.py
```

This will start the web server on http://0.0.0.0:5000/

## Usage

1. Open a web browser and navigate to http://localhost:5000/
2. Use the "Upload CT Scan" section to select a ZIP file containing DICOM images
3. Click "Process CT Scan" to start the analysis
4. Wait for the processing to complete (this may take a few minutes depending on the size of the scan)
5. Review the results:
   - CT processing visualizations
   - Severity prediction and confidence score
   - Detailed AI-generated report
   - CT score (percentage of affected lung tissue)

## Requirements

- Python 3.7+
- Flask
- PyDICOM
- lungmask
- SimpleITK
- OpenCV
- NumPy, Pandas
- Pre-trained COVID-19 CT severity prediction models

## Troubleshooting

- **Error loading model**: Ensure the model files are in the expected location (check MODEL_PATH in app.py)
- **DICOM processing failed**: Verify that the uploaded ZIP contains valid DICOM files
- **lungmask import error**: Install the lungmask package with `pip install lungmask`
- **Memory issues**: Large CT scans may require more memory. Consider using a machine with more RAM or reducing the resolution of DICOM images

## License

This project is licensed under the MIT License - see the LICENSE file for details. 