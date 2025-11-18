"""
Test script to process a DICOM series from a specific path.
Used for testing the COVID-19 CT Severity Predictor application.
"""

import os
import sys
import json
import requests
from pathlib import Path

def process_dicom_path(path, base_url="http://10.1.32.137:5000"):
    """
    Process a DICOM series from a specific path.
    
    Args:
        path (str): Path to a DICOM ZIP file or directory
        base_url (str): Base URL of the COVID-19 CT Severity Predictor application
    
    Returns:
        dict: JSON response from the server
    """
    # Validate path
    if not os.path.exists(path):
        print(f"Error: Path '{path}' does not exist")
        return None
    
    # Prepare data
    data = {
        "path": path
    }
    
    # Send request
    try:
        print(f"Processing path: {path}")
        print(f"Sending request to: {base_url}/process_path")
        response = requests.post(f"{base_url}/process_path", json=data, timeout=300)  # Increase timeout to 5 minutes
        
        # Check response
        if response.status_code == 200:
            result = response.json()
            print("Success!")
            print(f"Session ID: {result.get('session_id')}")
            print(f"CT Score: {result.get('ct_score')}%")
            if 'image_urls' in result:
                print("Image URLs:")
                for img_type, url in result['image_urls'].items():
                    print(f"  {img_type}: {base_url}{url}")
            return result
        else:
            print(f"Error: {response.status_code}")
            try:
                error_msg = response.json().get('error', 'Unknown error')
                print(f"Error message: {error_msg}")
            except:
                print(f"Response text: {response.text}")
            return None
    
    except Exception as e:
        print(f"Error: {e}")
        return None

if __name__ == "__main__":
    # Check if path is provided as command line argument
    if len(sys.argv) > 1:
        path = sys.argv[1]
    else:
        # Default path from user's query
        path = r"E:\LungVisionAI\COVID-CT-DS\Original-DICOM\Fabrosis\P251\Series5.zip"
    
    # Process the path
    result = process_dicom_path(path)
    
    # Save result to file
    if result:
        output_file = "dicom_processing_result.json"
        with open(output_file, "w") as f:
            json.dump(result, f, indent=2)
        print(f"Result saved to {output_file}") 