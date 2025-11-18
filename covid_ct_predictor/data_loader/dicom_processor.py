import os
import pydicom
import numpy as np
import concurrent.futures
import logging

from . import __init__  # for relative import safety

# DICOM file loader

def load_dicom_file(dicom_path):
    try:
        if not os.path.exists(dicom_path):
            return None, None
        ds = pydicom.dcmread(dicom_path, force=True)
        image = ds.pixel_array.astype(np.float32)
        if image.max() > 0:
            image = (image / image.max()) * 255
        return image.astype(np.uint8), ds
    except Exception as e:
        logging.warning(f"Failed to load DICOM file {dicom_path}: {e}")
        return None, None

def load_dicom_series(directory_path, max_workers=None):
    if not os.path.exists(directory_path):
        logging.warning(f"Directory does not exist: {directory_path}")
        return None, None
    dicom_files = []
    for root, _, files in os.walk(directory_path):
        for filename in files:
            file_path = os.path.join(root, filename)
            if filename.lower().endswith(('.dcm', '.dicom')) or '.' not in filename:
                dicom_files.append(file_path)
    if not dicom_files:
        logging.warning(f"No DICOM files found in {directory_path}")
        return None, None
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers or os.cpu_count()) as executor:
        results = list(executor.map(load_dicom_file, dicom_files))
    valid_results = [(img, ds) for img, ds in results if img is not None and ds is not None]
    if not valid_results:
        logging.warning(f"No valid DICOM files could be loaded from {directory_path}")
        return None, None
    images, metadata = zip(*valid_results)
    slice_positions = []
    for ds in metadata:
        try:
            if hasattr(ds, 'SliceLocation'):
                pos = ds.SliceLocation
            elif hasattr(ds, 'InstanceNumber'):
                pos = ds.InstanceNumber
            else:
                pos = len(slice_positions)
            slice_positions.append(pos)
        except Exception:
            slice_positions.append(len(slice_positions))
    sorted_indices = np.argsort(slice_positions)
    sorted_images = [images[i] for i in sorted_indices]
    sorted_metadata = [metadata[i] for i in sorted_indices]
    volume = np.array(sorted_images)
    slices = [{'image': img, 'ds': ds, 'position': pos} 
              for img, ds, pos in zip(sorted_images, sorted_metadata, np.sort(slice_positions))]
    return volume, slices 