/**
 * COVID-19 CT Severity Predictor Web Interface
 * Frontend JavaScript
 */

// Wait for the DOM to be fully loaded
document.addEventListener('DOMContentLoaded', function() {
    // Elements
    const uploadForm = document.getElementById('uploadForm');
    const dicomZipInput = document.getElementById('dicomZip');
    const processButton = document.getElementById('processButton');
    const loadingOverlay = document.getElementById('loadingOverlay');
    const aiReport = document.getElementById('aiReport');
    const severityLabel = document.getElementById('severityLabel');
    const confidenceValue = document.getElementById('confidenceValue');
    const confidenceBar = document.getElementById('confidenceBar');
    const originalCount = document.getElementById('originalCount');
    const separatedCount = document.getElementById('separatedCount');
    const maskedCount = document.getElementById('maskedCount');
    const ctScore = document.getElementById('ctScore');
    const originalCtImage = document.getElementById('originalCtImage');
    const separatedCtImage = document.getElementById('separatedCtImage');
    const maskedCtImage = document.getElementById('maskedCtImage');
    
    // Error modal elements
    const errorModal = new bootstrap.Modal(document.getElementById('errorModal'));
    const errorMessage = document.getElementById('errorMessage');
    
    // Process button click handler
    processButton.addEventListener('click', function() {
        // Basic validation
        if (!dicomZipInput.files || dicomZipInput.files.length === 0) {
            showError('Please select a ZIP file containing DICOM images.');
            return;
        }
        
        const file = dicomZipInput.files[0];
        
        if (!file.name.toLowerCase().endsWith('.zip')) {
            showError('Please upload a valid ZIP file.');
            return;
        }
        
        // Show loading overlay
        loadingOverlay.classList.remove('d-none');
        
        // Prepare form data
        const formData = new FormData();
        formData.append('dicom_zip', file);
        
        // Send request to backend
        fetch('/predict', {
            method: 'POST',
            body: formData
        })
        .then(response => {
            if (!response.ok) {
                return response.json().then(data => {
                    throw new Error(data.error || 'Server error occurred');
                });
            }
            return response.json();
        })
        .then(result => {
            // Hide loading overlay
            loadingOverlay.classList.add('d-none');
            
            // Update UI with results
            updateUIWithResults(result);
        })
        .catch(error => {
            // Hide loading overlay
            loadingOverlay.classList.add('d-none');
            
            // Show error
            showError(error.message || 'An error occurred while processing the CT scan.');
        });
    });
    
    /**
     * Update UI with prediction results
     */
    function updateUIWithResults(result) {
        // Update image counts
        if (result.counts) {
            originalCount.textContent = result.counts.original || '-';
            separatedCount.textContent = result.counts.separated || '-';
            maskedCount.textContent = result.counts.masked || '-';
        } else if (result.image_counts) { // Fallback for older API
            originalCount.textContent = result.image_counts.original || '-';
            separatedCount.textContent = result.image_counts.separated || '-';
            maskedCount.textContent = result.image_counts.masked || '-';
        }
        
        // Update CT score
        if (result.ct_score !== undefined) {
            ctScore.textContent = result.ct_score + '% (' + (result.ct_score_out_of_25 || 0).toFixed(1) + '/25)';
        }
        
        // Update AI report
        if (result.report) {
            aiReport.textContent = result.report;
        } else if (result.ai_report) { // Fallback for older API
            aiReport.textContent = result.ai_report;
        }
        
        // Update prediction and confidence
        if (result.severity) {
            const severityClass = result.severity.toLowerCase();
            
            // Update severity label with appropriate color class
            severityLabel.textContent = result.severity.toUpperCase();
            severityLabel.className = 'prediction-label'; // Reset classes
            severityLabel.classList.add(severityClass);
            
            // Update confidence
            const confidencePct = Math.round(result.model_confidence * 100);
            confidenceValue.textContent = confidencePct + '%';
            
            // Update progress bar
            confidenceBar.style.width = confidencePct + '%';
            
            // Color the progress bar based on severity
            confidenceBar.className = 'progress-bar'; // Reset classes
            
            if (severityClass === 'normal') {
                confidenceBar.classList.add('bg-success');
            } else if (severityClass === 'mild') {
                confidenceBar.classList.add('bg-info');
            } else if (severityClass === 'moderate') {
                confidenceBar.classList.add('bg-warning');
            } else if (severityClass === 'severe') {
                confidenceBar.classList.add('bg-danger');
            }
        } else if (result.prediction) { // Fallback for older API 
            const severityClass = result.prediction.severity_label.toLowerCase();
            
            // Update severity label with appropriate color class
            severityLabel.textContent = result.prediction.severity_label.toUpperCase();
            severityLabel.className = 'prediction-label'; // Reset classes
            severityLabel.classList.add(severityClass);
            
            // Update confidence
            const confidencePct = result.prediction.confidence;
            confidenceValue.textContent = confidencePct + '%';
            
            // Update progress bar
            confidenceBar.style.width = confidencePct + '%';
            
            // Color the progress bar based on severity
            confidenceBar.className = 'progress-bar'; // Reset classes
            
            if (severityClass === 'normal') {
                confidenceBar.classList.add('bg-success');
            } else if (severityClass === 'mild') {
                confidenceBar.classList.add('bg-info');
            } else if (severityClass === 'moderate') {
                confidenceBar.classList.add('bg-warning');
            } else if (severityClass === 'severe') {
                confidenceBar.classList.add('bg-danger');
            }
        }
        
        // Update images
        if (result.representative_image_urls) {
            // Original CT
            if (result.representative_image_urls.original) {
                originalCtImage.innerHTML = `<img src="${result.representative_image_urls.original}" alt="Original CT">`;
            }
            
            // Separated CT
            if (result.representative_image_urls.separated) {
                separatedCtImage.innerHTML = `<img src="${result.representative_image_urls.separated}" alt="Lung Identification">`;
            }
            
            // Masked CT
            if (result.representative_image_urls.masked) {
                maskedCtImage.innerHTML = `<img src="${result.representative_image_urls.masked}" alt="Lung Segmentation">`;
            }
        } else if (result.image_urls) { // Fallback for older API
            // Original CT
            if (result.image_urls.original) {
                originalCtImage.innerHTML = `<img src="${result.image_urls.original}" alt="Original CT">`;
            }
            
            // Separated CT
            if (result.image_urls.separated) {
                separatedCtImage.innerHTML = `<img src="${result.image_urls.separated}" alt="Lung Identification">`;
            }
            
            // Masked CT
            if (result.image_urls.masked) {
                maskedCtImage.innerHTML = `<img src="${result.image_urls.masked}" alt="Lung Segmentation">`;
            }
        }
    }
    
    /**
     * Show error message
     */
    function showError(message) {
        errorMessage.textContent = message;
        errorModal.show();
    }
}); 