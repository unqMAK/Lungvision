"""
COVID-19 CT Report Generator

This module provides functions to generate detailed medical reports
based on COVID-19 CT scan analysis results.
"""

import os
import datetime
from pathlib import Path
import numpy as np
import pandas as pd
from .report_templates import (
    REPORT_HEADER_TEMPLATE,
    FINDINGS_TEMPLATES,
    IMPRESSION_TEMPLATES,
    CT_SCORE_TABLE_TEMPLATE
)

def determine_severity(ct_score):
    """
    Determine the severity level based on CT score percentage.
    
    Args:
        ct_score (float): CT score percentage (0-100)
        
    Returns:
        str: Severity level ('normal', 'minimal', 'mild', 'moderate', 'severe')
    """
    if ct_score < 5:
        return 'normal'
    elif ct_score < 15:
        return 'minimal'
    elif ct_score < 30:
        return 'mild'
    elif ct_score < 50:
        return 'moderate'
    else:
        return 'severe'

def determine_affected_lobes(ct_score, features_df=None):
    """
    Determine which lobes are most affected based on CT score or features.
    
    Args:
        ct_score (float): CT score percentage
        features_df (pd.DataFrame, optional): Features extracted from CT scan
        
    Returns:
        str: Description of affected lobes
    """
    # If we have feature data with lobe-specific information, use it
    if features_df is not None and 'right_upper_lobe_score' in features_df.columns:
        # Extract lobe scores
        lobe_scores = {}
        for lobe in ['right_upper', 'right_middle', 'right_lower', 'left_upper', 'left_lower']:
            col_name = f'{lobe}_lobe_score'
            if col_name in features_df.columns:
                lobe_scores[lobe] = features_df[col_name].values[0]
        
        # Find significantly affected lobes (above average)
        avg_score = np.mean(list(lobe_scores.values()))
        affected = [lobe.replace('_', ' ') for lobe, score in lobe_scores.items() if score > avg_score]
        
        if not affected:
            return "no specific lobe"
        elif len(affected) == 1:
            return affected[0] + " lobe"
        elif len(affected) == len(lobe_scores):
            return "all lobes"
        else:
            return ", ".join(affected[:-1]) + " and " + affected[-1] + " lobes"
    
    # If no feature data available, provide a generic response based on severity
    severity = determine_severity(ct_score)
    if severity == 'normal' or severity == 'minimal':
        return "no specific lobe"
    elif severity == 'mild':
        return "peripheral regions of lower lobes"
    elif severity == 'moderate':
        return "multiple lobes, predominantly lower lobes"
    else:  # severe
        return "all lobes with posterior and lower lobe predominance"

def determine_consolidation_areas(ct_score, features_df=None):
    """
    Determine areas of consolidation based on CT score or features.
    
    Args:
        ct_score (float): CT score percentage
        features_df (pd.DataFrame, optional): Features extracted from CT scan
        
    Returns:
        str: Description of consolidation areas
    """
    severity = determine_severity(ct_score)
    
    if severity == 'normal' or severity == 'minimal' or severity == 'mild':
        return "no areas"
    elif severity == 'moderate':
        return "posterior regions of lower lobes"
    else:  # severe
        return "multiple lobes with peripheral and posterior predominance"

def generate_ct_score_table(ct_score, features_df=None):
    """
    Generate a CT score table for the report.
    
    Args:
        ct_score (float): Overall CT score percentage
        features_df (pd.DataFrame, optional): Features extracted from CT scan
        
    Returns:
        str: Markdown-formatted CT score table
    """
    # If we have detailed scores per region
    if features_df is not None and 'right_upper_lobe_score' in features_df.columns:
        lung_regions = []
        total_score = 0
        
        # Define the lung regions and their column names
        regions = [
            ('Right Upper Lobe', 'right_upper_lobe_score'),
            ('Right Middle Lobe', 'right_middle_lobe_score'),
            ('Right Lower Lobe', 'right_lower_lobe_score'),
            ('Left Upper Lobe', 'left_upper_lobe_score'),
            ('Left Lower Lobe', 'left_lower_lobe_score')
        ]
        
        for region_name, col_name in regions:
            if col_name in features_df.columns:
                score = int(features_df[col_name].values[0])
                percent = score * 20  # Convert 0-5 score to percentage
                lung_regions.append(f"| {region_name} | {percent:.1f}% | {score}/5 |")
                total_score += score
        
        table_content = "\n".join(lung_regions)
        return CT_SCORE_TABLE_TEMPLATE.format(
            lung_regions=table_content,
            total_percent=ct_score,
            total_score=total_score
        )
    
    # If we only have the overall score
    else:
        # Approximate individual scores based on total
        total_score = int(round(ct_score * 25 / 100))
        avg_score = total_score / 5
        
        # Generate placeholder scores
        lung_regions = []
        regions = ['Right Upper Lobe', 'Right Middle Lobe', 'Right Lower Lobe', 
                  'Left Upper Lobe', 'Left Lower Lobe']
        
        remaining_score = total_score
        for i, region in enumerate(regions):
            # Distribute scores, slightly higher in lower lobes for COVID pattern
            if i >= 3:  # Lower lobes
                score = min(5, round(avg_score * 1.2))
            else:
                score = min(5, round(avg_score * 0.9))
                
            # Adjust to ensure total_score is maintained
            if i == len(regions) - 1:
                score = remaining_score
            
            remaining_score -= score
            percent = score * 20
            lung_regions.append(f"| {region} | {percent:.1f}% | {score}/5 |")
        
        table_content = "\n".join(lung_regions)
        return CT_SCORE_TABLE_TEMPLATE.format(
            lung_regions=table_content,
            total_percent=ct_score,
            total_score=total_score
        )

def generate_ai_report(ct_score, features_df=None, patient_id="Unknown", 
                      scan_date=None, additional_findings="None"):
    """
    Generate a complete AI report for COVID-19 CT scan analysis.
    
    Args:
        ct_score (float): CT score percentage (0-100)
        features_df (pd.DataFrame, optional): Features extracted from CT scan
        patient_id (str, optional): Patient identifier
        scan_date (str, optional): Date of the CT scan
        additional_findings (str, optional): Additional observations
        
    Returns:
        dict: Report content with sections and full report text
    """
    # Use current date if scan_date not provided
    if scan_date is None:
        scan_date = datetime.datetime.now().strftime("%Y-%m-%d")
    
    report_date = datetime.datetime.now().strftime("%Y-%m-%d")
    
    # Determine severity and affected areas
    severity = determine_severity(ct_score)
    affected_lobes = determine_affected_lobes(ct_score, features_df)
    consolidation_areas = determine_consolidation_areas(ct_score, features_df)
    
    # Generate report sections
    header = REPORT_HEADER_TEMPLATE.format(
        patient_id=patient_id,
        scan_date=scan_date,
        report_date=report_date
    )
    
    findings = FINDINGS_TEMPLATES[severity].format(
        affected_lobes=affected_lobes,
        consolidation_areas=consolidation_areas,
        ct_score=ct_score,
        additional_findings=additional_findings
    )
    
    impression = IMPRESSION_TEMPLATES[severity].format(
        ct_score=ct_score
    )
    
    ct_score_table = generate_ct_score_table(ct_score, features_df)
    
    # Combine all sections
    full_report = header + findings + impression + ct_score_table
    
    # Return structured report
    return {
        'header': header.strip(),
        'findings': findings.strip(),
        'impression': impression.strip(),
        'ct_score_table': ct_score_table.strip(),
        'full_report': full_report.strip(),
        'severity': severity,
        'ct_score': ct_score
    }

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
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"covid_ct_report_{patient_id}_{timestamp}.md"
    
    # Save report
    file_path = output_path / filename
    with open(file_path, 'w') as f:
        f.write(report['full_report'])
    
    return str(file_path) 