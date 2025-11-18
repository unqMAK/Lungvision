"""
COVID-19 CT Scan Report Templates

This module contains templates for generating medical reports based on 
CT scan analysis results.
"""

# Report header template
REPORT_HEADER_TEMPLATE = """
# COVID-19 CT SCAN ANALYSIS REPORT

**Patient ID:** {patient_id}
**Scan Date:** {scan_date}
**Report Date:** {report_date}

"""

# Findings section templates for different severity levels
FINDINGS_TEMPLATES = {
    'severe': """
## FINDINGS

The CT scan demonstrates **severe** involvement of lung parenchyma with:
- Extensive ground-glass opacities in {affected_lobes}
- Crazy paving pattern
- Consolidation in {consolidation_areas}
- Total CT score of {ct_score:.1f}% (severe)
- Vascular enlargement in areas of parenchymal abnormality
- {additional_findings}
""",

    'moderate': """
## FINDINGS

The CT scan demonstrates **moderate** involvement of lung parenchyma with:
- Multifocal ground-glass opacities predominantly in {affected_lobes}
- Early consolidation in {consolidation_areas}
- Total CT score of {ct_score:.1f}% (moderate)
- {additional_findings}
""",

    'mild': """
## FINDINGS

The CT scan demonstrates **mild** involvement of lung parenchyma with:
- Few ground-glass opacities in {affected_lobes}
- Total CT score of {ct_score:.1f}% (mild)
- No consolidation
- {additional_findings}
""",

    'minimal': """
## FINDINGS

The CT scan demonstrates **minimal** involvement of lung parenchyma with:
- Subtle ground-glass opacity in {affected_lobes}
- Total CT score of {ct_score:.1f}% (minimal)
- No consolidation
- {additional_findings}
""",

    'normal': """
## FINDINGS

The CT scan appears within normal limits:
- No ground-glass opacities
- No consolidation
- Total CT score of {ct_score:.1f}% (normal)
- {additional_findings}
"""
}

# Impression section templates for different severity levels
IMPRESSION_TEMPLATES = {
    'severe': """
## IMPRESSION

1. CT findings highly suggestive of COVID-19 pneumonia with **severe** involvement ({ct_score:.1f}%).
2. High likelihood of clinical severity and potential need for hospitalization/intensive care.
3. Suggests need for close monitoring of respiratory status and oxygen saturation.
4. Recommend correlation with clinical findings and laboratory test results.
""",

    'moderate': """
## IMPRESSION

1. CT findings suggestive of COVID-19 pneumonia with **moderate** involvement ({ct_score:.1f}%).
2. Moderate likelihood of clinical progression; consider close monitoring.
3. Recommend correlation with clinical findings and laboratory test results.
""",

    'mild': """
## IMPRESSION

1. CT findings compatible with early/mild COVID-19 pneumonia ({ct_score:.1f}%).
2. Low likelihood of clinical severity.
3. Recommend correlation with clinical findings and laboratory test results.
""",

    'minimal': """
## IMPRESSION

1. CT findings show **minimal** changes that could represent very early COVID-19 infection ({ct_score:.1f}%).
2. Very low likelihood of clinical severity.
3. Recommend correlation with clinical findings and laboratory test results.
""",

    'normal': """
## IMPRESSION

1. CT scan appears within normal limits.
2. No current radiographic evidence of COVID-19 pneumonia.
3. Note that early COVID-19 infection may not show CT abnormalities.
4. Recommend correlation with clinical findings and laboratory test results.
"""
}

# CT Score table template
CT_SCORE_TABLE_TEMPLATE = """
## CT SCORE ANALYSIS

| Lung Region | Involvement | Score |
|-------------|------------|-------|
{lung_regions}
| **TOTAL**   | **{total_percent:.1f}%** | **{total_score}/25** |

*Scoring method: 0=0%, 1=<5%, 2=5-25%, 3=25-50%, 4=50-75%, 5=>75%*
""" 