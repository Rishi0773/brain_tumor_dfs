import logging
from typing import TypedDict

logger = logging.getLogger('BrainTumorDFS.classifier')

# ---------------------------------------------------------------------------
# Severity constants
# ---------------------------------------------------------------------------
SEVERITY_NONE   = 'None'
SEVERITY_LOW    = 'Low Risk'
SEVERITY_MEDIUM = 'Medium Risk'
SEVERITY_HIGH   = 'High Risk'

# Severity thresholds (% of brain area occupied by suspicious region)
THRESHOLD_NONE   = 1.0    # < 1%  → No Tumor
THRESHOLD_LOW    = 5.0    # 1–5%  → Low Risk
THRESHOLD_MEDIUM = 15.0   # 5–15% → Medium Risk
                           # > 15% → High Risk  (should be rare after size gate)

# ---------------------------------------------------------------------------
# Public TypedDict
# ---------------------------------------------------------------------------

class DiagnosisResult(TypedDict):
    tumor_detected: bool
    tumor_type: str        # now: "Suspicious Region Detected" / "No Suspicious Region Detected"
    severity: str
    confidence: str
    prediction_label: str
    findings: list[str]
    recommendations: list[str]


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def classify_severity(tumor_pct: float) -> str:
    """Map tumor percentage to a severity label."""
    if tumor_pct < THRESHOLD_NONE:
        return SEVERITY_NONE
    elif tumor_pct < THRESHOLD_LOW:
        return SEVERITY_LOW
    elif tumor_pct < THRESHOLD_MEDIUM:
        return SEVERITY_MEDIUM
    else:
        return SEVERITY_HIGH


def _classify_type_and_confidence(severity: str) -> tuple[str, float]:
    """
    Return a DFS-based region label and a confidence score.

    Medical tumor-type names (Glioblastoma, Meningioma, Pituitary, etc.)
    are intentionally excluded — this project uses image processing only.
    """
    if severity == SEVERITY_NONE:
        return ('No Suspicious Region Detected', 0.97)
    elif severity == SEVERITY_LOW:
        return ('Suspicious Region Detected', 0.78)
    elif severity == SEVERITY_MEDIUM:
        return ('Suspicious Region Detected', 0.85)
    else:
        # SEVERITY_HIGH — large region, but size gate already filtered >15%.
        # This path is reached only when all components are individually < 15%
        # but their combined effect lifts the percentage above 15%.
        return ('Suspicious Region Detected', 0.88)


def _get_findings(
    severity: str,
    tumor_type: str,
    tumor_pct: float,
    position: str,
    circularity: float,
    num_components: int,
) -> list[str]:
    if severity == SEVERITY_NONE:
        return [
            'No suspicious high-intensity localized region detected via DFS traversal.',
            'Brain tissue intensity distribution appears within normal range.',
        ]
    return [
        f'DFS analysis identified {num_components} localized suspicious region(s).',
        f'Region classification: {tumor_type}.',
        f'Suspicious area occupies {tumor_pct:.2f}% of detectable brain area.',
        f'Region location: {position} brain quadrant.',
        f'Shape circularity index: {circularity:.3f} (1.0 = perfect circle).',
    ]


def _get_recommendations(severity: str, tumor_pct: float) -> list[str]:
    if severity == SEVERITY_NONE:
        return [
            'No abnormal localized region detected by DFS image analysis.',
            'Routine follow-up MRI recommended in 12 months.',
            'Maintain regular neurological health checkups.',
        ]
    if severity == SEVERITY_LOW:
        return [
            f'Small suspicious region detected ({tumor_pct:.2f}% of brain area) — monitor closely.',
            'Schedule a contrast-enhanced MRI within 4–6 weeks for clinical confirmation.',
            'Consult a neurologist for a comprehensive clinical evaluation.',
            'Note: DFS image analysis is not a clinical diagnosis tool.',
        ]
    if severity == SEVERITY_MEDIUM:
        return [
            f'Moderate suspicious region detected ({tumor_pct:.2f}% of brain area).',
            'Urgent referral to a specialist is recommended for further imaging.',
            'Schedule contrast-enhanced MRI for clinical confirmation.',
            'Note: DFS image analysis is not a clinical diagnosis tool.',
        ]
    # SEVERITY_HIGH
    return [
        f'Large suspicious region detected ({tumor_pct:.2f}% of brain area).',
        'Immediate specialist consultation is strongly recommended.',
        'Advanced imaging (contrast MRI, MR Spectroscopy) is advised.',
        'Note: DFS image analysis is not a clinical diagnosis tool.',
    ]


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def run_diagnosis(
    tumor_pct: float,
    position: str,
    circularity: float,
    num_components: int,
) -> DiagnosisResult:
    severity = classify_severity(tumor_pct)
    tumor_detected = severity != SEVERITY_NONE

    tumor_type, confidence = _classify_type_and_confidence(severity)

    findings = _get_findings(
        severity, tumor_type, tumor_pct, position, circularity, num_components
    )
    recommendations = _get_recommendations(severity, tumor_pct)

    prediction_label = 'Tumor Detected' if tumor_detected else 'No Tumor Detected'

    logger.info(
        'Diagnosis: %s | severity=%s | confidence=%.1f%%',
        tumor_type, severity, confidence * 100,
    )

    return DiagnosisResult(
        tumor_detected=tumor_detected,
        tumor_type=tumor_type,
        severity=severity,
        confidence=f'{confidence * 100:.1f}%',
        prediction_label=prediction_label,
        findings=findings,
        recommendations=recommendations,
    )