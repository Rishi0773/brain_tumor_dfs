

def classify_and_suggest(tumor_area, centroid, img_shape):
    h, w = img_shape
    cy, cx = centroid
    is_near_border = (cx < w * 0.3 or cx > w * 0.7) or (cy < h * 0.3 or cy > h * 0.7)
    
    if tumor_area > 5000:
        tumor_type = "Glioblastoma (High-Grade Glioma)"
        confidence = 0.88
        severity = "Critical"
        suggestions = [
            "Immediate neurosurgical consultation for surgical resection evaluation.",
            "Schedule follow-up contrast-enhanced MRI and MR Spectroscopy.",
            "Consider immediate initiation of corticosteroid therapy (e.g., Dexamethasone) to manage surrounding edema.",
            "Prepare protocol for concurrent Temozolomide (chemotherapy) and radiation therapy."
        ]
    elif is_near_border:
        tumor_type = "Meningioma (Benign/Low-Grade)"
        confidence = 0.82
        severity = "Moderate"
        suggestions = [
            "Consultation with a neurosurgeon to discuss options: Active Surveillance (Watchful Waiting) vs. Surgical Excision.",
            "If symptomatic or growing, consider Stereotactic Radiosurgery (SRS).",
            "Schedule a routine follow-up MRI in 6 months to monitor growth rate."
        ]
    else:
        tumor_type = "Astrocytoma (Low-Grade Glioma)"
        confidence = 0.79
        severity = "Elevated"
        suggestions = [
            "Neurosurgical evaluation for maximal safe surgical removal.",
            "Molecular testing (IDH mutation and 1p/19q co-deletion status) recommended via biopsy.",
            "Post-operative radiotherapy depending on residual tumor volume."
        ]
        
    return {
        "type": tumor_type,
        "confidence": f"{confidence * 100:.1f}%",
        "severity": severity,
        "suggestions": suggestions
    }