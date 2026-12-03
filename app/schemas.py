from typing import List, Literal, Optional
from pydantic import BaseModel, Field

class DetectionBox(BaseModel):
    class_id: int
    label: str
    confidence: float
    bbox: List[int] = Field(..., description="[x1, y1, x2, y2] pixel coordinates")

class ComplianceAssessment(BaseModel):
    anomaly_confirmed: bool
    severity: Literal["NONE", "LOW", "MEDIUM", "CRITICAL"]
    category: str
    visual_evidence: str
    recommended_action: str

class InspectionReport(BaseModel):
    job_id: str
    status: Literal["COMPLETED", "FAILED"]
    compliance_status: Literal["PASS", "FLAGGED_FOR_REVIEW", "REJECT"]
    queue_backend: str
    vlm_mode: str
    detections: List[DetectionBox]
    roi_bbox: List[int]
    assessment: ComplianceAssessment
    yolo_latency_ms: float
    vlm_latency_ms: float
    total_pipeline_ms: float
    error: Optional[str] = None
