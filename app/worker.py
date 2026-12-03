import base64
import json
import time
import cv2
import numpy as np
import redis
from app.config import settings
from app.detector import EdgeONNXDetector
from app.schemas import DetectionBox, InspectionReport
from app.vlm_verifier import MultimodalVLMVerifier

QUEUE_NAME = "inspection_queue"

def process_single_job(job: dict, detector: EdgeONNXDetector, verifier: MultimodalVLMVerifier, queue_backend: str) -> InspectionReport:
    job_id = job["job_id"]
    t_start = time.perf_counter()
    try:
        img_bytes = base64.b64decode(job["image_b64"])
        np_arr = np.frombuffer(img_bytes, np.uint8)
        image_bgr = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

        detections, yolo_ms = detector.detect(image_bgr)
        assessment, roi_bbox, vlm_ms, vlm_mode = verifier.verify(
            image_bgr, detections, job.get("prompt", "Inspect for surface defects or compliance anomalies.")
        )

        total_ms = round((time.perf_counter() - t_start) * 1000, 2)
        compliance_status = "PASS"
        if assessment.anomaly_confirmed:
            compliance_status = "REJECT" if assessment.severity in ("MEDIUM", "CRITICAL") else "FLAGGED_FOR_REVIEW"

        return InspectionReport(
            job_id=job_id,
            status="COMPLETED",
            compliance_status=compliance_status,
            queue_backend=queue_backend,
            vlm_mode=vlm_mode,
            detections=[DetectionBox(**d) for d in detections],
            roi_bbox=roi_bbox,
            assessment=assessment,
            yolo_latency_ms=yolo_ms,
            vlm_latency_ms=vlm_ms,
            total_pipeline_ms=total_ms,
        )
    except Exception as exc:
        total_ms = round((time.perf_counter() - t_start) * 1000, 2)
        return InspectionReport(
            job_id=job_id,
            status="FAILED",
            compliance_status="FLAGGED_FOR_REVIEW",
            queue_backend=queue_backend,
            vlm_mode="Error",
            detections=[],
            roi_bbox=[0, 0, 0, 0],
            assessment={
                "anomaly_confirmed": False,
                "severity": "NONE",
                "category": "Pipeline Error",
                "visual_evidence": "Processing encountered a runtime error.",
                "recommended_action": "Check logs and retry.",
            },
            yolo_latency_ms=0.0,
            vlm_latency_ms=0.0,
            total_pipeline_ms=total_ms,
            error=str(exc),
        )

def run_worker():
    r = redis.from_url(settings.REDIS_URL, decode_responses=True)
    detector = EdgeONNXDetector()
    verifier = MultimodalVLMVerifier()
    print("Redis Edge Inspection Worker started. Waiting for jobs...")

    while True:
        item = r.brpop(QUEUE_NAME, timeout=5)
        if not item:
            continue
        _, raw_payload = item
        job = json.loads(raw_payload)
        report = process_single_job(job, detector, verifier, queue_backend="Redis Async Queue (BRPOP)")
        r.setex(f"result:{report.job_id}", 3600, report.model_dump_json())
        print(f"[{report.job_id}] {report.compliance_status} in {report.total_pipeline_ms} ms")

if __name__ == "__main__":
    run_worker()
