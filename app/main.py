import base64
import json
import threading
import time
import uuid
import redis
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from app.config import settings
from app.detector import EdgeONNXDetector
from app.vlm_verifier import MultimodalVLMVerifier
from app.worker import QUEUE_NAME, process_single_job

app = FastAPI(title="Edge-Optimized Multimodal Inspection API", version="1.0.0")
app.mount("/static", StaticFiles(directory="static"), name="static")

redis_client = redis.from_url(settings.REDIS_URL, decode_responses=True, socket_connect_timeout=0.15)
LOCAL_RESULTS = {}
_local_detector = None
_local_verifier = None
_redis_cache = {"status": False, "checked_at": 0.0}

def _redis_available() -> bool:
    now = time.monotonic()
    if now - _redis_cache["checked_at"] < 5.0:
        return _redis_cache["status"]
    try:
        ok = bool(redis_client.ping())
    except Exception:
        ok = False
    _redis_cache["status"] = ok
    _redis_cache["checked_at"] = now
    return ok

def _run_local_fallback(job: dict):
    global _local_detector, _local_verifier
    job_id = job["job_id"]
    try:
        if _local_detector is None:
            _local_detector = EdgeONNXDetector()
        if _local_verifier is None:
            _local_verifier = MultimodalVLMVerifier()
        report = process_single_job(
            job,
            _local_detector,
            _local_verifier,
            queue_backend="Local Async Thread (Start Docker for Redis)",
        )
        LOCAL_RESULTS[job_id] = report.model_dump()
    except Exception as exc:
        LOCAL_RESULTS[job_id] = {
            "job_id": job_id,
            "status": "FAILED",
            "compliance_status": "FLAGGED_FOR_REVIEW",
            "queue_backend": "Local Async Thread",
            "vlm_mode": "Error",
            "detections": [],
            "roi_bbox": [0, 0, 0, 0],
            "assessment": {
                "anomaly_confirmed": False,
                "severity": "NONE",
                "category": "Startup / Model Error",
                "visual_evidence": f"Backend error: {exc}",
                "recommended_action": "Check terminal logs and verify models/yolov8n_fp16.onnx exists.",
            },
            "yolo_latency_ms": 0.0,
            "vlm_latency_ms": 0.0,
            "total_pipeline_ms": 0.0,
            "error": str(exc),
        }

@app.get("/")
def serve_dashboard():
    return FileResponse("static/index.html")

@app.get("/health")
def health_check():
    has_redis = _redis_available()
    return {
        "status": "healthy",
        "redis_connected": has_redis,
        "queue_depth": redis_client.llen(QUEUE_NAME) if has_redis else 0,
        "onnx_model": settings.ONNX_MODEL_PATH,
    }

@app.post("/inspect", status_code=202)
async def submit_inspection(
    file: UploadFile = File(...),
    prompt: str = Form("Inspect for surface defects, fractures, or compliance anomalies."),
):
    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Empty image uploaded.")

    job_id = str(uuid.uuid4())
    payload = {
        "job_id": job_id,
        "image_b64": base64.b64encode(raw_bytes).decode("utf-8"),
        "prompt": prompt,
    }

    if _redis_available():
        redis_client.lpush(QUEUE_NAME, json.dumps(payload))
        mode = "redis"
    else:
        threading.Thread(target=_run_local_fallback, args=(payload,), daemon=True).start()
        mode = "local_async"

    return {"job_id": job_id, "status": "QUEUED", "mode": mode}

@app.get("/results/{job_id}")
def get_inspection_result(job_id: str):
    if _redis_available():
        data = redis_client.get(f"result:{job_id}")
        if data:
            return json.loads(data)
    if job_id in LOCAL_RESULTS:
        return LOCAL_RESULTS[job_id]
    return {"job_id": job_id, "status": "PROCESSING"}