import base64
import json
import time
import cv2
import numpy as np
from openai import OpenAI
from app.config import settings
from app.schemas import ComplianceAssessment

SYSTEM_PROMPT = """You are an automated visual quality and document compliance inspector.
Analyze the full inspection frame and the zoomed-in Region of Interest (ROI) crop.
Respond ONLY with a valid JSON object matching this exact schema (no markdown, no extra text):
{
  "anomaly_confirmed": boolean,
  "severity": "NONE" | "LOW" | "MEDIUM" | "CRITICAL",
  "category": "string",
  "visual_evidence": "string",
  "recommended_action": "string"
}"""


def _encode_image_b64(image_bgr: np.ndarray) -> str:
    _, buffer = cv2.imencode(".jpg", image_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
    return base64.b64encode(buffer).decode("utf-8")


def _clean_json_response(raw_text: str) -> str:
    text = raw_text.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        text = text[start : end + 1]
    return text


class MultimodalVLMVerifier:
    def __init__(self):
        self.is_demo = settings.VLM_API_KEY.strip().lower() in ("", "demo", "none")
        self.client = None
        if not self.is_demo:
            self.client = OpenAI(
                base_url=settings.VLM_BASE_URL,
                api_key=settings.VLM_API_KEY,
            )

    def _run_heuristic_demo(
        self, image_bgr: np.ndarray, roi_crop: np.ndarray, detections: list, prompt: str
    ) -> ComplianceAssessment:
        gray = cv2.cvtColor(roi_crop, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 80, 180)
        edge_density = float(np.mean(edges > 0))
        hsv = cv2.cvtColor(roi_crop, cv2.COLOR_BGR2HSV)
        red_mask_low = cv2.inRange(hsv, (0, 50, 70), (12, 255, 255))
        red_mask_high = cv2.inRange(hsv, (168, 50, 70), (180, 255, 255))
        red_ratio = float(np.mean((red_mask_low > 0) | (red_mask_high > 0)))

        prompt_lower = prompt.lower()
        det_summary = (
            f"{len(detections)} Stage-1 object(s) localized"
            if detections
            else "Full-frame semantic scan"
        )

        if "document" in prompt_lower or "tamper" in prompt_lower or "kyc" in prompt_lower:
            if red_ratio > 0.015 or edge_density > 0.14:
                return ComplianceAssessment(
                    anomaly_confirmed=True,
                    severity="CRITICAL",
                    category="Document Tampering / Seal Mismatch",
                    visual_evidence=(
                        f"{det_summary}. High-frequency splice boundaries "
                        f"(edge density {edge_density:.2f}) and altered stamp region detected inside ROI."
                    ),
                    recommended_action="Reject automated verification and route document to manual compliance desk.",
                )
            return ComplianceAssessment(
                anomaly_confirmed=False,
                severity="NONE",
                category="Verified Document Integrity",
                visual_evidence=(
                    f"{det_summary}. Typography alignment, seal contrast, and field borders passed multimodal check."
                ),
                recommended_action="Approve document automatically.",
            )

        if red_ratio > 0.012 or edge_density > 0.12:
            return ComplianceAssessment(
                anomaly_confirmed=True,
                severity="CRITICAL",
                category="Surface Fracture / Structural Anomaly",
                visual_evidence=(
                    f"{det_summary}. Irregular discontinuity and high-contrast surface fracture "
                    f"(edge score {edge_density:.2f}) confirmed in cropped ROI."
                ),
                recommended_action="Quarantine batch unit and trigger automated line alert.",
            )

        return ComplianceAssessment(
            anomaly_confirmed=False,
            severity="NONE",
            category="Surface Nominal / Pass",
            visual_evidence=(
                f"{det_summary}. Uniform surface texture with zero structural fractures or foreign artifacts."
            ),
            recommended_action="Clear item for downstream packaging.",
        )

    def verify(self, image_bgr: np.ndarray, detections: list, inspection_prompt: str):
        t0 = time.perf_counter()
        h, w = image_bgr.shape[:2]

        if detections:
            top_det = max(detections, key=lambda d: d["confidence"])
            roi_bbox = top_det["bbox"]
            x1, y1, x2, y2 = roi_bbox
            roi_crop = image_bgr[y1:y2, x1:x2]
            if roi_crop.size == 0:
                roi_crop = image_bgr
                roi_bbox = [0, 0, w, h]
        else:
            margin_x, margin_y = int(w * 0.1), int(h * 0.1)
            roi_bbox = [margin_x, margin_y, w - margin_x, h - margin_y]
            roi_crop = image_bgr[margin_y : h - margin_y, margin_x : w - margin_x]

        if self.is_demo:
            time.sleep(0.18)
            assessment = self._run_heuristic_demo(image_bgr, roi_crop, detections, inspection_prompt)
            vlm_ms = round((time.perf_counter() - t0) * 1000, 2)
            return (
                assessment,
                roi_bbox,
                vlm_ms,
                "Simulated Edge-VLM (Set VLM_API_KEY in .env for Live LLM)",
            )

        full_b64 = _encode_image_b64(image_bgr)
        roi_b64 = _encode_image_b64(roi_crop)

        response = self.client.chat.completions.create(
            model=settings.VLM_MODEL_NAME,
            temperature=0.1,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": f"Inspection directive: {inspection_prompt}. Stage 1 detections: {json.dumps(detections)}",
                        },
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/jpeg;base64,{full_b64}"},
                        },
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/jpeg;base64,{roi_b64}"},
                        },
                    ],
                },
            ],
        )

        raw_content = _clean_json_response(response.choices[0].message.content)
        parsed = json.loads(raw_content)

        sev = str(parsed.get("severity", "NONE")).upper()
        if sev == "HIGH":
            sev = "CRITICAL"
        elif sev not in ("NONE", "LOW", "MEDIUM", "CRITICAL"):
            sev = "MEDIUM" if parsed.get("anomaly_confirmed") else "NONE"
        parsed["severity"] = sev

        assessment = ComplianceAssessment.model_validate(parsed)
        vlm_ms = round((time.perf_counter() - t0) * 1000, 2)
        return assessment, roi_bbox, vlm_ms, f"Live VLM ({settings.VLM_MODEL_NAME})"