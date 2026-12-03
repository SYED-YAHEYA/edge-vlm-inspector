import os
import time
import cv2
import numpy as np
import onnxruntime as ort
from app.config import settings

COCO_CLASSES = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
    "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat",
    "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack",
    "umbrella", "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball",
    "kite", "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket",
    "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
    "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair",
    "couch", "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse",
    "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink", "refrigerator",
    "book", "clock", "vase", "scissors", "teddy bear", "hair drier", "toothbrush"
]

class EdgeONNXDetector:
    def __init__(self, model_path: str = settings.ONNX_MODEL_PATH):
        available = ort.get_available_providers()
        use_cuda = "CUDAExecutionProvider" in available
        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if use_cuda else ["CPUExecutionProvider"]

        # Use FP16 directly on CUDA/TensorRT; avoid software FP16 cast overhead on x86 CPU
        resolved_path = model_path
        if not use_cuda and os.path.exists("models/yolov8n_opt.onnx"):
            resolved_path = "models/yolov8n_opt.onnx"

        if not os.path.exists(resolved_path):
            raise FileNotFoundError(
                f"ONNX model not found at {resolved_path}. Run 'python -m scripts.export_onnx' first."
            )

        self.session = ort.InferenceSession(resolved_path, providers=providers)
        input_meta = self.session.get_inputs()[0]
        self.input_name = input_meta.name
        self.input_dtype = np.float16 if "float16" in input_meta.type else np.float32
        self.img_size = 640

    def preprocess(self, image_bgr: np.ndarray):
        orig_h, orig_w = image_bgr.shape[:2]
        resized = cv2.resize(image_bgr, (self.img_size, self.img_size))
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        tensor = (rgb.transpose(2, 0, 1).astype(np.float32) / 255.0).astype(self.input_dtype)
        tensor = np.expand_dims(tensor, axis=0)
        return tensor, (orig_w, orig_h)

    def detect(self, image_bgr: np.ndarray, conf_thresh: float = settings.CONFIDENCE_THRESHOLD):
        t0 = time.perf_counter()
        input_tensor, (orig_w, orig_h) = self.preprocess(image_bgr)

        outputs = self.session.run(None, {self.input_name: input_tensor})
        predictions = np.squeeze(outputs[0]).astype(np.float32).T

        # Vectorized filtering across all 8,400 anchors (under 1 ms)
        class_scores = predictions[:, 4:]
        class_ids = np.argmax(class_scores, axis=1)
        max_scores = class_scores[np.arange(len(class_scores)), class_ids]

        mask = max_scores >= conf_thresh
        filtered_preds = predictions[mask]
        filtered_scores = max_scores[mask]
        filtered_cids = class_ids[mask]

        detections = []
        if len(filtered_preds) > 0:
            x_scale = orig_w / self.img_size
            y_scale = orig_h / self.img_size

            cx = filtered_preds[:, 0]
            cy = filtered_preds[:, 1]
            w = filtered_preds[:, 2]
            h = filtered_preds[:, 3]

            x1 = np.maximum(0, (cx - w / 2) * x_scale).astype(int)
            y1 = np.maximum(0, (cy - h / 2) * y_scale).astype(int)
            box_w = (w * x_scale).astype(int)
            box_h = (h * y_scale).astype(int)

            boxes = np.stack([x1, y1, box_w, box_h], axis=1).tolist()
            scores = filtered_scores.tolist()

            indices = cv2.dnn.NMSBoxes(boxes, scores, conf_thresh, iou_threshold=0.45)
            if len(indices) > 0:
                for idx in np.array(indices).flatten():
                    bx, by, bw, bh = boxes[idx]
                    cid = int(filtered_cids[idx])
                    label = COCO_CLASSES[cid] if cid < len(COCO_CLASSES) else f"class_{cid}"
                    detections.append({
                        "class_id": cid,
                        "label": label,
                        "confidence": round(float(scores[idx]), 4),
                        "bbox": [bx, by, min(orig_w, bx + bw), min(orig_h, by + bh)],
                    })

        latency_ms = round((time.perf_counter() - t0) * 1000, 2)
        return detections, latency_ms