import time
import numpy as np
from ultralytics import YOLO
from app.detector import EdgeONNXDetector

def benchmark():
    sample_img = np.random.randint(0, 255, (640, 640, 3), dtype=np.uint8)
    pt_model = YOLO("models/yolov8n.pt")
    onnx_detector = EdgeONNXDetector("models/yolov8n_fp16.onnx")

    print("Warming up engines...")
    for _ in range(10):
        pt_model.predict(sample_img, verbose=False)
        onnx_detector.detect(sample_img)

    n_runs = 60
    print(f"Benchmarking {n_runs} frames on PyTorch FP32 vs ONNX Runtime FP16...")

    t0 = time.perf_counter()
    for _ in range(n_runs):
        pt_model.predict(sample_img, verbose=False)
    pt_avg_ms = ((time.perf_counter() - t0) / n_runs) * 1000

    t0 = time.perf_counter()
    for _ in range(n_runs):
        onnx_detector.detect(sample_img)
    onnx_avg_ms = ((time.perf_counter() - t0) / n_runs) * 1000

    reduction = ((pt_avg_ms - onnx_avg_ms) / pt_avg_ms) * 100
    print("\n" + "=" * 48)
    print(f"PyTorch FP32 Avg Latency : {pt_avg_ms:.2f} ms / frame")
    print(f"ONNX FP16 Avg Latency    : {onnx_avg_ms:.2f} ms / frame")
    print(f"Latency Reduction        : {reduction:.1f}%")
    print("=" * 48)

if __name__ == "__main__":
    benchmark()
