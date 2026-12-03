import os
import shutil
import numpy as np
import onnx

if not hasattr(onnx, "mapping"):
    class _Mapping:
        TENSOR_TYPE_TO_NP_TYPE = {
            1: np.dtype("float32"), 2: np.dtype("uint8"), 3: np.dtype("int8"),
            4: np.dtype("uint16"), 5: np.dtype("int16"), 6: np.dtype("int32"),
            7: np.dtype("int64"), 9: np.dtype("bool"), 10: np.dtype("float16"),
            11: np.dtype("float64"), 12: np.dtype("uint32"), 13: np.dtype("uint64"),
        }
        NP_TYPE_TO_TENSOR_TYPE = {v: k for k, v in TENSOR_TYPE_TO_NP_TYPE.items()}
    onnx.mapping = _Mapping()

import onnxruntime as ort
from onnxconverter_common import float16
from ultralytics import YOLO

os.makedirs("models", exist_ok=True)

def export_and_quantize():
    print("1/4 Loading PyTorch YOLOv8n weights...")
    pt_source = "models/yolov8n.pt" if os.path.exists("models/yolov8n.pt") else "yolov8n.pt"
    model = YOLO(pt_source)

    print("2/4 Exporting PyTorch model to graph-optimized ONNX...")
    exported_path = model.export(format="onnx", imgsz=640, simplify=True, opset=17)
    cpu_opt_path = "models/yolov8n_opt.onnx"
    shutil.copy(exported_path, cpu_opt_path)

    print("3/4 Quantizing ONNX graph weights to FP16 for Edge GPU/TensorRT...")
    fp32_model = onnx.load(exported_path)
    fp16_model = float16.convert_float_to_float16(
        fp32_model,
        keep_io_types=True,
        op_block_list=["Resize", "Upsample", "Softmax"],
    )
    fp16_path = "models/yolov8n_fp16.onnx"
    onnx.save(fp16_model, fp16_path)

    print("4/4 Verifying ONNX Runtime sessions...")
    ort.InferenceSession(fp16_path, providers=["CPUExecutionProvider"])
    ort.InferenceSession(cpu_opt_path, providers=["CPUExecutionProvider"])
    print(f"Verified FP16 artifact -> {fp16_path}")
    print(f"Verified CPU-optimized artifact -> {cpu_opt_path}")

    if os.path.exists("yolov8n.pt"):
        os.replace("yolov8n.pt", "models/yolov8n.pt")
    if os.path.exists(exported_path) and exported_path not in (fp16_path, cpu_opt_path):
        os.remove(exported_path)

if __name__ == "__main__":
    export_and_quantize()