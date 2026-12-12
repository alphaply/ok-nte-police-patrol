"""Use the host OpenVINO runtime, independent of OK-NTE's built-in detector slots."""

import hashlib
from pathlib import Path
from threading import Lock

import numpy as np

from .errors import TaskError

WEIGHTS = Path(__file__).resolve().parent / "assets" / "yolov8n.onnx"
EXPECTED_SHA256 = "65158dad735be799c2466fa15e260c09558080bd530b42a8d0c3d1b419afd8b5"
_lock = Lock()
_compiled = None


def warm_up():
    global _compiled
    with _lock:
        if _compiled is not None:
            return
        try:
            import openvino as ov

            weights = WEIGHTS.read_bytes()
            if hashlib.sha256(weights).hexdigest() != EXPECTED_SHA256:
                raise ValueError("车辆模型校验失败")
            core = ov.Core()
            model = core.read_model(model=weights)
            compiled = core.compile_model(
                model, "CPU", {"INFERENCE_PRECISION_HINT": "f32", "INFERENCE_NUM_THREADS": "2"}
            )
            test = compiled([np.zeros((1, 3, 640, 640), np.float32)])[0]
            if test.shape != (1, 84, 8400) or not np.isfinite(test).all():
                raise ValueError(f"模型输出异常 {test.shape}")
            _compiled = compiled
        except Exception as error:
            raise TaskError(
                "model_init", f"无法加载插件内的车辆模型，请核对安装包和 OpenVINO。{error}"
            ) from error


def infer_vehicles(blob):
    warm_up()
    with _lock:
        return _compiled([blob])[0].copy()


def unload():
    global _compiled
    with _lock:
        _compiled = None
