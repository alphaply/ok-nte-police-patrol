"""Use Path for Unicode Windows paths, even on older OpenCV builds."""

from pathlib import Path

import cv2
import numpy as np

from .errors import TaskError


def read_image(path, flags=cv2.IMREAD_COLOR):
    path = Path(path)
    try:
        data = np.frombuffer(path.read_bytes(), dtype=np.uint8)
        image = cv2.imdecode(data, flags)
        if image is not None:
            return image
    except (OSError, cv2.error) as exc:
        raise TaskError("resource_missing", f"无法读取识别素材 {path.name}") from exc
    raise TaskError("resource_missing", f"识别素材损坏 {path.name}")
