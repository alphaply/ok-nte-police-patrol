"""Local receipts are kept outside the plugin so updates cannot erase them."""

import json
import os
import re
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np


def json_default(value):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, (set, frozenset)):
        return sorted(value)
    if isinstance(value, np.ndarray):
        return {"shape": list(value.shape)}
    return str(value)


class Run:
    def __init__(self, task, mode, *, base=None):
        self.task = task
        self.run_id = datetime.now().astimezone().strftime("%Y%m%d-%H%M%S-%f")
        root = base or Path(os.getenv("LOCALAPPDATA") or Path.home()) / "OK-NTE" / "PolicePatrol"
        self.folder = root / self.run_id
        self.folder.mkdir(parents=True)
        self.t0 = time.monotonic()
        self.number = 0
        self.data = {
            "run": self.run_id,
            "mode": mode,
            "status": "running",
            "stage": "初始化",
            "materials": {},
            "visited_legs": [],
            "attempts": [],
            "fines": [],
            "images": [],
        }
        self.task.info_set("本轮报告", str(self.folder))
        self.log(f"本轮报告目录 %LOCALAPPDATA%/OK-NTE/PolicePatrol/{self.run_id}")
        self.flush()

    def log(self, text):
        self.task.log_info(f"[警车] {text}")
        try:
            with (self.folder / "run.log").open("a", encoding="utf-8") as stream:
                stream.write(f"{time.monotonic() - self.t0:8.2f}  {text}\n")
        except OSError:
            pass

    def stage(self, name):
        self.data["stage"] = name
        self.task.info_set("当前阶段", name)
        self.log(name)
        self.flush()

    def checkpoint(self, label):
        done = len(self.data["visited_legs"])
        self.task.info_set("营内巡场", f"{done}/{self.data['total_legs']} · {label.split('->')[-1]}")
        self.flush()

    def save_image(self, label, pixels):
        self.number += 1
        label = re.sub(r"[^A-Za-z0-9_-]", "_", label)[:96]
        name = f"{self.number:03d}_{label}.jpg"
        image = pixels.copy()
        if image.shape[:2] == (1080, 1920):
            image[1046:, :] = 0
        try:
            ok, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 92])
            if ok:
                (self.folder / name).write_bytes(encoded.tobytes())
                self.data["images"].append(name)
                return name
        except (OSError, cv2.error) as error:
            self.log(f"截图未保存 {error}")
        return None

    def flush(self):
        self.data["elapsed_seconds"] = round(time.monotonic() - self.t0, 2)
        tmp = self.folder / "report.tmp"
        contents = json.dumps(self.data, ensure_ascii=False, indent=2, default=json_default)
        try:
            tmp.write_text(contents, encoding="utf-8")
            tmp.replace(self.folder / "report.json")
        except OSError:
            # A Windows previewer or file indexer can lock the previous receipt.
            # Do not wait while a driving key might still be held.
            backup = self.folder / f"report-{time.time_ns()}.json"
            try:
                backup.write_text(contents, encoding="utf-8")
                self.log(f"报告文件正在使用，本次记录已另存到 {backup.name}")
            except OSError as error:
                self.log(f"无法保存本次记录 {error}")

    def finish(self, status, detail):
        self.data.update(status=status, message=detail)
        self.flush()
        self.task.info_set("本轮结果", detail)
        self.log(detail)
        items = self.data["materials"]
        if items:
            self.task.info_set("素材", "、".join(f"{k}×{v}" for k, v in items.items()))
