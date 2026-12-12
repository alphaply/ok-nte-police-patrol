# 第三方来源

路线、识别逻辑和界面小图从 [cloud-nte-script](https://github.com/alphaply/cloud-nte-script) 的警车版移植，基于路线 camp-doorstep-20261212-41。游戏内容及标识归相应权利人所有。插件不包含账号或实机录像。

插件使用用户已安装的 [OK-NTE](https://github.com/BnanZ0/ok-nte) 与 [ok-script](https://github.com/ok-oldking/ok-script) 提供的接口、OCR、OpenCV 和 OpenVINO。

车辆检测使用未改动的 [Kalray/yolov8 的 yolov8n.onnx](https://huggingface.co/Kalray/yolov8/blob/9db90102a6903f95ec4a5d6a67517d8d4300654a/yolov8n.onnx)，SHA-256 为 65158dad735be799c2466fa15e260c09558080bd530b42a8d0c3d1b419afd8b5。模型页面标注 AGPL-3.0，随包附有 [许可全文](licenses/AGPL-3.0.txt)。参见 [Ultralytics 源码与导出工具](https://github.com/ultralytics/ultralytics)。
