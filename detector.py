import os
import sys
import numpy as np
from ultralytics import YOLO
import onnxruntime as rt

# cuDNN 環境設定
cudnn_bin = os.path.join(sys.prefix, "Lib", "site-packages", "nvidia", "cudnn", "bin")
if os.path.isdir(cudnn_bin):
    os.environ["PATH"] = cudnn_bin + os.pathsep + os.environ.get("PATH", "")

# 配置 ONNX Runtime 使用 GPU
os.environ['ONNXRUNTIME_PROVIDER_GPU'] = '1'

class TrafficDetector:
    def __init__(self, model_path='yolo11nx.pt', device=0):
        # 使用 PyTorch 模型以充分利用 GPU
        self.model = YOLO(model_path, task='detect')
        self.model.info()
        self.device = device if isinstance(device, int) else int(device)
        self.target_classes = [0, 2, 3, 5, 7]

    def get_detections(self, frame):
        # 使用 tracker 進行物體追蹤
        results = self.model.track(
            frame,
            persist=True,
            verbose=False,
            device=self.device,
            tracker="custom_tracker.yaml",
            conf=0.25,  # 標準信心閾值
            iou=0.5
        )[0]

        structured_data = []
        if len(results.boxes) > 0:
            boxes = results.boxes.xyxy.cpu().numpy()
            clss = results.boxes.cls.cpu().numpy().astype(int)
            confs = results.boxes.conf.cpu().numpy()
            
            # 獲取追蹤 ID（如果有的話）
            try:
                ids = results.boxes.id.cpu().numpy() if results.boxes.id is not None else None
            except:
                ids = None

            for i, (box, cls, conf) in enumerate(zip(boxes, clss, confs)):
                if cls in self.target_classes:
                    # 提取該物體的追踪ID
                    track_id = -1
                    if ids is not None and i < len(ids):
                        try:
                            id_val = ids[i]
                            # 確保不是NaN
                            if isinstance(id_val, float):
                                if not np.isnan(id_val):
                                    track_id = int(id_val)
                            else:
                                track_id = int(id_val)
                        except (ValueError, TypeError):
                            pass
                    
                    structured_data.append({
                        "track_id": track_id,
                        "class_name": self.model.names[cls],
                        "confidence": float(conf),
                        "bbox": box.tolist(),
                        "center": ((box[0] + box[2]) / 2, box[3])
                    })
        return structured_data