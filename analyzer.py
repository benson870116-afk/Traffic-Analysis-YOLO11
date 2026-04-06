import cv2
import numpy as np
from collections import deque, Counter

class TrafficAnalyzer:
    def __init__(self, roi_points, history_size=10, min_persistence=5):
        self.roi = np.array(roi_points, np.int32)
        # 1. 用於類別投票與時間濾波的資料結構
        self.track_history = {} # {track_id: deque([class1, class2, ...])}
        self.history_size = history_size # 投票參考的幀數
        self.min_persistence = min_persistence # 至少出現幾幀才算有效
        
        # 2. 用於事件去重的資料結構
        self.reported_ids = set() # 目前正在 ROI 內且已通報過的 ID

    def is_inside_roi(self, bbox):
        x_center = (bbox[0] + bbox[2]) / 2
        y_bottom = bbox[3] # 使用物件底部中心點判斷
        point = (x_center, y_bottom)
        result = cv2.pointPolygonTest(self.roi, point, False)
        return result >= 0

    def process_frame(self, detections):
        triggered_events = []
        current_frame_track_ids = set()

        for det in detections:
            tid = det['track_id']
            if tid == -1: continue # 略過未追蹤到的物件
            
            current_frame_track_ids.add(tid)
            
            # --- A. 更新歷史紀錄 (類別投票與時間濾波) ---
            if tid not in self.track_history:
                self.track_history[tid] = deque(maxlen=self.history_size)
            self.track_history[tid].append(det['class_name'])
            
            # --- B. 判斷是否通過時間濾波 (過濾瞬時雜訊) ---
            if len(self.track_history[tid]) < self.min_persistence:
                continue # 出現次數不夠，暫不處理
            
            # --- C. 取得投票後的最終類別 ---
            most_common_class = Counter(self.track_history[tid]).most_common(1)[0][0]
            
            # --- D. ROI 判斷與去重通報 ---
            in_roi = self.is_inside_roi(det['bbox'])
            
            if in_roi:
                # 如果還沒通報過，則觸發
                if tid not in self.reported_ids:
                    event = {
                        "event": "restricted_area_entry",
                        "track_id": tid,
                        "class": most_common_class,
                        "confidence": det.get('confidence', 0.0)
                    }
                    triggered_events.append(event)
                    self.reported_ids.add(tid) # 標記為已通報
            else:
                # 物件離開 ROI，將其從通報清單移除 (下次進來可再報)
                if tid in self.reported_ids:
                    self.reported_ids.remove(tid)

        # --- E. 清理機制 (選擇性) ---
        # 如果追蹤 ID 已經消失在畫面中，移除相關紀錄以節省記憶體
        # 這裡簡單處理：定期清理已不存在於當前幀的歷史
        # (實務上可以設定當 ID 消失超過 30 幀再刪除)
        keys_to_del = [tid for tid in self.track_history if tid not in current_frame_track_ids]
        for tid in keys_to_del:
            # 我們保留 reported_ids 直到物件徹底消失，或是依據業務需求調整
            del self.track_history[tid]
            if tid in self.reported_ids:
                self.reported_ids.remove(tid)

        return triggered_events