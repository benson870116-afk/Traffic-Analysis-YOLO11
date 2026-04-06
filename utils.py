import cv2
import json
import os
from datetime import datetime

# 定義檔案名稱
TXT_LOG_PATH = "./log/events_log.txt"
JSON_LOG_PATH = "./log/events_log.json"

# 確保 log 目錄存在
os.makedirs("./log", exist_ok=True)

def draw_visuals(frame, detections, roi, events):
    # 畫 ROI
    cv2.polylines(frame, [roi], isClosed=True, color=(0, 255, 255), thickness=2)

    # 畫偵測框
    for det in detections:
        x1, y1, x2, y2 = map(int, det['bbox'])
        # 【新增】讀取信心值
        conf = det.get('confidence', 0.0)
        
        # 【修改】根據信心值決定顏色 (高信心綠色，低信心黃色)
        if conf > 0.7:
            color = (0, 255, 0)  # 綠色
        elif conf > 0.5:
            color = (0, 255, 255)  # 黃色
        else:
            color = (0, 165, 255)  # 橘色
        
        # 【修改】將文字標籤改為包含信心值 (顯示到小數後兩位)
        label = f"ID:{det['track_id']} {det['class_name']} {det['confidence']:.2f}"
        
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness=2)  # 稍微加粗框線
        cv2.putText(frame, label, (x1, y1 - 10), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, thickness=2)  # 稍微加大字體

    # 畫警示文字
    for i, event in enumerate(events):
        conf_alert = event.get('confidence', 0.0)
        # 【修改】警示文字也加上信心值
        text = f"ALERT: {event['class']} {event['track_id']} ({conf_alert:.2f}) in ROI!"
        cv2.putText(frame, text, (50, 50 + (i * 30)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), thickness=2)

def log_event(event):
    """
    處理事件記錄：輸出至 Console 並寫入 TXT 與 JSON 檔案
    """
    # 補上時間戳記 [cite: 41]
    curr_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    event['time'] = curr_time
    
    # 1. Console 輸出 
    print(f"[{curr_time}] EVENT TRIGGERED: {json.dumps(event)}")

    # 2. 寫入 TXT 檔案 (逐行追加，易於肉眼閱讀)
    with open(TXT_LOG_PATH, "a", encoding="utf-8") as f:
        f.write(f"[{curr_time}] {event['event']} | ID: {event['track_id']} | Class: {event['class']} | Conf: {event.get('confidence', 0):.2f}\n")

    # 3. 寫入 JSON 檔案 (結構化儲存) 
    # 讀取現有的記錄，加入新事件後寫回
    all_events = []
    if os.path.exists(JSON_LOG_PATH):
        try:
            with open(JSON_LOG_PATH, "r", encoding="utf-8") as f:
                all_events = json.load(f)
        except:
            all_events = []
    
    all_events.append(event)
    
    with open(JSON_LOG_PATH, "w", encoding="utf-8") as f:
        json.dump(all_events, f, indent=4, ensure_ascii=False)