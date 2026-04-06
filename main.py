import cv2
import time
import os
from detector import TrafficDetector
from analyzer import TrafficAnalyzer
from utils import draw_visuals, log_event


def main():
    # 初始時清空舊的 Log (視需求決定，或者保留)
    if os.path.exists("events_log.json"): os.remove("events_log.json")
    if os.path.exists("events_log.txt"): os.remove("events_log.txt")

    # 1. 初始化 (請根據影片解析度調整 ROI 座標)
    video_source = r"d:\Object_Detection\video\車輛逆向.mp4"
    cap = cv2.VideoCapture(video_source)
    if not cap.isOpened():
        print(f"Error: Cannot open video file {video_source}")
        return
    detector = TrafficDetector('./weights/yolo11n.pt', device=0)

    # 範例 ROI 座標 (多邊形)
    roi_points = [
        [545, 116],  # 左上點
        [522, 167],  # 右上點
        [422, 318],  # 右側邊緣 1
        [304, 476],  # 右側邊緣 2
        [593, 476],  # 右側邊緣 3
        [609, 303],  # 右側邊緣 4
        [608, 168],  # 右下點
        [600, 118]  # 左下點
    ]
    analyzer = TrafficAnalyzer(roi_points)

    prev_time = 0
    out = None

    while cap.isOpened():
        success, frame = cap.read()
        if not success:
            break

        if out is None:
            video_fps = cap.get(cv2.CAP_PROP_FPS)
            if video_fps <= 0 or video_fps != video_fps:
                video_fps = 25.0
            height, width = frame.shape[:2]
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            out = cv2.VideoWriter('DEMO.mp4', fourcc, video_fps, (width, height))

        # 2. YOLO 推論
        detections = detector.get_detections(frame)

        # 3. 事件判斷
        events = analyzer.process_frame(detections)

        # 4. 輸出與 Log 
        if events:
            for e in events: log_event(e)

        # 5. 計算 FPS 並顯示畫面
        curr_time = time.time()
        fps = 1 / (curr_time - prev_time) if prev_time else 0.0
        prev_time = curr_time
        cv2.putText(frame, f"FPS: {int(fps)}", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)

        draw_visuals(frame, detections, analyzer.roi, events)
        out.write(frame)
        cv2.imshow("Traffic Analysis Demo", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    if out is not None:
        out.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()