"""
Temporal Consistency Filter (TCF) for Industrial Video Surveillance Stream
Eliminates transient False Alarms (clouds, steam bursts, light glare, dust puffs)
Author: Nguyen Duc Manh (Lead), Nguyen Van An - Class KNU K23
"""

import cv2
import time
import numpy as np
from collections import deque
from ultralytics import YOLO

def compute_iou(boxA, boxB):
    # box format: [x1, y1, x2, y2]
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])

    interArea = max(0, xB - xA) * max(0, yB - yA)
    boxAArea = (boxA[2] - boxA[0]) * (boxA[3] - boxA[1])
    boxBArea = (boxB[2] - boxB[0]) * (boxB[3] - boxB[1])
    iou = interArea / float(boxAArea + boxBArea - interArea + 1e-6)
    return iou

class IndustrialTemporalFilter:
    def __init__(self, window_size=5, min_hits=4, iou_thresh=0.35):
        """
        window_size (W): Number of recent frames tracked in sliding window
        min_hits (K): Minimum consecutive/recent occurrences required to trigger verified alarm
        iou_thresh: IoU overlap required across frames to consider it the same event
        """
        self.window_size = window_size
        self.min_hits = min_hits
        self.iou_thresh = iou_thresh
        self.history = deque(maxlen=window_size)

    def update(self, current_detections):
        """
        current_detections: list of dict [{'box': [x1, y1, x2, y2], 'cls': 0 or 1, 'conf': float}]
        returns: verified_alarms: list of confirmed detections meeting temporal threshold
        """
        self.history.append(current_detections)
        verified_alarms = []

        if len(self.history) < self.window_size:
            # Buffer still warming up
            return verified_alarms

        for det in current_detections:
            box = det['box']
            cls_id = det['cls']
            match_count = 1  # current frame counts as 1

            # Check matches across past (W-1) frames in buffer
            for past_frame_dets in list(self.history)[:-1]:
                matched_in_frame = False
                for past_det in past_frame_dets:
                    if past_det['cls'] == cls_id:
                        if compute_iou(box, past_det['box']) >= self.iou_thresh:
                            matched_in_frame = True
                            break
                if matched_in_frame:
                    match_count += 1

            # Only verify alarm if hit ratio >= min_hits / window_size (e.g. 4/5 = 80%)
            if match_count >= self.min_hits:
                det['persistence_score'] = round(match_count / self.window_size, 2)
                verified_alarms.append(det)

        return verified_alarms

class IndustrialVideoSurveillance:
    def __init__(self, model_path, conf_fire=0.45, conf_smoke=0.55):
        print(f"[*] Initializing Surveillance Engine with model: {model_path}")
        self.model = YOLO(model_path)
        self.conf_fire = conf_fire
        self.conf_smoke = conf_smoke
        self.tcf = IndustrialTemporalFilter(window_size=5, min_hits=4, iou_thresh=0.35)
        self.class_names = {0: "FIRE", 1: "SMOKE"}

    def process_frame(self, frame):
        # 1. Run raw YOLO inference
        results = self.model.predict(frame, verbose=False)[0]
        raw_detections = []

        for b in results.boxes:
            cls_id = int(b.cls[0])
            conf = float(b.conf[0])
            xyxy = b.xyxy[0].cpu().numpy().astype(int)

            # Dual thresholding
            if (cls_id == 0 and conf >= self.conf_fire) or (cls_id == 1 and conf >= self.conf_smoke):
                raw_detections.append({'box': xyxy, 'cls': cls_id, 'conf': conf})

        # 2. Pass through Temporal Consistency Filter
        verified_alarms = self.tcf.update(raw_detections)

        # 3. Annotate Frame
        annotated = frame.copy()
        for det in verified_alarms:
            x1, y1, x2, y2 = det['box']
            cls_name = self.class_names[det['cls']]
            conf = det['conf']
            score = det.get('persistence_score', 1.0)

            color = (0, 0, 255) if det['cls'] == 0 else (128, 128, 128) # Red for Fire, Grey for Smoke
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
            label = f"[CONFIRMED] {cls_name} {conf:.2f} (p={score:.2f})"
            cv2.putText(annotated, label, (x1, max(20, y1 - 10)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

        return annotated, verified_alarms, raw_detections

if __name__ == '__main__':
    print("[*] Industrial Temporal Filter Module Ready.")
