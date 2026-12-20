import glob
import os
import cv2
import numpy as np
from scipy.io import loadmat
from ultralytics import YOLO
from mot_io import Detection, save_mot

# 1. נתיבים
base_ucsd = r"C:\Nadav\ComputerVisionPipeline\data\UCSD"
mat_path = r"C:\Nadav\ComputerVisionPipeline\data\UCSD\ucsdpeds_feats\features\Peds1_feats.mat"
clip_name = "vidf1_33_000.y"

matches = glob.glob(os.path.join(base_ucsd, "**", clip_name), recursive=True)
if not matches:
    raise FileNotFoundError(f"לא נמצאה התיקייה {clip_name} בתוך {base_ucsd}")
clip_dir = matches[0]
frames = sorted(glob.glob(os.path.join(clip_dir, "*.png")))

# 2. טעינת ספירת האמת (Ground Truth) מ-Peds1_feats.mat עבור הקליפ הראשון (200 פריימים ראשונים)
data = loadmat(mat_path, simplify_cells=True)
gt_counts = np.array(data["cnt"][2][:len(frames)], dtype=int)

# 3. הגדרת מסכת ROI (בגודל הפריים: 158x238)
sample = cv2.imread(frames[0], cv2.IMREAD_GRAYSCALE)
h, w = sample.shape
roi_mask = np.ones((h, w), dtype=np.uint8) * 255

# 4. טעינת מודל YOLO
model = YOLO("yolo11s.pt")

detections = []
os.makedirs("results", exist_ok=True)

for frame_idx, frame_path in enumerate(frames, start=1):
    gray = cv2.imread(frame_path, cv2.IMREAD_GRAYSCALE)
    img = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

    res = model.predict(img, classes=[0], imgsz=640, conf=0.25, verbose=False)[0]
    boxes = res.boxes.xyxy.cpu().numpy()
    confs = res.boxes.conf.cpu().numpy()

    in_roi_boxes = []
    for (x1, y1, x2, y2), conf in zip(boxes, confs):
        # חישוב נקודת העוגן (כפות הרגליים) ובדיקה שהיא בתוך מסכת ה-ROI
        foot_x = int(min(max((x1 + x2) / 2, 0), w - 1))
        foot_y = int(min(max(y2, 0), h - 1))

        if roi_mask[foot_y, foot_x] > 0:
            in_roi_boxes.append((x1, y1, x2, y2, conf))
            detections.append(
                Detection(
                    track_id=-1,
                    x=float(x1),
                    y=float(y1),
                    w=float(x2 - x1),
                    h=float(y2 - y1),
                    conf=float(conf),
                    frame=frame_idx,
                )
            )

    # שמירת תמונת דוגמה (פריים 100) עם התיבות והשוואה ל-GT
    if frame_idx == 1:
        gt_val = gt_counts[frame_idx - 1]
        for x1, y1, x2, y2, conf in in_roi_boxes:
            cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 1)
        label = f"YOLO: {len(in_roi_boxes)} | GT: {gt_val}"
        cv2.putText(img, label, (5, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
        preview_path = r"results\frame_with_boxes.png"
        cv2.imwrite(preview_path, img)
        print(f"Frame 100 -> {label} | Saved to {preview_path}")

# 5. שמירת הזיהויים שב-ROI ל-results\det.txt
out_det = r"results\det.txt"
save_mot(out_det, detections)
print(f"Saved {len(detections)} ROI-filtered detections to {out_det}")