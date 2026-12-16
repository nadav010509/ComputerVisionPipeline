import glob
import os
import cv2
import pandas as pd
from ultralytics import YOLO

# 1. טעינת מודל YOLO
model = YOLO("yolov11n.pt")  # או yolo11n.pt

# 2. איתור 200 התמונות של הקליפ הראשון (עדכן נתיב אם חילצת לתיקיית vidf)
clip_dir = r"C:\Nadav\ComputerVisionPipeline\data\UCSD\archive\UCSD_Anomaly_Dataset.v1p2\UCSDped1\Test\Test001"
frames = sorted(glob.glob(os.path.join(clip_dir, "*.tif")))  # אם הקבצים ב-png שנה ל-*.png

print(f"Found {len(frames)} frames in {clip_dir}")

# 3. הכנת קובץ וידאו לבדיקה ויזואלית
first_img = cv2.imread(frames[0])
h, w, _ = first_img.shape
os.makedirs("outputs", exist_ok=True)
out_video = cv2.VideoWriter(
    r"outputs\test_yolo_ucsd.mp4",
    cv2.VideoWriter_fourcc(*"mp4v"),
    10.0,  # קצב הפריימים של UCSD הוא 10 FPS
    (w, h)
)

yolo_counts = []

# 4. הרצת YOLO פריים אחר פריים (רק מחלקת person -> classes=[0])
for frame_path in frames:
    img = cv2.imread(frame_path)
    results = model(img, classes=[0], conf=0.25, verbose=False)
    
    boxes = results[0].boxes.xyxy.cpu().numpy().astype(int)
    yolo_counts.append(len(boxes))
    
    for x1, y1, x2, y2 in boxes:
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 1)
        
    out_video.write(img)

out_video.release()
print("Saved video to outputs\\test_yolo_ucsd.mp4")
print("Sample YOLO counts (first 10 frames):", yolo_counts[:10])