import cv2
import numpy as np
import os
import time
from tensorflow.keras.models import load_model
from collections import deque

# --- 1. الإعدادات والمسارات ---
DATA_TYPE = "turkish_data"
# DATA_TYPE = "arabic_data"  # أو "turkish_data"
MODEL_PATH = f"Models/{DATA_TYPE}_model.h5"
CLASS_FILE = f"Models/{DATA_TYPE}_classes.txt"
OUTPUT_DIR = f"Results/{DATA_TYPE}_Q1_Final_Report/"

if not os.path.exists(MODEL_PATH) or not os.path.exists(CLASS_FILE):
    raise FileNotFoundError("Critical Files Missing! Check Models/ folder.")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# تحميل الموديل والـ Warm-up
print(f"[INFO] Initializing {DATA_TYPE} AI System...")
model = load_model(MODEL_PATH)
_ = model.predict(np.zeros((1, 64, 64, 3), dtype=np.float32), verbose=0)

with open(CLASS_FILE, "r", encoding="utf-8") as f:
    classes = [line.strip() for line in f.readlines()]

# التعديل (4): المعايرة الآلية حسب اللغة
if DATA_TYPE == "arabic_data":
    THRESH, MARGIN_THRESH = 0.72, 0.12
else:
    THRESH, MARGIN_THRESH = 0.75, 0.15

# المخازن والمؤشرات
pred_buffer = deque(maxlen=10)
conf_buffer = deque(maxlen=10)
margin_buffer = deque(maxlen=10)

# القيم الافتراضية للواجهة
label, second_label, color = "Searching...", "", (0, 165, 255)
stable_conf, stable_margin, second_conf = 0.0, 0.0, 0.0
last_top1_n, last_top2_n, last_top2_c = "NA", "NA", 0.0
frame_id, prev_time, fps = 0, time.time(), 0.0

# إعداد ملف الـ Log
log_path = f"{OUTPUT_DIR}realtime_log_{DATA_TYPE}.csv"
with open(log_path, "w", encoding="utf-8") as f:
    f.write("time,fps,label,conf,margin,top1,top2,top2conf,decision\n")

# التعديل (3): حماية فتح الكاميرا
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    raise RuntimeError("Camera not opened. Try changing index or close other apps.")

print(f"--- {DATA_TYPE.upper()} System Ready. Press 'Q' to Exit ---")

while True:
    ret, frame = cap.read()
    if not ret: break
    frame_id += 1
    h, w, _ = frame.shape
    box_size = min(int(min(h, w) * 0.6), 360)
    x1, y1 = max(0, (w - box_size) // 2), max(0, (h - box_size) // 2)
    x2, y2 = min(w, x1 + box_size), min(h, y1 + box_size)

    decision_status = "REJECTED"

    if frame_id % 2 == 0:
        roi = frame[y1:y2, x1:x2]
        if roi.size > 0:
            img = cv2.cvtColor(roi, cv2.COLOR_BGR2RGB)
            img = cv2.resize(img, (64, 64)).astype(np.float32) / 255.0
            img = np.expand_dims(img, axis=0)

            preds = model.predict(img, verbose=0)
            probs = preds[0]

            if len(probs) >= 2:
                idx1, idx2 = np.argsort(probs)[-2:][::-1]
                conf1, conf2 = float(probs[idx1]), float(probs[idx2])
                margin = conf1 - conf2

                conf_buffer.append(conf1)
                margin_buffer.append(margin)
                stable_conf, stable_margin = float(np.mean(conf_buffer)), float(np.mean(margin_buffer))
                
                last_top1_n, last_top2_n, last_top2_c = classes[idx1], classes[idx2], conf2

                if stable_conf > THRESH and stable_margin > MARGIN_THRESH:
                    pred_buffer.append(idx1)
                    decision_status = "ACCEPTED"
                    stable_idx = max(set(pred_buffer), key=pred_buffer.count)
                    label, color = classes[stable_idx], (0, 255, 0)
                    second_label, second_conf = classes[idx2], conf2
                else:
                    # التعديل (2): تصفير كامل عند الشك
                    label, color = "Searching...", (0, 165, 255)
                    stable_conf, stable_margin = 0.0, 0.0
                    second_label, second_conf = "", 0.0
                    pred_buffer.clear(); conf_buffer.clear(); margin_buffer.clear()
            else:
                label, color = "Searching...", (0, 165, 255)
                second_label, second_conf = "", 0.0
                pred_buffer.clear(); conf_buffer.clear(); margin_buffer.clear()
        else:
            label, color = "Searching...", (0, 165, 255)
            second_label, second_conf = "", 0.0
            pred_buffer.clear(); conf_buffer.clear(); margin_buffer.clear()

    now = time.time()
    fps = 0.9 * fps + 0.1 * (1.0 / max(now - prev_time, 1e-6))
    prev_time = now
    
    if frame_id % 10 == 0:
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(f"{time.time():.3f},{fps:.2f},{label},{stable_conf:.4f},{stable_margin:.4f},{last_top1_n},{last_top2_n},{last_top2_c:.4f},{decision_status}\n")

    # الواجهة (UI)
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 3)
    cv2.putText(frame, f"{label} ({stable_conf*100:.1f}%)", (x1, y1 - 15), cv2.FONT_HERSHEY_DUPLEX, 1.1, color, 2)
    if label != "Searching...":
        cv2.putText(frame, f"2nd: {second_label} ({second_conf*100:.1f}%)", (x1, y2 + 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 2)
    
    cv2.putText(frame, f"FPS: {fps:.1f} | {DATA_TYPE.upper()}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    # التعديل (1): عرض الـ Thresholds الصحيحة
    cv2.putText(frame, f"T={THRESH:.2f} M={MARGIN_THRESH:.2f}", (20, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 1)

    cv2.imshow("Final Bilingual SLR Engine", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"): break

cap.release(); cv2.destroyAllWindows()