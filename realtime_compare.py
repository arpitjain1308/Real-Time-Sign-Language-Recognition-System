# 3_realtime_compare.py
import cv2
import numpy as np
import joblib
import time
import os
import mediapipe as mp

# Paths
LABEL_ENCODER = "data_processed/label_encoder.joblib"
SCALER_PATH = "data_processed/scaler.joblib"  # used only to check but pipelines include scaler
MODEL_DIR = "results"  # contains logreg_pipeline.joblib etc

# Load label encoder
le = joblib.load(LABEL_ENCODER)

# Load pipelines
models = {}
for name in ["logreg", "knn", "dt", "rf"]:
    path = os.path.join(MODEL_DIR, f"{name}_pipeline.joblib")
    if not os.path.exists(path):
        raise FileNotFoundError(f"Model not found: {path}")
    models[name] = joblib.load(path)

model_names = list(models.keys())

# Setup MediaPipe
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
hands = mp_hands.Hands(static_image_mode=False, max_num_hands=2, min_detection_confidence=0.5)

# Helper: make sure to construct feature vector in same order as processed CSV
# We infer the exact column order from the header of your CSV. Here we re-create the order:
# columns are: uses_two_hands, left_hand_x_0, left_hand_y_0, left_hand_z_0,...,right_hand_x_20,right_hand_y_20,right_hand_z_20
# We'll produce zeros for missing hands if only one hand is present.

LEFT_POINTS = 21
RIGHT_POINTS = 21

def landmarks_to_feature_vector(landmarks_list):
    # landmarks_list: list of dicts for hands with {'label':'Left'/'Right','landmarks':[ (x,y,z) ... ]}
    # Build a dict for quick lookup
    left = [(0,0,0)] * LEFT_POINTS
    right = [(0,0,0)] * RIGHT_POINTS
    uses_two = 0.0
    for hand in landmarks_list:
        if hand['label'].lower().startswith('right'):
            right = hand['landmarks']
        else:
            left = hand['landmarks']
    if any([p!=(0,0,0) for p in left]) and any([p!=(0,0,0) for p in right]):
        uses_two = 1.0
    # flatten in same order
    fv = [uses_two]
    for p in left:
        fv.extend([p[0], p[1], p[2]])
    for p in right:
        fv.extend([p[0], p[1], p[2]])
    return np.array(fv, dtype=np.float32)

# Create blank panel helper
def make_panel(frame, text_title):
    h, w = frame.shape[:2]
    panel = frame.copy()
    cv2.putText(panel, text_title, (10,30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255,255,255), 2)
    return panel

# Start camera
cap = cv2.VideoCapture(0)  # use default camera; on Windows this should be fine

# For FPS calculation
prev_time = 0

# Rolling confidences / recent predictions (for small live statistic)
from collections import deque
RECENT = 60
recent = {name: deque(maxlen=RECENT) for name in model_names}

while True:
    ret, frame = cap.read()
    if not ret:
        print("Camera read failed")
        break
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(frame_rgb)

    # default feature vector (all zeros)
    fv = np.zeros(1 + LEFT_POINTS*3 + RIGHT_POINTS*3, dtype=np.float32)

    landmarks_list = []
    if results.multi_hand_landmarks:
        # Need to know which is left/right; MediaPipe gives handedness
        for hand_landmarks, hand_handedness in zip(results.multi_hand_landmarks, results.multi_handedness):
            label = hand_handedness.classification[0].label
            pts = []
            for lm in hand_landmarks.landmark:
                pts.append((lm.x, lm.y, lm.z))
            landmarks_list.append({'label': label, 'landmarks': pts})
            mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

        fv = landmarks_to_feature_vector(landmarks_list).reshape(1, -1)

    # For each model, predict and draw its panel
    h, w = frame.shape[:2]
    # Create 4 panels (top-left, top-right, bottom-left, bottom-right)
    half_h, half_w = h//2, w//2
    panels = [np.zeros((half_h, half_w, 3), dtype=np.uint8) for _ in range(4)]

    idx = 0
    for i, name in enumerate(model_names):
        model = models[name]
        # model expects the same number of features; if pipeline includes scaler it will handle shape
        try:
            prob = model.predict_proba(fv)[0] if hasattr(model, "predict_proba") else None
            pred_idx = model.predict(fv)[0]
            pred_label = le.inverse_transform([int(pred_idx)])[0]
        except Exception as e:
            pred_label = "NA"
            prob = None
        # draw prediction and probabilities on panel
        p = panels[i]
        # use the corresponding region of the original frame as background scaled down
        y0 = 0 if i < 2 else half_h
        x0 = 0 if i %2 == 0 else half_w
        sub = cv2.resize(frame[y0:y0+half_h, x0:x0+half_w], (half_w, half_h))
        p[:] = sub

        # overlay model name
        cv2.rectangle(p, (0,0), (half_w, 40), (0,0,0), -1)
        cv2.putText(p, f"Model: {name.upper()}", (10,28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,255), 2)

        # overlay prediction text
        cv2.putText(p, f"Pred: {pred_label}", (10,70), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0,255,0), 2)

        # probabilities bar for top 5 classes
        if prob is not None:
            top_k = np.argsort(prob)[::-1][:5]
            for j, cls_idx in enumerate(top_k):
                cls_name = le.inverse_transform([int(cls_idx)])[0]
                conf = float(prob[cls_idx])
                bar_x = 10
                bar_y = 110 + j*30
                bar_w = int((half_w - 120) * conf)
                cv2.rectangle(p, (bar_x, bar_y), (bar_x + bar_w, bar_y+22), (50,200,50), -1)
                cv2.putText(p, f"{cls_name} {conf:.2f}", (bar_x + bar_w + 8, bar_y + 17), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 1)
            # rolling stats
            recent[name].append(pred_label)
        else:
            cv2.putText(p, "No probability available", (10,120), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,0,255), 1)

        # small recent majority overlay
        if len(recent[name])>0:
            from collections import Counter
            most = Counter(recent[name]).most_common(1)[0]
            cv2.putText(p, f"Recent: {most[0]} ({most[1]}/{RECENT})", (10,half_h-10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 1)

        panels[i] = p

    # compose final frame (2x2 grid)
    top = np.hstack((panels[0], panels[1]))
    bottom = np.hstack((panels[2], panels[3]))
    final = np.vstack((top, bottom))

    # FPS & instructions
    cur_time = time.time()
    fps = 1.0 / (cur_time - prev_time) if prev_time>0 else 0.0
    prev_time = cur_time
    cv2.putText(final, f"FPS: {fps:.1f}", (10,30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,255), 2)
    cv2.putText(final, "Press q to quit | Press s to save frame", (10, final.shape[0]-10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200,200,200),1)

    cv2.imshow("Multi-model Live Comparison", final)
    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break
    if key == ord('s'):
        ts = int(time.time())
        cv2.imwrite(f"snapshot_{ts}.png", final)
        print("Saved snapshot", f"snapshot_{ts}.png")

cap.release()
cv2.destroyAllWindows()
