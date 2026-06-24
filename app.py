import cv2
from deepface import DeepFace
import numpy as np
import time

# Emotions to track
EMOTIONS = ["angry", "happy", "sad", "surprise", "neutral"]

# Colors
WHITE = (255, 255, 255)
NEON_PINK = (255, 0, 255)
GRAY = (180, 180, 180)
RED = (0, 0, 255)
DARK_GRAY = (30, 30, 30)
HUD_GLOW = (0, 255, 255)

# Minimum confidence threshold to highlight emotions
CONF_THRESHOLD = 15
ANALYZE_EVERY = 0.6  # seconds

# Open webcam (DirectShow backend for Windows)
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
if not cap.isOpened():
    raise Exception("❌ Cannot open webcam. Close other apps using camera.")

# Window setup
cv2.namedWindow("AI Face Emotion HUD", cv2.WINDOW_NORMAL)
cv2.resizeWindow("AI Face Emotion HUD", 1280, 720)  # temporary windowed mode

# Variables
last_analysis_time = 0
emotion_scores = {e: 0 for e in EMOTIONS}
top_emotion = "neutral"
top_conf = 0

# Font scaling based on screen
def get_font_params(screen_height):
    font_scale = screen_height / 1080 * 0.9
    font_thick = max(int(screen_height / 1080 * 2), 1)
    return font_scale, font_thick

def analyze_emotion(frame_bgr):
    global emotion_scores, top_emotion, top_conf
    # DeepFace analysis
    result = DeepFace.analyze(frame_bgr, actions=["emotion"], enforce_detection=False)
    emo_dict = result[0]["emotion"]
    for e in EMOTIONS:
        emotion_scores[e] = float(emo_dict.get(e, 0.0))
    # Threshold angry/sad to avoid confusion with neutral
    for e in ["angry", "sad"]:
        if emotion_scores[e] < CONF_THRESHOLD:
            emotion_scores[e] = 0
    top_emotion = max(EMOTIONS, key=lambda e: emotion_scores[e])
    top_conf = int(emotion_scores[top_emotion])

while True:
    ret, frame = cap.read()
    if not ret:
        print("❌ Cannot grab frame")
        break

    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape
    font_scale, font_thick = get_font_params(h)
    line_h = int(h * 0.06)
    max_bar_w = int(w * 0.25)

    # ----- Semi-transparent sci-fi panel -----
    overlay = frame.copy()
    panel_x = int(w * 0.02)
    panel_y = int(h * 0.08)
    panel_w = int(w * 0.28)
    panel_h = int(h * 0.35)
    alpha = 0.5
    cv2.rectangle(overlay, (panel_x, panel_y), (panel_x + panel_w, panel_y + panel_h), DARK_GRAY, -1)
    frame = cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0)

    # ----- Side panel bars -----
    for i, emo in enumerate(EMOTIONS):
        y_off = panel_y + 40 + i * line_h
        score = emotion_scores[emo]
        bar_w = int((score / 100.0) * (panel_w - 60))

        # Emotion name
        cv2.putText(frame, f"{emo.capitalize():8s}", (panel_x + 10, y_off),
                    cv2.FONT_HERSHEY_SIMPLEX, font_scale * 0.8, WHITE, font_thick)

        # Bar background
        cv2.rectangle(frame, (panel_x + 120, y_off - 20),
                      (panel_x + 120 + panel_w - 60, y_off + 5), (60, 60, 60), -1)

        # Glow overlay for futuristic effect
        glow_overlay = frame.copy()
        cv2.rectangle(glow_overlay, (panel_x + 120, y_off - 20),
                      (panel_x + 120 + bar_w, y_off + 5), HUD_GLOW, -1)
        frame = cv2.addWeighted(glow_overlay, 0.2, frame, 0.8, 0)

        # Actual bar fill
        if emo == top_emotion:
            color = NEON_PINK
        elif emo in ["angry", "sad"] and score >= CONF_THRESHOLD:
            color = RED
        else:
            color = GRAY

        cv2.rectangle(frame, (panel_x + 120, y_off - 20),
                      (panel_x + 120 + bar_w, y_off + 5), color, -1)

    # ----- Center face box -----
    box_w, box_h = int(w * 0.25), int(h * 0.4)
    x = w // 2 - box_w // 2
    y = h // 2 - box_h // 2

    # Outer glowing box
    glow_overlay = frame.copy()
    cv2.rectangle(glow_overlay, (x - 5, y - 5), (x + box_w + 5, y + box_h + 5), HUD_GLOW, 3)
    frame = cv2.addWeighted(glow_overlay, 0.5, frame, 0.5, 0)

    # Solid inner box
    cv2.rectangle(frame, (x, y), (x + box_w, y + box_h), WHITE, 2)

    # Top emotion label
    label = f"{top_emotion.upper()} ({top_conf}%)"
    cv2.rectangle(frame, (x, y - int(h * 0.05)), (x + box_w, y), (0, 0, 0), -1)
    cv2.putText(frame, label, (x + 10, y - int(h * 0.015)),
                cv2.FONT_HERSHEY_SIMPLEX,
                font_scale, NEON_PINK if top_emotion in ["angry", "sad"] else WHITE, font_thick + 1)

    # Quit message
    cv2.putText(frame, "Press 'q' to quit", (w - int(w * 0.18), h - int(h * 0.03)),
                cv2.FONT_HERSHEY_SIMPLEX, font_scale * 0.7, WHITE, font_thick)

    # ----- Run DeepFace analysis every ANALYZE_EVERY seconds -----
    if time.time() - last_analysis_time > ANALYZE_EVERY:
        try:
            analyze_emotion(frame)
            last_analysis_time = time.time()
        except Exception as e:
            print("⚠️ DeepFace error:", e)

    cv2.imshow("AI Face Emotion HUD", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
