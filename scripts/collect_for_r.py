import cv2
import os
import pandas as pd
import mediapipe as mp

# === Paths ===
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_FILE = os.path.join(BASE_DIR, 'data', 'asl_data.csv')

if not os.path.exists(os.path.dirname(DATA_FILE)):
    os.makedirs(os.path.dirname(DATA_FILE))

# === Mediapipe Setup ===
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.9,
    min_tracking_confidence=0.9
)

def extract_landmarks(results):
    if results.multi_hand_landmarks:
        hand = results.multi_hand_landmarks[0]
        return [coord for lm in hand.landmark for coord in (lm.x, lm.y, lm.z)], hand
    return None, None

def save_data(data, label):
    if data:
        df = pd.DataFrame([row + [label] for row in data])
        df.to_csv(DATA_FILE, mode='a', header=not os.path.exists(DATA_FILE), index=False)

def collect_r_manual():
    cap = cv2.VideoCapture(0)
    collected = 0
    right_data = []
    flipped_data = []

    print(f"📸 Press SPACE to capture valid 'R' signs manually (total: 4000 + 4000)")
    print(f"❌ Press Q to quit early")

    while collected < 4000:
        ret, frame = cap.read()
        if not ret:
            continue

        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(rgb)

        landmarks, hand_landmarks = extract_landmarks(results)
        if hand_landmarks:
            mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

        cv2.putText(frame, f"R Collected: {collected}/4000", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

        cv2.imshow("Manual R Capture (SPACE to save)", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord(' '):  # SPACE to capture
            if landmarks:
                right_data.append(landmarks)
                flipped = landmarks.copy()
                for i in range(0, len(flipped), 3):
                    flipped[i] = 1 - flipped[i]
                flipped_data.append(flipped)
                collected += 1
        elif key == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

    save_data(right_data, 'R')
    save_data(flipped_data, 'R')
    print("✅ Saved manually captured R data.")

if __name__ == "__main__":
    collect_r_manual()
