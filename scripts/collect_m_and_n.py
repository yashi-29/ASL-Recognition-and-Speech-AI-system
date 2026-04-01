import cv2
import os
import pandas as pd
from time import sleep
import mediapipe as mp

# === Paths ===
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_FILE = os.path.join(BASE_DIR, 'data', 'asl_data_m_and_n.csv')

# Make sure data/ folder exists
if not os.path.exists(os.path.dirname(DATA_FILE)):
    os.makedirs(os.path.dirname(DATA_FILE))

# === Mediapipe Hands setup ===
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

# === Function to extract 21 landmarks ===
def extract_landmarks(results):
    if results.multi_hand_landmarks:
        hand = results.multi_hand_landmarks[0]
        return [coord for lm in hand.landmark for coord in (lm.x, lm.y, lm.z)], hand
    return None, None

# === Save to CSV ===
def save_data(data, label):
    if data:
        df = pd.DataFrame([row + [label] for row in data])
        df.to_csv(DATA_FILE, mode='a', header=not os.path.exists(DATA_FILE), index=False)

# === Data collection function ===
def collect_for_letter(label):
    cap = cv2.VideoCapture(0)
    collected = 0
    right_data = []
    flipped_data = []

    print(f"👉 Show the sign for: {label} — Capturing 4000 samples")

    while collected < 4000:
        ret, frame = cap.read()
        if not ret:
            continue

        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(rgb)

        landmarks, hand_landmarks = extract_landmarks(results)
        if landmarks and hand_landmarks:
            right_data.append(landmarks)

            # Simulate left hand (flip x)
            flipped = landmarks.copy()
            for i in range(0, len(flipped), 3):
                flipped[i] = 1 - flipped[i]
            flipped_data.append(flipped)

            collected += 1
            cv2.putText(frame, f"{collected}/4000", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

            # Draw hand
            mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

            # Draw thumb tip
            h, w, _ = frame.shape
            thumb_tip = hand_landmarks.landmark[mp_hands.HandLandmark.THUMB_TIP]
            cx, cy = int(thumb_tip.x * w), int(thumb_tip.y * h)
            cv2.circle(frame, (cx, cy), 10, (0, 0, 255), -1)

        cv2.imshow("Collecting", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

    save_data(right_data, label)
    save_data(flipped_data, label)

    print(f"✅ Done collecting for {label}")

# === Main driver ===
if __name__ == "__main__":
    print("Starting ASL Data Collection for M and N...")
    sleep(2)

    for label in ['T']:
        collect_for_letter(label)
        input(f"👉 Press Enter to continue to next letter...")
