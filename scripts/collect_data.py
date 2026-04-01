import cv2
import os
import numpy as np
import pandas as pd
from time import sleep
import mediapipe as mp

# === Path setup ===
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_FILE = os.path.join(BASE_DIR, 'data', 'asl_data.csv')

# Ensure 'data/' folder exists
if not os.path.exists(os.path.dirname(DATA_FILE)):
    os.makedirs(os.path.dirname(DATA_FILE))

# === Mediapipe Hands setup ===
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

hands = mp_hands.Hands(static_image_mode=False,
                       max_num_hands=1,
                       min_detection_confidence=0.7,
                       min_tracking_confidence=0.7)

# === Function to extract 21 landmark coordinates ===
def extract_landmarks(results):
    if results.multi_hand_landmarks:
        hand = results.multi_hand_landmarks[0]
        return [coord for lm in hand.landmark for coord in (lm.x, lm.y, lm.z)], hand
    return None, None

# === Function to save landmarks to CSV ===
def save_data(data, label):
    if data:
        df = pd.DataFrame([row + [label] for row in data])
        df.to_csv(DATA_FILE, mode='a', header=not os.path.exists(DATA_FILE), index=False)

# === Main function to collect for a specific letter ===
def collect_for_letter(label):
    cap = cv2.VideoCapture(0)
    collected = 0
    right_data = []
    flipped_data = []

    print(f"👉 Show sign for: {label} — Capturing 4000 right-hand samples")

    while collected < 4000:
        ret, frame = cap.read()
        if not ret:
            continue

        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(rgb)

        landmarks, hand_landmarks = extract_landmarks(results)
        if landmarks:
            right_data.append(landmarks)
            # Create flipped version (simulate left hand using right)
            flipped = landmarks.copy()
            for i in range(0, len(flipped), 3):
                flipped[i] = 1 - flipped[i]  # Flip x-coordinate
            flipped_data.append(flipped)

            collected += 1
            cv2.putText(frame, f"{collected}/4000", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

            # Draw hand landmarks
            mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

        cv2.imshow("Collecting", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

    # Save right and flipped data
    save_data(right_data, label)
    save_data(flipped_data, label)

# === Entry point ===
if __name__ == "__main__":

    print("Starting ASL A–Z Data Collection...")
    sleep(2)

    for label in list("ZDLX"):
        collect_for_letter(label)
        print(f"✅ Done collecting for {label}")
        input("Press Enter to continue to next letter...")
