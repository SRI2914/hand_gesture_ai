import cv2
import mediapipe as mp
import os
import csv

# Initialize Mediapipe Hand module
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(static_image_mode=True, max_num_hands=1, min_detection_confidence=0.5)
mp_drawing = mp.solutions.drawing_utils

# Path to dataset
data_path = "data"

# CSV file to save landmarks
output_csv = "landmarks.csv"

# Prepare CSV file with header
header = ["label"]
for i in range(21):
    header += [f"x{i}", f"y{i}", f"z{i}"]

with open(output_csv, mode="w", newline="") as f:
    csv_writer = csv.writer(f)
    csv_writer.writerow(header)

    # Loop over gesture folders
    for gesture in os.listdir(data_path):
        gesture_path = os.path.join(data_path, gesture)
        if not os.path.isdir(gesture_path):
            continue

        print(f"Processing gesture: {gesture}")

        for img_name in os.listdir(gesture_path):
            img_path = os.path.join(gesture_path, img_name)
            image = cv2.imread(img_path)

            if image is None:
                continue

            # Convert BGR to RGB
            image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

            # Process image with Mediapipe
            result = hands.process(image_rgb)

            if result.multi_hand_landmarks:
                landmarks = result.multi_hand_landmarks[0]
                row = [gesture]

                for lm in landmarks.landmark:
                    row += [lm.x, lm.y, lm.z]

                csv_writer.writerow(row)

hands.close()
print("✅ Landmark extraction completed.")
