import cv2
import os

# Ask user for gesture name (example: thumbs_up, fist, ok)
gesture_name = input("Enter gesture name: ").strip()
save_dir = os.path.join("data", gesture_name)
os.makedirs(save_dir, exist_ok=True)

# Start webcam
cap = cv2.VideoCapture(0)
print("Press 's' to save an image, 'q' to quit.")

count = 0
while True:
    ret, frame = cap.read()
    if not ret:
        print("Error: could not access camera.")
        break

    # Flip horizontally for a mirror view
    frame = cv2.flip(frame, 1)

    # Draw guide box (optional)
    h, w, _ = frame.shape
    cv2.rectangle(frame, (int(w*0.3), int(h*0.2)), (int(w*0.7), int(h*0.8)), (0, 255, 0), 2)

    # Display frame
    cv2.imshow("Capture - " + gesture_name, frame)

    key = cv2.waitKey(1)
    if key == ord('s'):
        # Crop the region of interest (optional)
        roi = frame[int(h*0.2):int(h*0.8), int(w*0.3):int(w*0.7)]
        file_path = os.path.join(save_dir, f"{gesture_name}_{count:04d}.jpg")
        cv2.imwrite(file_path, roi)
        print("Saved:", file_path)
        count += 1
    elif key == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
print(f"Total images saved: {count}")
