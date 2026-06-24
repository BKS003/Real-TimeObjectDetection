from ultralytics import YOLO
import cv2
import time

# Load model
model = YOLO("yolov8n.pt")

# Webcam
cap = cv2.VideoCapture(0)

pink = (203, 192, 255)

previous_time = 0

image_count = 1

while True:

    success, frame = cap.read()

    if not success:
        break

    # Detection
    results = model(frame, verbose=False)

    object_counts = {}

    for box in results[0].boxes:

        total_objects += 1

        x1, y1, x2, y2 = map(int, box.xyxy[0])

        confidence = float(box.conf[0])

        class_id = int(box.cls[0])

        label = model.names[class_id]

        if label in object_counts:
            object_counts[label] += 1
        else:
            object_counts[label] = 1

        if label == "person":
            people_count += 1

        text = f"{label} {confidence:.2f}"

        # Pink rectangle
        cv2.rectangle(
            frame,
            (x1, y1),
            (x2, y2),
            pink,
            3
        )

        # Label
        y = 40

for obj, count in object_counts.items():

    cv2.putText(
        frame,
        f"{obj}: {count}",
        (20, y),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        pink,
        2
    )

    y += 35

    # FPS calculation
    current_time = time.time()

    fps = 1 / (current_time - previous_time)

    previous_time = current_time

    # Information panel
    cv2.putText(
        frame,
        f"Objects : {total_objects}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        pink,
        2
    )

    cv2.putText(
        frame,
        f"People : {people_count}",
        (20, 80),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        pink,
        2
    )

    cv2.putText(
        frame,
        f"FPS : {int(fps)}",
        (20, 120),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        pink,
        2
    )

    cv2.imshow("PinkVision 🌸", frame)

    key = cv2.waitKey(1)

    # Save screenshot
    if key == ord("s"):

        filename = f"screenshot_{image_count}.jpg"

        cv2.imwrite(filename, frame)

        print("Saved:", filename)

        image_count += 1

    # Quit
    if key == ord("q"):
        break

cap.release()

cv2.destroyAllWindows()